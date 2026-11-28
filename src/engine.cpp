#include "src/engine.hpp"

#include <dlfcn.h>
#include <link.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fstream>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/hip/fast.hpp"
#include "src/hip/kernels.hpp"

namespace gufo::models::inkling2 {
namespace {
void HardenProcessSvmMappings();
}  // namespace
namespace {

namespace kk = hip;
namespace fs = fast;

constexpr int kEmbd = 2304;
constexpr int kQ = 3072;   // 24 heads x 128
constexpr int kKV = 1024;  // 8 heads x 128
constexpr int kRel = 384;  // 24 heads x 16
constexpr int kConvChannels = 1024 + 1024 + 2304 + 2304;
constexpr int kConvOffK = 0, kConvOffV = 1024, kConvOffAttn = 2048, kConvOffFfn = 2048 + 2304;
constexpr int kLogitChunk = 64;

}  // namespace

std::shared_mutex& CaptureGate() {
  static std::shared_mutex m;
  return m;
}

namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2: ") + what + ": " + hipGetErrorString(e));
}

void* AllocDevice(std::size_t bytes, const char* what) {
  void* p = nullptr;
  hipError_t e = hipMalloc(&p, bytes);
  if (e == hipErrorOutOfMemory) {
    (void)hipGetLastError();
    std::fprintf(stderr, "inkling2: hipMalloc of %s (%zu bytes) ran out of device memory; falling back to managed memory\n",
                 what, bytes);
    e = hipMallocManaged(&p, bytes, hipMemAttachGlobal);
    if (e == hipSuccess) (void)hipMemAdvise(p, bytes, hipMemAdviseSetCoarseGrain, 0);
    (void)hipGetLastError();
  }
  if (e != hipSuccess || p == nullptr)
    throw std::runtime_error(std::string("inkling2: cannot allocate ") + what + " (" +
                             std::to_string(bytes) + " bytes): " + hipGetErrorString(e));
  return p;
}

/// Device copies of every tensor of the GGUF, found again from the host pointer of a bound
/// TensorRef.
class DeviceWeights {
public:
  ~DeviceWeights() {
    for (auto& r : regions_) (void)hipFree(r.dev);
  }
  void Upload(const core::GgufReader& reader, const Inkling2Weights& weights, std::size_t* total) {
    std::size_t sum = 0;
    for (const auto& v : weights.widened) {  // F32 copies of BF16 small tensors (not in the file mapping)
      const std::size_t bytes = v->size() * sizeof(float);
      void* dev = AllocDevice(bytes, "widened weights");
      Check(hipMemcpy(dev, v->data(), bytes, hipMemcpyHostToDevice), "weight upload");
      regions_.push_back({reinterpret_cast<std::uintptr_t>(v->data()), bytes, dev});
      sum += bytes;
    }
    for (const auto& t : reader.GetTensors()) {
      if (t.size_bytes == 0) continue;
      void* dev = AllocDevice(t.size_bytes, std::string(t.name).c_str());
      constexpr std::size_t kChunk = std::size_t{64} << 20;
      for (std::size_t off = 0; off < t.size_bytes; off += kChunk) {
        const std::size_t n = std::min(kChunk, t.size_bytes - off);
        Check(hipMemcpy(static_cast<char*>(dev) + off, static_cast<const char*>(t.data) + off, n,
                        hipMemcpyHostToDevice),
              "weight upload");
      }
      regions_.push_back({reinterpret_cast<std::uintptr_t>(t.data), t.size_bytes, dev});
      sum += t.size_bytes;
    }
    std::sort(regions_.begin(), regions_.end(),
              [](const Region& a, const Region& b) { return a.base < b.base; });
    *total = sum;
  }
  [[nodiscard]] const void* Ptr(const TensorRef& t) const {
    const auto a = reinterpret_cast<std::uintptr_t>(t.data);
    auto it = std::upper_bound(regions_.begin(), regions_.end(), a,
                               [](std::uintptr_t v, const Region& r) { return v < r.base; });
    if (it == regions_.begin()) throw std::runtime_error("inkling2: tensor not uploaded");
    --it;
    if (a + t.size_bytes > it->base + it->size)
      throw std::runtime_error("inkling2: tensor not uploaded");
    return static_cast<const char*>(it->dev) + (a - it->base);
  }

private:
  struct Region {
    std::uintptr_t base;
    std::size_t size;
    void* dev;
  };
  std::vector<Region> regions_;
};

struct In {
  const float* p;
  int ld;
};

}  // namespace

struct Engine::Impl {
  Engine* eng = nullptr;
  const Inkling2Config* cfg = nullptr;
  const Inkling2Weights* w = nullptr;
  hipStream_t s = nullptr;
  DeviceWeights dw;
  std::vector<void*> scratch_allocs;
  std::array<float*, 24> msgq{};

  int U = 512;
  int T = 0;      // tokens of the running ubatch
  int pos0 = 0;   // position of the first token of the running ubatch

  // activations (all [U][dim] F32 unless noted)
  float *cur, *inpSA, *prelude, *bankout, *tau;
  float* blocks[6];
  float* bank[4];
  float *mixed, *ctl[3], *in[3], *msgs, *gbuf, *gate64, *gainb, *forgetb;
  float *Qb, *Kb, *Vb, *Kc, *Vc, *Rb, *Gb, *Sb, *Ob, *AOp, *AO, *h, *hn, *mixf, *rlog, *wts;
  float *dynK, *dynV, *gu, *act, *ye, *moe;
  int* ids_d;
  int* tok_d;
  int* off_d;
  int* sorted_d;
  float* logits_d;
  int nblocks = 0;

  // ---- decode (T = 1) state: separate small buffers, a device slot table and HIP graphs ----
  struct LayerFast {
    bool proj = false;   // q, gate, rel, k, v are Q8_0 with K = 2304
    bool oproj = false;  // attn_output Q8_0, K = 3072
    bool tiny = false;   // sink / conv projections are F32 / F16 / BF16
    int moe = -1;        // fast MoE format (fs::kFmtQ8 / kFmtNvfp4) or -1 (generic kernels)
    void* bt = nullptr;  // f16 [1024][16] relative bias table
    bool tiny_pad = false;  // F32 copies (padded to 64 rows) of sink / conv projections exist
    float *sink_f = nullptr, *kconv_f = nullptr, *vconv_f = nullptr;
  };
  std::array<LayerFast, 24> lf{};
  bool head_fast = false;
  bool fast_decode = true;
  hipStream_t ds = nullptr;
  hipStream_t ds2 = nullptr;  // side branch of the decode graph
  hipEvent_t fork_ev[64] = {};
  int fork_n = 0;
  void Fork() {
    hipEvent_t e = fork_ev[fork_n++ % 64];
    Check(hipEventRecord(e, ds), "fork record");
    Check(hipStreamWaitEvent(ds2, e, 0), "fork wait");
  }
  void Join() {
    hipEvent_t e = fork_ev[fork_n++ % 64];
    Check(hipEventRecord(e, ds2), "join record");
    Check(hipStreamWaitEvent(ds, e, 0), "join wait");
  }
  bool fast_prefill = true;
  bool fast_msg_mix = false;
  bool fast_head_p = true;
  int fused_conv_p = 7;
  bool fast_wmma_p = true;
  bool fast_rms_f16 = true;
  bool ctl_mall = true;
  bool wmma_ctl_p = true;
  int moe_topk_p = 6;
  int moe_tail_exact = 256;
  float* h_logits_pinned = nullptr;
  int h_logits_cap = 0;
  // INKLING2_PROFILE=1 (needs INKLING2_NOGRAPH=1): per-section GPU time of the decode step
  bool prof = false;
  std::vector<std::pair<const char*, hipEvent_t>> prof_ev;
  std::map<std::string, double> prof_ms;
  int prof_steps = 0;
  bool profp = false;  // INKLING2_PROFILE_PREFILL=1: per-section GPU time of prefill ubatches
  void Mark(const char* name) {
    if (!prof) return;
    hipEvent_t e;
    (void)hipEventCreate(&e);
    (void)hipEventRecord(e, ds);
    prof_ev.emplace_back(name, e);
  }
  void PMark(const char* name) {
    if (!profp) return;
    hipEvent_t e;
    (void)hipEventCreate(&e);
    (void)hipEventRecord(e, s);
    prof_ev.emplace_back(name, e);
  }
  void PFlush() {
    if (!profp || prof_ev.empty()) return;
    (void)hipStreamSynchronize(s);
    for (std::size_t i = 1; i < prof_ev.size(); ++i) {
      float ms = 0;
      (void)hipEventElapsedTime(&ms, prof_ev[i - 1].second, prof_ev[i].second);
      prof_ms[prof_ev[i].first] += ms;
    }
    for (auto& e : prof_ev) (void)hipEventDestroy(e.second);
    prof_ev.clear();
    ++prof_steps;
    double tot = 0;
    for (auto& kv : prof_ms) tot += kv.second;
    std::fprintf(stderr, "prefill profile (ms/ubatch over %d, total %.1f):", prof_steps, tot / prof_steps);
    for (auto& kv : prof_ms) std::fprintf(stderr, " %s=%.1f", kv.first.c_str(), kv.second / prof_steps);
    std::fprintf(stderr, "\n");
  }
  void ProfFlush() {
    if (!prof || prof_ev.empty()) return;
    (void)hipStreamSynchronize(ds);
    for (std::size_t i = 1; i < prof_ev.size(); ++i) {
      float ms = 0;
      (void)hipEventElapsedTime(&ms, prof_ev[i - 1].second, prof_ev[i].second);
      prof_ms[prof_ev[i].first] += ms;
    }
    for (auto& e : prof_ev) (void)hipEventDestroy(e.second);
    prof_ev.clear();
    if (++prof_steps % 20 == 0) {
      double tot = 0;
      for (auto& kv : prof_ms) tot += kv.second;
      std::fprintf(stderr, "decode profile (ms/step over %d steps, total %.2f):\n", prof_steps, tot / prof_steps);
      for (auto& kv : prof_ms) std::fprintf(stderr, "  %-14s %7.3f\n", kv.first.c_str(), kv.second / prof_steps);
    }
  }
  // prefill scratch (f16 activations, expert grouping, dense work items)
  void *p_iq16, *p_ik16, *p_iv16, *p_ob16, *p_h16, *p_act16, *p_qn16;
  float* p_rn;
  fs::MoeWs mws{};
  int *dn_nitems, *dn_ie, *dn_is, *dn_in;
  std::vector<int> dn_host;  // kept alive for the async copy
  int moe_max_items = 0;
  bool use_graph = true;
  bool dbg_dbl = std::getenv("INKLING2_DBG_DBL") != nullptr;
  bool dbg_tap = std::getenv("INKLING2_DBG_TAP") != nullptr;
  // MALL warm-up (INKLING2_PF_PROJ_MB / INKLING2_PF_OPROJ_MB): a side-stream sweep over the next op's weights
  // started when the memory system would otherwise idle (during the small dependent kernels).
  std::size_t pf_proj_bytes = 0, pf_oproj_bytes = 0;
  int pf_blocks = 32;
  bool pf_pending = false;
  std::vector<int> visit_ip;  // physical layer of every visit of the step being built
  int visit_no = 0;
  float* d_pf_sink = nullptr;
  // F16 copies of the F32 loop-controller and router weights for the decode GEMVs (half the bytes;
  // INKLING2_CTL_F32=1 keeps F32). Prefill keeps using the F32 originals.
  bool ctl_half = true;
  bool down_e = true;
  float* d_argmax_v = nullptr;
  int* d_argmax_i = nullptr;
  int* d_argmax_out = nullptr;
  float* d_moe_part = nullptr;
  std::map<const void*, void*> half_of;
  const void* HW(const TensorRef& t) const {
    if (!ctl_half) return dw.Ptr(t);
    return half_of.at(t.data);
  }
  void MakeHalf(const TensorRef& t) {
    if (t.size_bytes == 0 || half_of.count(t.data)) return;
    const std::size_t n = t.size_bytes / 4;
    std::vector<__half> h(n);
    const float* src = static_cast<const float*>(t.data);
    for (std::size_t i = 0; i < n; ++i) h[i] = __float2half(src[i]);
    void* d = AllocDevice(n * 2, "f16 weights");
    scratch_allocs.push_back(d);
    Check(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice), "f16 weights");
    half_of[t.data] = d;
  }
  bool no_batch = false;  // INKLING2_NOBATCH=1: DecodeBatch runs the sessions one after another
  std::map<int, hipGraphExec_t> graphs;
  std::map<int, hipGraphExec_t> verify_graphs;
  std::set<int> failed_verify_graphs;
  std::map<int, hipGraphExec_t> draft_graphs;
  std::set<int> failed_draft_graphs;
  bool dspark_graph = true;
  bool attn_seq = false;
  bool moe_coal = false;
  bool moe_preq = false;
  int moe_split_min = 999;
  std::set<int> failed_graphs;  // keys whose capture failed: those steps run eagerly, no retry
  float *d_cur, *d_prelude, *d_bankout, *d_msgs, *d_mixed, *d_ctl, *d_in, *d_g64, *d_proj, *d_sink,
      *d_dyn, *d_ob, *d_ao, *d_h, *d_mixf, *d_hn, *d_moe, *d_rlog, *d_wts8, *d_act8, *d_ws_o, *d_ws_m,
      *d_ws_l;
  static constexpr int kMaxB = 12;  // decode/verify scratch capacity (DecodeBatch max=4, VerifyBlock max=6)
  // token strides (floats) of the decode buffers
  static constexpr int kSIn = 3 * kEmbd;    // d_in, d_mixed
  static constexpr int kSCtl = 4 * kEmbd;   // d_ctl, d_msgs
  static constexpr int kSProj = 8576;       // d_proj
  static constexpr std::size_t kMaxSplit = 256;
  int nb = 1;  // tokens of the decode step being built
  float* d_blk[16];
  int nblk_alloc = 0;
  int* d_ids8;
  int* d_step;  // {token, position}
  float* d_taps[4]{};     // [4][kMaxB * kEmbd] decode/verify tap captures
  float* p_taps[4]{};     // [4][U * kEmbd] prefill tap captures (allocated lazily)
  int p_taps_cap = 0;
  float* d_conv_snap = nullptr;  // [kMaxB][48][kConvChannels][3] ShortConv snapshots
  float* d_dspark_emb_raw = nullptr;
  bool seq_verify = false;
  bool tree_verify = false;
  bool capture_taps = false;
  fs::TreeVerifyMeta* d_tree_meta = nullptr;
  float* d_conv_in = nullptr;
  float* d_tree_conv_rec = nullptr;
  float* d_win_taps[4]{};
  unsigned* d_counter;
  fs::SlotEntry* d_tbl;
  const void* cached_slot_tbl[kMaxB]{};
  void InvalidateSlotTblCache() noexcept {
    for (int i = 0; i < kMaxB; ++i) cached_slot_tbl[i] = nullptr;
  }
  void SyncSlotTbl(int slot, const void* src_tbl, hipStream_t stream, const char* tag) {
    if (slot >= 0 && slot < kMaxB && cached_slot_tbl[slot] == src_tbl) return;
    Check(hipMemcpyAsync(d_tbl + slot * 48, src_tbl, 48 * sizeof(fs::SlotEntry),
                         hipMemcpyDeviceToDevice, stream), tag);
    if (slot >= 0 && slot < kMaxB) cached_slot_tbl[slot] = src_tbl;
  }
  fs::CoalGroup* d_moe_coal = nullptr;
  int* d_moe_solo = nullptr;
  fs::DupGroup* d_moe_dup = nullptr;
  void *d_gu_aq = nullptr, *d_dn_aq = nullptr;
  float *d_gu_asc = nullptr, *d_dn_asc = nullptr;
  bool moe_coal_v2 = false;
  int moe_coal_min_nb = 8;
  fs::CompactSampleScratch sample_ws{};
  double* d_sample_temps = nullptr;
  fs::CompactSampleSummary* h_compact_pinned = nullptr;
  const float* d_states[16];
  int d_ns = 0;
  // ---- M2 hook: layered prefill (spill/restore of the transient activations around a yield) ----
  std::span<const InputRows> input_rows;  // M5 hook: set by Forward (under the engine mutex)
  struct YieldRun {
    const PrefillYield* spec = nullptr;
    std::unique_lock<std::mutex>* lock = nullptr;
    std::size_t total = 0;  // visit units of the whole Forward call (48 per ubatch)
    std::size_t done = 0;
    std::size_t k = 1;  // next group boundary index
  };
  // Live between two visits of a ubatch: cur, prelude, bankout, blocks[6], bank[4], tau.
  float* spill_buf[13] = {};
  float* spill_tau = nullptr;
  float** LiveBufs(float** out) {
    int n = 0;
    out[n++] = cur;
    out[n++] = prelude;
    out[n++] = bankout;
    for (auto* b : blocks) out[n++] = b;
    for (auto* b : bank) out[n++] = b;
    return out;
  }
  void Spill() {
    float* live[13];
    LiveBufs(live);
    const std::size_t rows = static_cast<std::size_t>(T) * kEmbd * 4;
    for (int i = 0; i < 13; ++i)
      Check(hipMemcpyAsync(spill_buf[i], live[i], rows, hipMemcpyDeviceToDevice, s), "spill");
    Check(hipMemcpyAsync(spill_tau, tau, static_cast<std::size_t>(T) * 4, hipMemcpyDeviceToDevice,
                         s),
          "spill");
  }
  void Unspill() {
    float* live[13];
    LiveBufs(live);
    const std::size_t rows = static_cast<std::size_t>(T) * kEmbd * 4;
    for (int i = 0; i < 13; ++i)
      Check(hipMemcpyAsync(live[i], spill_buf[i], rows, hipMemcpyDeviceToDevice, s), "unspill");
    Check(hipMemcpyAsync(tau, spill_tau, static_cast<std::size_t>(T) * 4, hipMemcpyDeviceToDevice,
                         s),
          "unspill");
  }
  /// Called after every visit unit; yields at the group boundaries. `mid`: transient activations
  /// are live (inside a ubatch), so they are spilled around the yield.
  void MaybeYield(YieldRun* y, bool mid) {
    if (y == nullptr || y->spec == nullptr) return;
    ++y->done;
    const std::size_t g = y->spec->groups;
    if (y->done >= y->total || y->k >= g) return;
    if (y->done < (y->k * y->total + g - 1) / g) return;
    while (y->k < g && (y->k * y->total + g - 1) / g <= y->done) ++y->k;
    const int saved_T = T, saved_pos0 = pos0, saved_nblocks = nblocks;
    if (mid) Spill();
    // The decode graphs run on another (non-blocking) stream and share scratch (expert routing,
    // logits) with this stream: drain it before the lock is released.
    Check(hipStreamSynchronize(s), "yield sync");
    y->lock->unlock();  // the decode round of other sessions takes the engine mutex
    try {
      y->spec->yield();
    } catch (...) {
      y->lock->lock();
      throw;
    }
    y->lock->lock();
    T = saved_T;
    pos0 = saved_pos0;
    nblocks = saved_nblocks;
    if (mid) {
      Unspill();
      // The dense-GEMM work items are per ubatch and shared: another session's Forward replaced them.
      if (fast_prefill && !fast_wmma_p) UploadDenseItems();
    }
  }
  // ---- end M2 hook ----

  float* NewBuf(std::size_t floats) {
    auto* p = static_cast<float*>(AllocDevice(floats * 4, "scratch"));
    scratch_allocs.push_back(p);
    return p;
  }
  void* NewRaw(std::size_t bytes) {
    void* p = AllocDevice(bytes, "scratch");
    scratch_allocs.push_back(p);
    return p;
  }
  int* NewInts(std::size_t n) {
    auto* p = static_cast<int*>(AllocDevice(n * 4, "scratch"));
    scratch_allocs.push_back(p);
    return p;
  }

  ~Impl() {
    for (auto& g : graphs) (void)hipGraphExecDestroy(g.second);
    for (auto& g : verify_graphs) (void)hipGraphExecDestroy(g.second);
    for (auto& g : draft_graphs) (void)hipGraphExecDestroy(g.second);
    if (ds) (void)hipStreamDestroy(ds);
    if (ds2) (void)hipStreamDestroy(ds2);
    for (auto& e : fork_ev)
      if (e) (void)hipEventDestroy(e);
    for (void* p : scratch_allocs) (void)hipFree(p);
    for (float* p : msgq)
      if (p) (void)hipFree(p);
    if (h_logits_pinned) (void)hipHostFree(h_logits_pinned);
    if (h_compact_pinned) (void)hipHostFree(h_compact_pinned);
  }

  void Init(Engine* e) {
    eng = e;
    cfg = &e->weights_.config;
    w = &e->weights_;
    U = static_cast<int>(e->ubatch_);
    const std::size_t u = static_cast<std::size_t>(U);
    cur = NewBuf(u * kEmbd);
    inpSA = NewBuf(u * kEmbd);
    prelude = NewBuf(u * kEmbd);
    bankout = NewBuf(u * kEmbd);
    tau = NewBuf(u);
    for (auto& b : spill_buf) b = NewBuf(u * kEmbd);  // M2 hook: layered prefill spill area
    spill_tau = NewBuf(u);
    for (auto& b : blocks) b = NewBuf(u * kEmbd);
    for (auto& b : bank) b = NewBuf(u * kEmbd);
    mixed = NewBuf(u * 3 * kEmbd);
    for (auto& b : ctl) b = NewBuf(u * kEmbd);
    for (auto& b : in) b = NewBuf(u * kEmbd);
    msgs = NewBuf(u * 4 * kEmbd);
    gbuf = NewBuf(u * 2 * kEmbd);
    gate64 = NewBuf(u * 64 * 3);
    gainb = NewBuf(u * kEmbd);
    forgetb = NewBuf(u * kEmbd);
    Qb = NewBuf(u * kQ);
    Kb = NewBuf(u * kKV);
    Vb = NewBuf(u * kKV);
    Kc = NewBuf(u * kKV);
    Vc = NewBuf(u * kKV);
    Rb = NewBuf(u * kRel);
    Gb = NewBuf(u * kQ);
    Sb = NewBuf(u * 24);
    Ob = NewBuf(u * kQ);
    AOp = NewBuf(u * kEmbd);
    AO = NewBuf(u * kEmbd);
    h = NewBuf(u * kEmbd);
    hn = NewBuf(u * kEmbd);
    mixf = NewBuf(u * kEmbd);
    rlog = NewBuf(u * 128);
    wts = NewBuf(u * 8);
    dynK = NewBuf(u * 32);
    dynV = NewBuf(u * 32);
    gu = NewBuf(u * 8 * 2 * 1152);
    act = NewBuf(u * 8 * 1152);
    ye = NewBuf(u * 8 * kEmbd);
    moe = NewBuf(u * kEmbd);
    ids_d = NewInts(u * 8);
    tok_d = NewInts(u);
    off_d = NewInts(129);
    sorted_d = NewInts(u * 8);
    logits_d = NewBuf(static_cast<std::size_t>(kLogitChunk) * cfg->n_vocab_text);
    if (hipHostMalloc(reinterpret_cast<void**>(&h_logits_pinned),
                      static_cast<std::size_t>(kMaxB) * cfg->n_vocab_text * sizeof(float),
                      hipHostMallocDefault) == hipSuccess) {
      h_logits_cap = static_cast<int>(kMaxB * cfg->n_vocab_text);
    } else {
      h_logits_pinned = nullptr;
      (void)hipGetLastError();
    }
    // message queries of the core layers as contiguous [4][2304]
    for (std::uint32_t il = cfg->core_start; il < cfg->core_end; ++il) {
      float* q = static_cast<float*>(AllocDevice(4 * kEmbd * 4, "msg query"));
      msgq[il] = q;
      for (int st = 0; st < kStreams; ++st)
        Check(hipMemcpy(q + st * kEmbd, dw.Ptr(w->layers[il].msg_query[st]), kEmbd * 4,
                        hipMemcpyDeviceToDevice),
              "msg query copy");
    }
    InitDecode();
  }

  static bool IsType(const TensorRef& t, int ty) { return static_cast<int>(t.type) == ty; }
  static bool SmallType(const TensorRef& t) {
    const int ty = static_cast<int>(t.type);
    return ty == kk::kTF32 || ty == kk::kTF16 || ty == kk::kTBF16;
  }

  void InitDecode() {
    fast_prefill = std::getenv("INKLING2_SLOWPREFILL") == nullptr;
    {
      const std::size_t u = static_cast<std::size_t>(U);
      p_iq16 = NewRaw(u * kEmbd * 2);
      p_ik16 = NewRaw(u * kEmbd * 2);
      p_iv16 = NewRaw(u * kEmbd * 2);
      p_ob16 = NewRaw(u * kQ * 2);
      p_h16 = NewRaw(u * kEmbd * 2);
      p_act16 = NewRaw(u * 8 * 1152 * 2);
      p_qn16 = NewRaw(u * kQ * 2);
      p_rn = NewBuf(u * kRel);
      moe_max_items = static_cast<int>(u * 8 / 32 + 128 + 8);
      mws.cnt = NewInts(128);
      mws.goff = NewInts(129);
      mws.fill = NewInts(128);
      mws.nitems = NewInts(1);
      mws.item_e = NewInts(moe_max_items);
      mws.item_start = NewInts(moe_max_items);
      mws.item_n = NewInts(moe_max_items);
      mws.nitems32 = NewInts(1);
      mws.item_e32 = NewInts(136);
      mws.item_start32 = NewInts(136);
      mws.item_n32 = NewInts(136);
      mws.nitems16 = NewInts(1);
      mws.item_e16 = NewInts(136);
      mws.item_start16 = NewInts(136);
      mws.item_n16 = NewInts(136);
      mws.postok = NewInts(u * 8);
      mws.pair = NewInts(u * 8);
      mws.posw = NewBuf(u * 8);
      dn_nitems = NewInts(1);
      dn_ie = NewInts(u / 64 + 2);
      dn_is = NewInts(u / 64 + 2);
      dn_in = NewInts(u / 64 + 2);
    }
    use_graph = std::getenv("INKLING2_NOGRAPH") == nullptr;
    no_batch = std::getenv("INKLING2_NOBATCH") != nullptr;
    ctl_half = std::getenv("INKLING2_CTL_F32") == nullptr;
    if (const char* t = std::getenv("INKLING2_DOWN_E")) down_e = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_DSPARK_GRAPH")) dspark_graph = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_ATTN_SEQ")) attn_seq = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_MOE_COAL")) moe_coal = std::atoi(t) != 0;
    moe_coal_v2 = true;
    if (const char* t = std::getenv("INKLING2_MOE_COAL_V2")) moe_coal_v2 = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_MOE_COAL_MIN_NB")) moe_coal_min_nb = std::max(2, std::atoi(t));
    if (const char* t = std::getenv("INKLING2_MOE_PREQ")) moe_preq = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_FAST_MSG_MIX")) fast_msg_mix = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_FAST_HEAD_P")) fast_head_p = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_FUSED_CONV_P")) { int v = std::atoi(t); fused_conv_p = (v == 1) ? 7 : v; }
    if (const char* t = std::getenv("INKLING2_FAST_WMMA_P")) fast_wmma_p = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_FAST_RMS_F16")) fast_rms_f16 = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_CTL_MALL")) ctl_mall = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_WMMA_CTL_P")) wmma_ctl_p = std::atoi(t) != 0;
    if (const char* t = std::getenv("INKLING2_MOE_TOPK_P")) {
      moe_topk_p = std::clamp(std::atoi(t), 4, 8);
    }
    if (const char* t = std::getenv("INKLING2_MOE_TAIL_EXACT")) {
      moe_tail_exact = std::max(0, std::atoi(t));
    }
    if (const char* t = std::getenv("INKLING2_MOE_SPLIT")) {
      const int v = std::atoi(t);
      moe_split_min = (v <= 0) ? 999 : (v == 1 ? 4 : v);
    }
    if (ctl_half) {
      for (std::uint32_t il = 0; il < 24; ++il) {
        const LayerWeights& L = w->layers[il];
        MakeHalf(L.ffn_gate_inp);
        for (const auto& c : L.loop) {
          MakeHalf(c.down);
          MakeHalf(c.gain);
          MakeHalf(c.forget);
        }
      }
    }
    if (const char* t = std::getenv("INKLING2_PF_PROJ_MB")) pf_proj_bytes = static_cast<std::size_t>(std::atof(t) * 1048576.0);
    if (const char* t = std::getenv("INKLING2_PF_OPROJ_MB")) pf_oproj_bytes = static_cast<std::size_t>(std::atof(t) * 1048576.0);
    if (const char* t = std::getenv("INKLING2_PF_BLOCKS")) pf_blocks = std::atoi(t);
    if (std::getenv("INKLING2_ACT_FAST")) fs::SetActResidual(false);
    if (const char* t = std::getenv("INKLING2_TUNE")) {
      int a = 0, b = 0, c = 0;
      if (std::sscanf(t, "%d,%d,%d", &a, &b, &c) >= 1) fs::SetTune(a, b, c);
    }
    profp = std::getenv("INKLING2_PROFILE_PREFILL") != nullptr;
    prof = std::getenv("INKLING2_PROFILE") != nullptr && !use_graph;
    fast_decode = std::getenv("INKLING2_SLOWDECODE") == nullptr;
    Check(hipStreamCreateWithFlags(&ds, hipStreamNonBlocking), "decode stream");
    Check(hipStreamCreateWithFlags(&ds2, hipStreamNonBlocking), "decode side stream");
    for (auto& e : fork_ev) Check(hipEventCreateWithFlags(&e, hipEventDisableTiming), "fork event");
    // Decode buffers are kMaxB tokens wide ([token][...]); a step of nb tokens uses the first nb rows.
    constexpr std::size_t B = kMaxB;
    d_cur = NewBuf(B * kEmbd);
    d_prelude = NewBuf(B * kEmbd);
    d_bankout = NewBuf(B * kEmbd);
    d_msgs = NewBuf(B * kSCtl);
    d_mixed = NewBuf(B * kSIn);
    d_ctl = NewBuf(B * kSCtl);
    d_in = NewBuf(B * kSIn);
    d_g64 = NewBuf(B * 4 * 64);
    d_proj = NewBuf(B * kSProj);
    d_sink = NewBuf(B * 24);
    d_dyn = NewBuf(B * 64);
    d_ob = NewBuf(B * kQ);
    d_ao = NewBuf(B * kEmbd);
    d_h = NewBuf(B * kEmbd);
    d_mixf = NewBuf(B * kEmbd);
    d_hn = NewBuf(B * kEmbd);
    d_moe = NewBuf(B * kEmbd);
    d_rlog = NewBuf(B * 128);
    d_wts8 = NewBuf(B * 8);
    d_act8 = NewBuf(B * 8 * 1152);
    d_ws_o = NewBuf(B * kMaxSplit * 8 * 12 * 128);
    d_ws_m = NewBuf(B * kMaxSplit * 8 * 12);
    d_ws_l = NewBuf(B * kMaxSplit * 8 * 12);
    for (auto& b : d_blk) b = NewBuf(B * kEmbd);
    d_pf_sink = NewBuf(4);
    d_moe_part = NewBuf(B * 8 * kEmbd);
    d_ids8 = NewInts(B * 8);
    d_argmax_v = NewBuf(B * 32);
    d_argmax_i = NewInts(B * 32);
    d_argmax_out = NewInts(B);
    d_step = NewInts(2 * B);  // tokens [B], positions [B]
    for (int i = 0; i < 4; ++i) d_taps[i] = NewBuf(B * kEmbd);
    d_counter = reinterpret_cast<unsigned*>(NewInts(B));
    Check(hipMemset(d_counter, 0, B * 4), "counter");
    d_tbl = static_cast<fs::SlotEntry*>(AllocDevice(B * 48 * sizeof(fs::SlotEntry), "slot table"));
    scratch_allocs.push_back(d_tbl);
    d_moe_coal = static_cast<fs::CoalGroup*>(AllocDevice(B * 8 * sizeof(fs::CoalGroup), "moe coal"));
    scratch_allocs.push_back(d_moe_coal);
    d_gu_aq = AllocDevice(B * 2 * 144 * 16, "gu aq");
    scratch_allocs.push_back(d_gu_aq);
    d_gu_asc = NewBuf(B * 2 * 144);
    d_dn_aq = AllocDevice(B * 8 * 2 * 72 * 16, "dn aq");
    scratch_allocs.push_back(d_dn_aq);
    d_dn_asc = NewBuf(B * 8 * 2 * 72);
    d_moe_solo = NewInts(B * 8);
    d_moe_dup = static_cast<fs::DupGroup*>(AllocDevice(B * 4 * sizeof(fs::DupGroup), "moe dup"));
    scratch_allocs.push_back(d_moe_dup);
    d_tree_meta = static_cast<fs::TreeVerifyMeta*>(AllocDevice(sizeof(fs::TreeVerifyMeta), "tree meta"));
    scratch_allocs.push_back(d_tree_meta);
    sample_ws.part_top_v = NewBuf(B * fs::CompactSampleScratch::kParts * 4);
    sample_ws.part_top_i = NewInts(B * fs::CompactSampleScratch::kParts * 4);
    sample_ws.part_unseen = NewBuf(B * fs::CompactSampleScratch::kParts);
    sample_ws.part_dsum = static_cast<double*>(AllocDevice(B * fs::CompactSampleScratch::kParts * sizeof(double), "sample dsum"));
    scratch_allocs.push_back(sample_ws.part_dsum);
    sample_ws.d_out = static_cast<fs::CompactSampleSummary*>(AllocDevice(B * sizeof(fs::CompactSampleSummary), "sample out"));
    scratch_allocs.push_back(sample_ws.d_out);
    d_sample_temps = static_cast<double*>(AllocDevice(B * sizeof(double), "sample temps"));
    scratch_allocs.push_back(d_sample_temps);
    if (hipHostMalloc(reinterpret_cast<void**>(&h_compact_pinned), B * sizeof(fs::CompactSampleSummary), hipHostMallocDefault) != hipSuccess) {
      h_compact_pinned = nullptr;
      (void)hipGetLastError();
    }
    d_conv_in = NewBuf(B * kEmbd);
    for (int i = 0; i < 4; ++i) d_win_taps[i] = NewBuf(B * kEmbd);
    const int ff = static_cast<int>(cfg->n_ff_expert);
    for (std::uint32_t il = 0; il < 24; ++il) {
      const LayerWeights& L = w->layers[il];
      LayerFast& f = lf[il];
      f.proj = IsType(L.attn_q, kk::kTQ8_0) && IsType(L.attn_k, kk::kTQ8_0) &&
               IsType(L.attn_v, kk::kTQ8_0) && IsType(L.attn_gate, kk::kTQ8_0) &&
               IsType(L.attn_rel, kk::kTQ8_0);
      f.oproj = IsType(L.attn_output, kk::kTQ8_0);
      f.tiny = SmallType(L.attn_sink_proj) &&
               (!L.is_global || (SmallType(L.attn_k_conv_proj) && SmallType(L.attn_v_conv_proj)));
      const int tg = static_cast<int>(L.ffn_gate_up_exps.type), td = static_cast<int>(L.ffn_down_exps.type);
      if (tg == td && kEmbd == 2304 && ff == 1152) {
        if (tg == kk::kTQ8_0) f.moe = fs::kFmtQ8;
        if (tg == kk::kTNVFP4) f.moe = fs::kFmtNvfp4;
      }
      // relative bias table: F32 [1024][16] -> f16
      std::vector<__half> bt(1024 * 16);
      const float* src = static_cast<const float*>(L.attn_rel_bias.data);
      for (int i = 0; i < 1024 * 16; ++i) bt[i] = __float2half(src[i]);
      f.bt = AllocDevice(bt.size() * 2, "bias table");
      scratch_allocs.push_back(f.bt);
      Check(hipMemcpy(f.bt, bt.data(), bt.size() * 2, hipMemcpyHostToDevice), "bias table");
    }
    for (std::uint32_t il = 0; il < 24; ++il) {
      const LayerWeights& L = w->layers[il];
      LayerFast& f = lf[il];
      if (!f.tiny) continue;
      auto make = [&](const TensorRef& t, int rows) {
        std::vector<float> host(64 * 2304, 0.f);
        const int ty = static_cast<int>(t.type);
        for (int i = 0; i < rows * 2304; ++i) {
          if (ty == kk::kTF32) host[i] = static_cast<const float*>(t.data)[i];
          else if (ty == kk::kTF16) host[i] = __half2float(static_cast<const __half*>(t.data)[i]);
          else {
            const std::uint32_t bits = static_cast<std::uint32_t>(static_cast<const std::uint16_t*>(t.data)[i]) << 16;
            std::memcpy(&host[i], &bits, 4);
          }
        }
        auto* d = static_cast<float*>(AllocDevice(host.size() * 4, "padded weights"));
        scratch_allocs.push_back(d);
        Check(hipMemcpy(d, host.data(), host.size() * 4, hipMemcpyHostToDevice), "padded weights");
        return d;
      };
      f.sink_f = make(L.attn_sink_proj, 24);
      if (L.is_global) {
        f.kconv_f = make(L.attn_k_conv_proj, 32);
        f.vconv_f = make(L.attn_v_conv_proj, 32);
      }
      f.tiny_pad = true;
    }
    head_fast = IsType(w->output, kk::kTQ8_0);
    // Capture the short-context graphs now (single-threaded, before any cache thread exists).
    if (use_graph && fast_decode && BatchCapable()) {
      for (nb = 1; nb <= static_cast<int>(kMaxDecodeBatch); ++nb) (void)CaptureGraph(2048, 2048 * 16 + nb);
      nb = 1;
    }
  }

  // ---- helpers ----
  const void* D(const TensorRef& t) const { return dw.Ptr(t); }
  const float* DF(const TensorRef& t) const { return static_cast<const float*>(dw.Ptr(t)); }

  void G(const TensorRef& wt, const float* x, int ldx, float* out, int ldo, int n_tokens,
         int rows = 0) {
    kk::Gemm(s, static_cast<int>(wt.type), D(wt), rows ? rows : static_cast<int>(wt.ne[1]),
             static_cast<int>(wt.ne[0]), x, ldx, out, ldo, n_tokens);
  }

  kk::MixStates States(const float* last, int extra_blocks_from = 0) {
    kk::MixStates st{};
    for (int i = extra_blocks_from; i < nblocks; ++i) st.ptr[st.n++] = blocks[i];
    st.ptr[st.n++] = last;
    return st;
  }

  /// control(): (1 - forget) * x + gain * msg, forget/gain from a rank-64 gate on [RMS(x); RMS(msg)].
  void Control(const LoopController& c, In x, const float* msg, int ldm, float* out) {
    kk::ControlIn(s, x.p, x.ld, msg, ldm, gbuf, kEmbd, T, cfg->rms_eps);
    G(c.down, gbuf, 2 * kEmbd, gate64, 64, T);
    G(c.gain, gate64, 64, gainb, kEmbd, T);
    G(c.forget, gate64, 64, forgetb, kEmbd, T);
    // ControlOut needs x contiguous: callers pass x with ld == kEmbd or ld == k*kEmbd; copy rows
    // through RmsNorm-free path by using a gather when ld differs.
    const float* xin = x.p;
    if (x.ld != kEmbd) {
      // gather rows into gbuf's first half-block is unsafe; use `out` as the staging area.
      for (int t = 0; t < T; ++t)
        Check(hipMemcpyAsync(out + static_cast<std::size_t>(t) * kEmbd,
                             x.p + static_cast<std::size_t>(t) * x.ld, kEmbd * 4,
                             hipMemcpyDeviceToDevice, s),
              "gather");
      xin = out;
    }
    kk::ControlOut(s, xin, msg, ldm, gainb, forgetb, out, kEmbd, T);
  }

  // ---- one layer visit ----
  void Layer(Session& ss, int ip, int slot_idx, const float* msg /*[T][4][2304] or null*/, bool is_last_prompt_ubatch = false, int prompt_end_pos = -1) {
    const LayerWeights& L = w->layers[ip];
    const bool is_swa = !L.is_global;
    Session::Slot& slot = ss.slots_[slot_idx];
    PMark("p_start");
    const int fc_m = fast_prefill ? fused_conv_p : 0;
    const bool fc_kv = (fc_m & 1) != 0;
    const bool fc_attn = (fc_m & 2) != 0;
    const bool fc_ffn = (fc_m & 4) != 0;
    if (!fc_attn) kk::Copy(s, cur, inpSA, T * kEmbd);

    // A. attention inputs
    const LayerFast& F = lf[ip];
    const bool fp = fast_prefill && F.proj;
    const bool do_rms_f16 = fp && fast_rms_f16;
    In inp[3] = {{cur, kEmbd}, {cur, kEmbd}, {cur, kEmbd}};
    bool normed = false;  // the fused mix already wrote the normalised inputs into in[]
    bool iq16_ready = false, ik16_ready = false, iv16_ready = false;
    if (L.attn_res_query) {
      const int nq = is_swa ? 1 : 3;
      if (fast_prefill && !msg) {
        fs::MixJob mj{};
        kk::MixStates st = States(cur);
        for (int i = 0; i < st.n; ++i) mj.st[mj.n++] = st.ptr[i];
        mj.query = DF(L.attn_res_query);
        mj.nq = nq;
        mj.ntok = T;
        for (int j = 0; j < nq; ++j) {
          mj.outq[j] = in[j];
          mj.nw[j] = is_swa ? DF(L.attn_norm)
                            : DF(j == 0 ? L.attn_q_inp_norm : j == 1 ? L.attn_k_inp_norm : L.attn_v_inp_norm);
        }
        if (do_rms_f16) {
          mj.outq16[0] = p_iq16;
          iq16_ready = true;
          if (!is_swa) {
            mj.outq16[1] = p_ik16;
            mj.outq16[2] = p_iv16;
            ik16_ready = iv16_ready = true;
          }
        }
        fs::Mix(s, mj, cfg->rms_eps);
        normed = true;
      } else if (fast_prefill && fast_msg_mix) {
        fs::MixJob mj{};
        kk::MixStates st = States(cur);
        for (int i = 0; i < st.n; ++i) mj.st[mj.n++] = st.ptr[i];
        mj.query = DF(L.attn_res_query);
        mj.out = mixed;
        mj.nq = nq;
        mj.ntok = T;
        fs::Mix(s, mj, cfg->rms_eps);
        for (int j = 0; j < 3; ++j) inp[j] = {mixed + (is_swa ? 0 : j) * kEmbd, nq * kEmbd};
      } else {
        kk::Mix(s, States(cur), DF(L.attn_res_query), nq, kEmbd, T, mixed, cfg->rms_eps);
        for (int j = 0; j < 3; ++j) inp[j] = {mixed + (is_swa ? 0 : j) * kEmbd, nq * kEmbd};
      }
    }
    bool ctl_rms_done = false;
    const float* iq = nullptr;
    const float* ik = nullptr;
    const float* iv = nullptr;
    if (msg) {
      if (fast_prefill) {
        fs::CtlPJobs cj{};
        cj.n = 3;
        for (int j = 0; j < 3; ++j) {
          const LoopController& c = L.loop[kStreamQ + j];
          cj.j[j] = {inp[j].p, inp[j].ld, msg + j * kEmbd, 4 * kEmbd, DF(c.down), DF(c.gain),
                     DF(c.forget), gate64 + static_cast<std::size_t>(j) * U * 64,
                     (do_rms_f16 && ctl_mall) ? ctl[0] : ctl[j],
                     (ctl_half && wmma_ctl_p) ? HW(c.down) : nullptr,
                     (ctl_half && wmma_ctl_p) ? HW(c.gain) : nullptr,
                     (ctl_half && wmma_ctl_p) ? HW(c.forget) : nullptr};
        }
        if (do_rms_f16 && ctl_mall) {
          fs::CtlGateOnlyPrefill(s, cj, T, cfg->rms_eps);
          const float* nw[3];
          if (is_swa) {
            nw[0] = nw[1] = nw[2] = DF(L.attn_norm);
          } else {
            nw[0] = DF(L.attn_q_inp_norm);
            nw[1] = DF(L.attn_k_inp_norm);
            nw[2] = DF(L.attn_v_inp_norm);
          }
          void* f16_out[3] = {p_iq16, p_ik16, p_iv16};
          for (int j = 0; j < 3; ++j) {
            fs::CtlApplyOnePrefill(s, cj, j, T);
            const fs::RmsF16Job rj = {
                ctl[0], kEmbd, nw[j], (is_swa && j > 0) ? nullptr : in[j], f16_out[j]};
            fs::RmsNormExactF16(s, &rj, 1, T, cfg->rms_eps);
          }
          iq = in[0];
          ik = in[1];
          iv = in[2];
          iq16_ready = ik16_ready = iv16_ready = true;
          ctl_rms_done = true;
        } else {
          fs::CtlPrefill(s, cj, T, cfg->rms_eps);
          for (int j = 0; j < 3; ++j) inp[j] = {ctl[j], kEmbd};
        }
      } else {
        for (int j = 0; j < 3; ++j) {
          Control(L.loop[kStreamQ + j], inp[j], msg + j * kEmbd, 4 * kEmbd, ctl[j]);
          inp[j] = {ctl[j], kEmbd};
        }
      }
    }
    if (ctl_rms_done) {
      // already normalized into p_iq16/p_ik16/p_iv16 and in[0..2] with ctl[0] MALL reuse
    } else if (normed) {
      iq = in[0];
      ik = is_swa ? in[0] : in[1];
      iv = is_swa ? in[0] : in[2];
    } else if (is_swa) {
      const float* nw = DF(L.attn_norm);
      if (msg) {
        if (do_rms_f16) {
          const fs::RmsF16Job rj[3] = {
              {inp[0].p, inp[0].ld, nw, in[0], p_iq16},
              {inp[1].p, inp[1].ld, nw, nullptr, p_ik16},
              {inp[2].p, inp[2].ld, nw, nullptr, p_iv16},
          };
          fs::RmsNormExactF16(s, rj, 3, T, cfg->rms_eps);
          iq16_ready = ik16_ready = iv16_ready = true;
        } else if (fast_prefill && fast_msg_mix) {
          fs::NormJobs nj{{inp[0].p, inp[1].p, inp[2].p},
                          {nw, nw, nw},
                          {in[0], in[1], in[2]},
                          3,
                          {inp[0].ld, inp[1].ld, inp[2].ld},
                          {kEmbd, kEmbd, kEmbd}};
          fs::Rms(s, nj, cfg->rms_eps, T);
        } else {
          for (int j = 0; j < 3; ++j)
            kk::RmsNorm(s, inp[j].p, inp[j].ld, nw, in[j], kEmbd, kEmbd, T, cfg->rms_eps);
        }
        iq = in[0];
        ik = in[1];
        iv = in[2];
      } else {
        if (do_rms_f16) {
          const fs::RmsF16Job rj = {inp[0].p, inp[0].ld, nw, in[0], p_iq16};
          fs::RmsNormExactF16(s, &rj, 1, T, cfg->rms_eps);
          iq16_ready = true;
        } else if (fast_prefill && fast_msg_mix) {
          fs::NormJobs nj{{inp[0].p}, {nw}, {in[0]}, 1, {inp[0].ld}, {kEmbd}};
          fs::Rms(s, nj, cfg->rms_eps, T);
        } else {
          kk::RmsNorm(s, inp[0].p, inp[0].ld, nw, in[0], kEmbd, kEmbd, T, cfg->rms_eps);
        }
        iq = ik = iv = in[0];
      }
    } else {
      if (do_rms_f16) {
        const fs::RmsF16Job rj[3] = {
            {inp[0].p, inp[0].ld, DF(L.attn_q_inp_norm), in[0], p_iq16},
            {inp[1].p, inp[1].ld, DF(L.attn_k_inp_norm), in[1], p_ik16},
            {inp[2].p, inp[2].ld, DF(L.attn_v_inp_norm), in[2], p_iv16},
        };
        fs::RmsNormExactF16(s, rj, 3, T, cfg->rms_eps);
        iq16_ready = ik16_ready = iv16_ready = true;
      } else if (fast_prefill && fast_msg_mix) {
        fs::NormJobs nj{{inp[0].p, inp[1].p, inp[2].p},
                        {DF(L.attn_q_inp_norm), DF(L.attn_k_inp_norm), DF(L.attn_v_inp_norm)},
                        {in[0], in[1], in[2]},
                        3,
                        {inp[0].ld, inp[1].ld, inp[2].ld},
                        {kEmbd, kEmbd, kEmbd}};
        fs::Rms(s, nj, cfg->rms_eps, T);
      } else {
        kk::RmsNorm(s, inp[0].p, inp[0].ld, DF(L.attn_q_inp_norm), in[0], kEmbd, kEmbd, T,
                    cfg->rms_eps);
        kk::RmsNorm(s, inp[1].p, inp[1].ld, DF(L.attn_k_inp_norm), in[1], kEmbd, kEmbd, T,
                    cfg->rms_eps);
        kk::RmsNorm(s, inp[2].p, inp[2].ld, DF(L.attn_v_inp_norm), in[2], kEmbd, kEmbd, T,
                    cfg->rms_eps);
      }
      iq = in[0];
      ik = in[1];
      iv = in[2];
    }

    PMark("p_a_in");
    // B. projections
    if (fp) {
      const std::size_t n = static_cast<std::size_t>(T) * kEmbd;
      if (!iq16_ready) fs::CvtF16(s, iq, p_iq16, n);
      if (ik != iq && !ik16_ready) fs::CvtF16(s, ik, p_ik16, n);
      if (iv != iq && iv != ik && !iv16_ready) fs::CvtF16(s, iv, p_iv16, n);
      const void* a_q = p_iq16;
      const void* a_k = ik != iq ? p_ik16 : p_iq16;
      const void* a_v = iv == iq ? p_iq16 : (iv == ik ? a_k : p_iv16);
      if (fast_wmma_p) {
        if (a_k == a_q && a_v == a_q) {
          const fs::DenseProjJob jobs[5] = {
              {D(L.attn_q), Qb, kQ},
              {D(L.attn_gate), Gb, kQ},
              {D(L.attn_rel), Rb, kRel},
              {D(L.attn_k), Kb, kKV},
              {D(L.attn_v), Vb, kKV},
          };
          fs::GemmDenseMulti(s, jobs, 5, kEmbd, a_q, T);
        } else {
          const fs::DenseProjJob qjobs[3] = {
              {D(L.attn_q), Qb, kQ},
              {D(L.attn_gate), Gb, kQ},
              {D(L.attn_rel), Rb, kRel},
          };
          fs::GemmDenseMulti(s, qjobs, 3, kEmbd, a_q, T);
          if (a_k == a_v) {
            const fs::DenseProjJob kvjobs[2] = {{D(L.attn_k), Kb, kKV}, {D(L.attn_v), Vb, kKV}};
            fs::GemmDenseMulti(s, kvjobs, 2, kEmbd, a_k, T);
          } else {
            fs::GemmQ8Direct(s, D(L.attn_k), kKV, kEmbd, a_k, Kb, T);
            fs::GemmQ8Direct(s, D(L.attn_v), kKV, kEmbd, a_v, Vb, T);
          }
        }
      } else {
        auto mm = [&](const TensorRef& wt, const void* a, float* out) {
          fs::GemmDense(s, D(wt), static_cast<int>(wt.ne[1]), static_cast<int>(wt.ne[0]), a, out, DenseItems());
        };
        mm(L.attn_q, a_q, Qb);
        mm(L.attn_k, a_k, Kb);
        mm(L.attn_v, a_v, Vb);
        mm(L.attn_rel, a_q, Rb);
        mm(L.attn_gate, a_q, Gb);
      }
    } else {
      G(L.attn_q, iq, kEmbd, Qb, kQ, T);
      G(L.attn_k, ik, kEmbd, Kb, kKV, T);
      G(L.attn_v, iv, kEmbd, Vb, kKV, T);
      G(L.attn_rel, iq, kEmbd, Rb, kRel, T);
      G(L.attn_gate, iq, kEmbd, Gb, kQ, T);
    }
    const float* dk = nullptr;
    const float* dv = nullptr;
    if (fast_prefill && F.tiny_pad) {
      if (!is_swa) {
        const fs::SkinnyJob sj[3] = {
            {iq, kEmbd, F.sink_f, 24, Sb, 24},
            {ik, kEmbd, F.kconv_f, 32, dynK, 32},
            {iv, kEmbd, F.vconv_f, 32, dynV, 32},
        };
        fs::SkinnyPrefillMulti(s, sj, 3, T);
        dk = dynK;
        dv = dynV;
      } else {
        fs::SkinnyPrefill(s, iq, kEmbd, F.sink_f, 24, Sb, 24, T);
      }
    } else {
      G(L.attn_sink_proj, iq, kEmbd, Sb, 24, T);
      if (!is_swa) {
        G(L.attn_k_conv_proj, ik, kEmbd, dynK, 32, T);
        G(L.attn_v_conv_proj, iv, kEmbd, dynV, 32, T);
        dk = dynK;
        dv = dynV;
      }
    }
    const float conv_scale = 1.0f / std::sqrt(static_cast<float>((is_swa ? 1 : 2) * 4 + 1));
    float* cs = slot.conv;
    if (!fc_kv) {
      kk::Conv(s, Kb, cs + kConvOffK * 3, DF(L.attn_k_conv), dk, Kc, T, kKV, 128, conv_scale);
      kk::Conv(s, Vb, cs + kConvOffV * 3, DF(L.attn_v_conv), dv, Vc, T, kKV, 128, conv_scale);
      kk::ConvStateUpdate(s, Kb, cs + kConvOffK * 3, T, kKV);
      kk::ConvStateUpdate(s, Vb, cs + kConvOffV * 3, T, kKV);
    }

    PMark("p_proj");
    // C/D. clips, KV write, attention
    const int ring = is_swa ? static_cast<int>(slot.rows) : 0;
    if (fast_prefill) {
      fs::PrefillAttn pa{};
      pa.n = T;
      pa.pos0 = pos0;
      pa.cap = static_cast<int>(slot.rows);
      pa.swa = is_swa ? 1 : 0;
      pa.k = fc_kv ? Kb : Kc;
      pa.v = fc_kv ? Vb : Vc;
      pa.q = Qb;
      pa.r = Rb;
      pa.qscale = DF(L.attn_q_clip);
      pa.rclip = DF(L.attn_rel_clip);
      pa.kc = slot.k;
      pa.vc = slot.v;
      pa.qn = p_qn16;
      pa.rn = p_rn;
      pa.bt = F.bt;
      pa.sink = Sb;
      pa.gate = Gb;
      pa.out = Ob;
      pa.qk_thr = cfg->qk_clip;
      pa.r_thr = cfg->rel_clip;
      pa.eps = cfg->rms_eps;
      pa.tau_floor = static_cast<float>(cfg->log_scale_floor);
      pa.tau_alpha = cfg->log_scale_alpha;
      pa.is_last_ubatch = is_last_prompt_ubatch ? 1 : 0;
      if (fc_kv) {
        pa.wk = DF(L.attn_k_conv);
        pa.wv = DF(L.attn_v_conv);
        pa.dk = dk;
        pa.dv = dv;
        pa.cs_k = cs + kConvOffK * 3;
        pa.cs_v = cs + kConvOffV * 3;
        pa.conv_scale = conv_scale;
        pa.fuse_kv_conv = 1;
      }
      fs::AttnPrefill(s, pa);
    } else {
      const float* tau_p = is_swa ? nullptr : tau;
      kk::ClipRows(s, Qb, DF(L.attn_q_clip), Qb, 128, 24, T * 24, cfg->qk_clip, tau_p);
      kk::ClipRows(s, Kc, nullptr, Kc, 128, 8, T * 8, cfg->qk_clip, nullptr);
      kk::RmsNorm(s, Vc, 128, nullptr, Vc, 128, 128, T * 8, cfg->rms_eps);
      kk::ClipRows(s, Rb, DF(L.attn_rel_clip), Rb, 16, 24, T * 24, cfg->rel_clip, tau_p);
      kk::KvWrite(s, Kc, Vc, slot.k, slot.v, pos0, T, ring);
      kk::AttnParams ap{};
      ap.pos0 = pos0;
      ap.t_count = T;
      ap.window = is_swa ? static_cast<int>(cfg->n_swa) : 0;
      ap.ring_rows = ring;
      ap.extent = static_cast<int>(cfg->rel_extent);
      ap.scale = 1.0f / std::sqrt(128.0f);
      kk::Attention(s, ap, Qb, Rb, DF(L.attn_rel_bias), Sb, slot.k, slot.v, Ob);
      kk::MulSigmoid(s, Ob, Gb, T * kQ);
    }
    PMark("p_attn");
    if (fast_prefill && F.oproj) {
      fs::CvtF16(s, Ob, p_ob16, static_cast<std::size_t>(T) * kQ);
      if (fast_wmma_p)
        fs::GemmQ8Direct(s, D(L.attn_output), kEmbd, kQ, p_ob16, AOp, T);
      else
        fs::GemmDense(s, D(L.attn_output), kEmbd, kQ, p_ob16, AOp, DenseItems());
    } else {
      G(L.attn_output, Ob, kQ, AOp, kEmbd, T);
    }
    if (fc_attn) {
      float* blk_dst = (ip % cfg->attn_res_block == 0) ? blocks[nblocks++] : nullptr;
      fs::PostConvResidPrefill(s, AOp, cs + kConvOffAttn * 3, DF(L.attn_post_conv), cur, blk_dst, T,
                               1.0f / std::sqrt(5.0f));
      PMark("p_oproj");
    } else {
      kk::Conv(s, AOp, cs + kConvOffAttn * 3, DF(L.attn_post_conv), nullptr, AO, T, kEmbd, 128,
               1.0f / std::sqrt(5.0f));
      kk::ConvStateUpdate(s, AOp, cs + kConvOffAttn * 3, T, kEmbd);

      PMark("p_oproj");
      // E. residual / block bookkeeping
      if (ip % cfg->attn_res_block == 0) {
        kk::Copy(s, inpSA, blocks[nblocks++], T * kEmbd);
        kk::Copy(s, AO, cur, T * kEmbd);
      } else {
        kk::Add(s, inpSA, AO, cur, T * kEmbd);
      }
    }
    // ffn_inp = cur

    // F. MoE input
    const float* hin = mixf;
    bool h_done = false;
    bool h16_ready = false;
    if (fast_prefill && !msg) {
      fs::MixJob mj{};
      kk::MixStates st = States(cur);
      for (int i = 0; i < st.n; ++i) mj.st[mj.n++] = st.ptr[i];
      mj.query = DF(L.ffn_res_query);
      mj.nq = 1;
      mj.ntok = T;
      mj.outq[0] = h;
      mj.nw[0] = DF(L.ffn_norm);
      if (lf[ip].moe >= 0 && fast_rms_f16) {
        mj.outq16[0] = p_h16;
        h16_ready = true;
      }
      fs::Mix(s, mj, cfg->rms_eps);
      h_done = true;
    } else if (fast_prefill && fast_msg_mix) {
      fs::MixJob mj{};
      kk::MixStates st = States(cur);
      for (int i = 0; i < st.n; ++i) mj.st[mj.n++] = st.ptr[i];
      mj.query = DF(L.ffn_res_query);
      mj.out = mixf;
      mj.nq = 1;
      mj.ntok = T;
      fs::Mix(s, mj, cfg->rms_eps);
    } else {
      kk::Mix(s, States(cur), DF(L.ffn_res_query), 1, kEmbd, T, mixf, cfg->rms_eps);
    }
    if (msg) {
      if (fast_prefill) {
        const LoopController& c = L.loop[kStreamFfn];
        fs::CtlPJobs cj{};
        cj.n = 1;
        cj.j[0] = {mixf, kEmbd, msg + 3 * kEmbd, 4 * kEmbd, DF(c.down), DF(c.gain), DF(c.forget),
                   gate64, ctl[0],
                   (ctl_half && wmma_ctl_p) ? HW(c.down) : nullptr,
                   (ctl_half && wmma_ctl_p) ? HW(c.gain) : nullptr,
                   (ctl_half && wmma_ctl_p) ? HW(c.forget) : nullptr};
        fs::CtlPrefill(s, cj, T, cfg->rms_eps);
      } else {
        Control(L.loop[kStreamFfn], {mixf, kEmbd}, msg + 3 * kEmbd, 4 * kEmbd, ctl[0]);
      }
      hin = ctl[0];
    }
    if (!h_done) {
      if (fast_prefill && lf[ip].moe >= 0 && fast_rms_f16) {
        const fs::RmsF16Job rj = {hin, kEmbd, DF(L.ffn_norm), h, p_h16};
        fs::RmsNormExactF16(s, &rj, 1, T, cfg->rms_eps);
        h16_ready = true;
      } else if (fast_prefill && fast_msg_mix) {
        fs::NormJobs nj{{hin}, {DF(L.ffn_norm)}, {h}, 1, {kEmbd}, {kEmbd}};
        fs::Rms(s, nj, cfg->rms_eps, T);
      } else {
        kk::RmsNorm(s, hin, kEmbd, DF(L.ffn_norm), h, kEmbd, kEmbd, T, cfg->rms_eps);
      }
    }

    PMark("p_f_in");
    // G. MoE
    const bool fuse_ffn_tail = fc_ffn && (lf[ip].moe >= 0);
    int moe_k_eff = 8;
    int moe_prefix_cut = 0;
    if (fast_prefill && fs::LossyPrefillEnabled() && moe_topk_p < 8 && prompt_end_pos > 0) {
      moe_k_eff = moe_topk_p;
      const int end_pos = pos0 + T;
      const int tail_start = prompt_end_pos - moe_tail_exact;
      if (end_pos <= tail_start) moe_prefix_cut = T;
      else if (tail_start > pos0) moe_prefix_cut = tail_start - pos0;
    }
    Moe(L, lf[ip], fuse_ffn_tail, h16_ready, moe_prefix_cut, moe_k_eff);
    PMark("p_moe");
    if (fuse_ffn_tail) {
      fs::SumPairsConvResidPrefill(s, ye, cs + kConvOffFfn * 3, DF(L.ffn_post_conv), cur, T,
                                   1.0f / std::sqrt(5.0f), moe_prefix_cut, moe_k_eff);
    } else {
      kk::Conv(s, moe, cs + kConvOffFfn * 3, DF(L.ffn_post_conv), nullptr, AO, T, kEmbd, 128,
               1.0f / std::sqrt(5.0f));
      kk::ConvStateUpdate(s, moe, cs + kConvOffFfn * 3, T, kEmbd);
      kk::Add(s, cur, AO, cur, T * kEmbd);
    }
    PMark("p_tail");
  }

  /// Work items of a dense GEMM over the T tokens of the running ubatch (tiles of 64 tokens).
  fs::GemmItems DenseItems() {
    return {dn_nitems, dn_ie, dn_is, dn_in, (T + 63) / 64};
  }
  void UploadDenseItems() {
    const int nt = (T + 63) / 64;
    dn_host.assign(static_cast<std::size_t>(1 + 3 * (U / 64 + 2)), 0);
    const int stride = U / 64 + 2;
    dn_host[0] = nt;
    for (int i = 0; i < nt; ++i) {
      dn_host[1 + i] = 0;
      dn_host[1 + stride + i] = i * 64;
      dn_host[1 + 2 * stride + i] = std::min(64, T - i * 64);
    }
    Check(hipMemcpyAsync(dn_nitems, dn_host.data(), 4, hipMemcpyHostToDevice, s), "items");
    Check(hipMemcpyAsync(dn_ie, dn_host.data() + 1, stride * 4, hipMemcpyHostToDevice, s), "items");
    Check(hipMemcpyAsync(dn_is, dn_host.data() + 1 + stride, stride * 4, hipMemcpyHostToDevice, s), "items");
    Check(hipMemcpyAsync(dn_in, dn_host.data() + 1 + 2 * stride, stride * 4, hipMemcpyHostToDevice, s),
          "items");
  }

  void Moe(const LayerWeights& L, const LayerFast& F, bool skip_sum = false, bool h16_ready = false,
           int moe_prefix_cut = 0, int moe_k_eff = 8) {
    const int E = static_cast<int>(cfg->n_expert), K = static_cast<int>(cfg->n_expert_used);
    const int nff = static_cast<int>(cfg->n_ff_expert);
    if (fast_prefill && ctl_half && wmma_ctl_p && fs::LossyPrefillEnabled() && F.moe >= 0 && T >= 256) {
      if (!h16_ready) {
        fs::CvtF16(s, h, p_h16, static_cast<std::size_t>(T) * kEmbd);
        h16_ready = true;
      }
      fs::RouterWmmaF16(s, HW(L.ffn_gate_inp), p_h16, rlog, T);
    } else if (fast_prefill)
      fs::RouterPrefill(s, DF(L.ffn_gate_inp), h, rlog, T);
    else
      G(L.ffn_gate_inp, h, kEmbd, rlog, E, T);
    if (fast_prefill && K == 8 && E == 128)
      fs::TopkPrefill(s, rlog, DF(L.exp_probs_b), ids_d, wts, T, cfg->expert_weights_scale,
                      moe_prefix_cut, moe_k_eff);
    else
      kk::RouterTopK(s, rlog, DF(L.exp_probs_b), ids_d, wts, T, E, K, cfg->expert_weights_scale);
    const int P = T * K;
    PMark("p_router");
    if (fast_prefill && F.moe >= 0) {
      const int tile = T >= 1024 ? (fs::MoeTilePref() >= 128 ? 128 : fs::MoeTilePref()) : 32;
      const int max_items = (P + tile - 1) / tile + E;
      fs::MoeRoute(s, ids_d, wts, P, tile, mws);
      if (!h16_ready) fs::CvtF16(s, h, p_h16, static_cast<std::size_t>(T) * kEmbd);
      PMark("p_route");
      fs::MoeGuPrefill(s, F.moe, tile, D(L.ffn_gate_up_exps),
                       L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr, p_h16, p_act16, mws,
                       max_items, cfg->situ_beta, cfg->situ_linear_beta, nff);
      PMark("p_gu");
      // per-(token, slot) outputs go to `ye`, then are summed in slot order (no f32 atomics: two
      // identical prefills must give identical bits, which the cache and seeded sampling rely on)
      fs::MoeDownPrefill(s, F.moe, tile, D(L.ffn_down_exps),
                         L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr, p_act16, moe, ye, T, mws,
                         max_items, kEmbd, !skip_sum, moe_prefix_cut, moe_k_eff);
      return;
    }
    fs::RouteBuild(s, ids_d, P, E, off_d, sorted_d);
    kk::MoeGemm(s, static_cast<int>(L.ffn_gate_up_exps.type), D(L.ffn_gate_up_exps), 2 * nff,
                kEmbd, E, L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr, h, kEmbd, K,
                sorted_d, off_d, gu, 2 * nff, P);
    kk::Situ(s, gu, act, nff, P, cfg->situ_beta, cfg->situ_linear_beta);
    kk::MoeGemm(s, static_cast<int>(L.ffn_down_exps.type), D(L.ffn_down_exps), kEmbd, nff, E,
                L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr, act, nff, 0, sorted_d, off_d,
                ye, kEmbd, P);
    kk::MoeCombine(s, ye, wts, moe, kEmbd, T, K);
  }

  // =============================================================================================
  // Decode (T = 1): the whole 48-visit step as one HIP graph per attention-split bucket. All
  // position / token / session state is read from device memory (d_step, d_tbl).
  // =============================================================================================
  const float* DS(const TensorRef& t) const { return static_cast<const float*>(dw.Ptr(t)); }

  void GenericG(const TensorRef& wt, const float* x, float* out, int rows = 0) {
    kk::Gemm(ds, static_cast<int>(wt.type), D(wt), rows ? rows : static_cast<int>(wt.ne[1]),
             static_cast<int>(wt.ne[0]), x, static_cast<int>(wt.ne[0]), out,
             rows ? rows : static_cast<int>(wt.ne[1]), 1);
  }

  // the post-conv + residual of the last op is deferred so that the next mix can absorb it
  struct Pending {
    bool on = false;
    int slot_idx = 0;
    fs::ConvResidArgs a{};
  } pend;
  void FlushPending() {
    if (!pend.on) return;
    if (tree_verify)
      fs::ConvResidTree(ds, pend.a, nb, d_conv_in, d_tree_meta, d_tree_conv_rec, pend.slot_idx);
    else if (seq_verify)
      fs::ConvResidSeq(ds, pend.a, nb, d_conv_snap, pend.slot_idx);
    else
      fs::ConvResid(ds, pend.a, nb);
    pend.on = false;
  }

  void DMix(const float* last, const float* query, int nq, float* out,
            const float* const* nw = nullptr, int ostride = 0) {
    fs::MixJob mj{};
    mj.ntok = nb;
    mj.ostride = ostride;
    for (int i = 0; i < d_ns; ++i) mj.st[mj.n++] = d_states[i];
    mj.st[mj.n++] = last;
    mj.query = query;
    mj.out = out;
    mj.nq = nq;
    if (nw)
      for (int q = 0; q < nq; ++q) mj.nw[q] = nw[q];
    if (pend.on) {
      if (!seq_verify && !tree_verify && nq == 1) {
        mj.has_cr = 1;
        mj.cr = pend.a;
        pend.on = false;
      } else {
        FlushPending();
      }
    }
    fs::Mix(ds, mj, cfg->rms_eps);
  }

  float* NewBlock() {
    if (nblk_alloc >= 16) throw std::runtime_error("inkling2: too many blocks");
    return d_blk[nblk_alloc++];
  }

  void DLayer(int ip, int slot_idx, const float* msg, int bucket_ctx) {
    const LayerWeights& L = w->layers[ip];
    const LayerFast& F = lf[ip];
    const bool swa = !L.is_global;
    float* cur = d_cur;
    const fs::SlotEntry* slot = d_tbl + slot_idx;
    const int* pos = d_step + kMaxB;

    // A. attention inputs
    const float* inp[3] = {cur, cur, cur};
    const bool three = msg || !swa;  // separate q / k / v inputs
    bool normed = false;             // the mix already wrote the normalised inputs into d_in
    if (L.attn_res_query) {
      const int nq = swa ? 1 : 3;
      if (!msg) {
        const float* nwp[3];
        for (int j = 0; j < 3; ++j)
          nwp[j] = swa ? DS(L.attn_norm)
                       : DS(j == 0 ? L.attn_q_inp_norm : j == 1 ? L.attn_k_inp_norm : L.attn_v_inp_norm);
        DMix(cur, DS(L.attn_res_query), nq, d_in, nwp, kSIn);
        normed = true;
      } else {
        DMix(cur, DS(L.attn_res_query), nq, d_mixed, nullptr, kSIn);
        for (int j = 0; j < 3; ++j) inp[j] = d_mixed + (swa ? 0 : j) * kEmbd;
      }
    } else {
      FlushPending();
    }
    if (msg) {
      fs::CtlJobs cj{};
      cj.n = 3;
      for (int j = 0; j < 3; ++j) {
        const LoopController& c = L.loop[kStreamQ + j];
        cj.x[j] = inp[j];
        cj.msg[j] = msg + j * kEmbd;
        cj.down[j] = HW(c.down);
        cj.gain[j] = HW(c.gain);
        cj.forget[j] = HW(c.forget);
        cj.half = ctl_half;
        cj.g64[j] = d_g64 + j * 64;
        cj.out[j] = d_ctl + j * kEmbd;
        cj.xs[j] = kSIn;
        cj.ms[j] = kSCtl;
        cj.gs[j] = 4 * 64;
        cj.os[j] = kSCtl;
        inp[j] = cj.out[j];
      }
      fs::CtlGate(ds, cj, cfg->rms_eps, nb);
      fs::CtlApply(ds, cj, nb);
    }
    if (!normed) {
      fs::NormJobs nj{};
      nj.n = three ? 3 : 1;
      for (int j = 0; j < nj.n; ++j) {
        nj.x[j] = inp[j];
        nj.out[j] = d_in + j * kEmbd;
        nj.xs[j] = msg ? kSCtl : kEmbd;
        nj.os[j] = kSIn;
        nj.w[j] = swa ? DS(L.attn_norm)
                      : DS(j == 0 ? L.attn_q_inp_norm : j == 1 ? L.attn_k_inp_norm : L.attn_v_inp_norm);
      }
      fs::Rms(ds, nj, cfg->rms_eps, nb);
    }
    Mark("a_in");
    const float* iq = d_in;
    const float* ik = three ? d_in + kEmbd : d_in;
    const float* iv = three ? d_in + 2 * kEmbd : d_in;

    if (pf_pending) {
      Join();
      pf_pending = false;
    }
    // B. projections: Q [3072] | gate [3072] | rel [384] | K [1024] | V [1024]
    float* Qb = d_proj;
    float* Gb = d_proj + 3072;
    float* Rb = d_proj + 6144;
    float* Kb = d_proj + 6528;
    float* Vb = d_proj + 7552;
    const bool fuse_tiny = F.tiny && F.proj;  // sink / dynamic-tap rows ride in the projection launch
    const bool side = false;
    if (F.proj) {
      fs::ProjSpec ps{};
      const TensorRef* ws[5] = {&L.attn_q, &L.attn_gate, &L.attn_rel, &L.attn_k, &L.attn_v};
      const int in_idx[5] = {0, 0, 0, three ? 1 : 0, three ? 2 : 0};
      ps.n = 5;
      for (int i = 0; i < 5; ++i) {
        ps.w[i] = D(*ws[i]);
        ps.m[i] = static_cast<int>(ws[i]->ne[1]);
        ps.in[i] = in_idx[i];
      }
      if (fuse_tiny) {
        auto add = [&](const TensorRef& t, int in, float* y, int rows, int ys) {
          ps.tw[ps.tn] = D(t);
          ps.ttype[ps.tn] = static_cast<int>(t.type);
          ps.trows[ps.tn] = rows;
          ps.tin[ps.tn] = in;
          ps.ty[ps.tn] = y;
          ps.tys[ps.tn] = ys;
          ++ps.tn;
        };
        add(L.attn_sink_proj, 0, d_sink, 24, 24);
        if (!swa) {
          add(L.attn_k_conv_proj, three ? 1 : 0, d_dyn, 32, 64);
          add(L.attn_v_conv_proj, three ? 2 : 0, d_dyn + 32, 32, 64);
        }
      }
      fs::ProjMulti(ds, ps, d_in, three ? 3 : 1, d_proj, nb, kSIn, kSProj);
      if (dbg_dbl) fs::ProjMulti(ds, ps, d_in, three ? 3 : 1, d_proj, nb, kSIn, kSProj);
    } else {
      GenericG(L.attn_q, iq, Qb);
      GenericG(L.attn_gate, iq, Gb);
      GenericG(L.attn_rel, iq, Rb);
      GenericG(L.attn_k, ik, Kb);
      GenericG(L.attn_v, iv, Vb);
    }
    float* dynK = d_dyn;
    float* dynV = d_dyn + 32;
    if (side) {
      Join();
    } else if (fuse_tiny) {
      // computed inside the projection launch
    } else if (F.tiny) {
      fs::TinyJobs tj{};
      tj.n = 0;
      auto add = [&](const TensorRef& t, const float* x, float* y, int rows) {
        tj.w[tj.n] = D(t);
        tj.type[tj.n] = static_cast<int>(t.type);
        tj.x[tj.n] = x;
        tj.y[tj.n] = y;
        tj.rows[tj.n] = rows;
        tj.xs[tj.n] = kSIn;
        tj.ys[tj.n] = (y == d_sink) ? 24 : 64;
        ++tj.n;
      };
      add(L.attn_sink_proj, iq, d_sink, 24);
      if (!swa) {
        add(L.attn_k_conv_proj, ik, dynK, 32);
        add(L.attn_v_conv_proj, iv, dynV, 32);
      }
      fs::Tiny(ds, tj, nb);
    } else {
      GenericG(L.attn_sink_proj, iq, d_sink);
      if (!swa) {
        GenericG(L.attn_k_conv_proj, ik, dynK);
        GenericG(L.attn_v_conv_proj, iv, dynV);
      }
    }

    Mark("proj");
    // C. conv + clip + KV write
    {
      fs::KvPrepArgs ka{};
      ka.k = Kb;
      ka.v = Vb;
      ka.dk = swa ? nullptr : dynK;
      ka.dv = swa ? nullptr : dynV;
      ka.wk = DS(L.attn_k_conv);
      ka.wv = DS(L.attn_v_conv);
      ka.slot = slot;
      ka.conv_off_k = kConvOffK;
      ka.conv_off_v = kConvOffV;
      ka.pos = pos;
      ka.scale = 1.0f / std::sqrt(static_cast<float>((swa ? 1 : 2) * 4 + 1));
      ka.qk_thr = cfg->qk_clip;
      ka.eps = cfg->rms_eps;
      ka.ld = kSProj;
      ka.ldd = 64;
      if (tree_verify)
        fs::KvPrepTree(ds, ka, nb, d_tree_meta, d_tree_conv_rec, slot_idx);
      else if (seq_verify)
        fs::KvPrepSeq(ds, ka, nb, d_conv_snap, slot_idx);
      else
        fs::KvPrep(ds, ka, nb);
    }

    Mark("kvprep");
    // D. attention + gate
    {
      fs::AttnArgs aa{};
      aa.slot = slot;
      aa.pos = pos;
      aa.q = Qb;
      aa.r = Rb;
      aa.qscale = DS(L.attn_q_clip);
      aa.rclip = DS(L.attn_rel_clip);
      aa.bt = F.bt;
      aa.sink = d_sink;
      aa.gate = Gb;
      aa.out = d_ob;
      aa.ws_o = d_ws_o;
      aa.ws_m = d_ws_m;
      aa.ws_l = d_ws_l;
      const bool use_attn_seq = seq_verify && attn_seq && nb >= 2 && nb <= 5;
      aa.swa = swa ? 1 : 0;
      if (swa) {
        aa.chunk = 128;
        aa.nsplit = use_attn_seq ? 9 : 8;
      } else {
        int chunk = std::clamp(bucket_ctx / 32, 128, 2048);
        chunk = std::max(chunk, (bucket_ctx / 256 + 63) / 64 * 64);
        aa.chunk = chunk;
        aa.nsplit = (bucket_ctx + chunk - 1) / chunk;
      }
      aa.qk_thr = cfg->qk_clip;
      aa.r_thr = cfg->rel_clip;
      aa.tau_floor = static_cast<float>(cfg->log_scale_floor);
      aa.tau_alpha = cfg->log_scale_alpha;
      aa.ldp = kSProj;
      aa.ws_tok = static_cast<int>(kMaxSplit * 8 * 12);
      if (tree_verify)
        fs::AttnDecodeTree(ds, aa, nb, d_tree_meta);
      else if (use_attn_seq)
        fs::AttnDecodeSeq(ds, aa, nb);
      else
        fs::AttnDecode(ds, aa, nb);
    }
    Mark("attn");
    if (F.oproj)
      fs::GemvQ8(ds, kQ, D(L.attn_output), d_ob, d_ao, kEmbd, 0.f, nb);
    else
      GenericG(L.attn_output, d_ob, d_ao);
    {
      fs::ConvResidArgs ca{};
      ca.x = d_ao;
      ca.w = DS(L.attn_post_conv);
      ca.slot = slot;
      ca.conv_off = kConvOffAttn;
      ca.scale = 1.0f / std::sqrt(5.0f);
      ca.cur = cur;
      ca.blk = nullptr;
      if (ip % static_cast<int>(cfg->attn_res_block) == 0) {
        ca.blk = NewBlock();
        d_states[d_ns++] = ca.blk;
      }
      pend.on = true;
      pend.slot_idx = slot_idx;
      pend.a = ca;
    }
    Mark("oproj_conv");

    // F. MoE input
    if (!msg) {
      const float* nwp[1] = {DS(L.ffn_norm)};
      DMix(cur, DS(L.ffn_res_query), 1, d_h, nwp);
    } else {
      DMix(cur, DS(L.ffn_res_query), 1, d_mixf);
      fs::CtlJobs cj{};
      cj.n = 1;
      const LoopController& c = L.loop[kStreamFfn];
      cj.x[0] = d_mixf;
      cj.msg[0] = msg + 3 * kEmbd;
      cj.down[0] = HW(c.down);
      cj.gain[0] = HW(c.gain);
      cj.forget[0] = HW(c.forget);
      cj.half = ctl_half;
      cj.g64[0] = d_g64;
      cj.out[0] = d_ctl;
      cj.xs[0] = kEmbd;
      cj.ms[0] = kSCtl;
      cj.gs[0] = 4 * 64;
      cj.os[0] = kSCtl;
      fs::CtlGate(ds, cj, cfg->rms_eps, nb);
      fs::CtlApply(ds, cj, nb);
      fs::NormJobs nj{};
      nj.n = 1;
      nj.x[0] = d_ctl;
      nj.w[0] = DS(L.ffn_norm);
      nj.out[0] = d_h;
      nj.xs[0] = kSCtl;
      nj.os[0] = kEmbd;
      fs::Rms(ds, nj, cfg->rms_eps, nb);
    }
    Mark("moe_in");

    // G. MoE
    const int E = static_cast<int>(cfg->n_expert);
    const int nff = static_cast<int>(cfg->n_ff_expert);
    fs::Router(ds, HW(L.ffn_gate_inp), DS(L.exp_probs_b), d_h, d_rlog, d_counter, d_ids8, d_wts8,
               cfg->expert_weights_scale, nb, ctl_half);
    Mark("router");
    if (F.moe >= 0) {
      if (moe_coal_v2 && down_e && nb >= moe_coal_min_nb) {
        fs::BuildMoeCoal(ds, d_ids8, d_wts8, nb * 8, d_moe_coal);
        fs::QuantRows(ds, kEmbd, F.moe, d_h, nb, d_gu_aq, d_gu_asc);
        fs::MoeGuCoalV2(ds, F.moe, D(L.ffn_gate_up_exps), L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                        d_gu_aq, d_gu_asc, d_moe_coal, d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, nb);
        Mark("moe_gu");
        fs::QuantRows(ds, nff, F.moe, d_act8, nb * 8, d_dn_aq, d_dn_asc);
        fs::MoeDownECoalV2(ds, F.moe, D(L.ffn_down_exps), L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                           d_dn_aq, d_dn_asc, d_moe_coal, d_moe_part, kEmbd, nb);
      } else if (moe_coal && down_e && nb >= 2) {
        fs::BuildMoeCoal(ds, d_ids8, d_wts8, nb * 8, d_moe_coal);
        fs::MoeGuCoal(ds, F.moe, D(L.ffn_gate_up_exps), L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                      d_h, d_moe_coal, d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, nb);
        Mark("moe_gu");
        fs::MoeDownECoal(ds, F.moe, D(L.ffn_down_exps), L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                         d_act8, d_moe_coal, d_moe_part, kEmbd, nb);
      } else if (down_e && nb >= moe_split_min) {
        fs::BuildMoeSplit(ds, d_ids8, d_wts8, nb * 8, d_moe_solo, d_moe_dup);
        fs::QuantRows(ds, kEmbd, F.moe, d_h, nb, d_gu_aq, d_gu_asc);
        fs::MoeGuSolo(ds, F.moe, D(L.ffn_gate_up_exps), L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                      d_h, d_ids8, d_moe_solo, d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, nb);
        fs::MoeGuDup(ds, F.moe, D(L.ffn_gate_up_exps), L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                     d_gu_aq, d_gu_asc, d_moe_dup, d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, nb);
        Mark("moe_gu");
        fs::QuantRows(ds, nff, F.moe, d_act8, nb * 8, d_dn_aq, d_dn_asc);
        fs::MoeDownESolo(ds, F.moe, D(L.ffn_down_exps), L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                         d_act8, d_ids8, d_wts8, d_moe_solo, d_moe_part, kEmbd, nb);
        fs::MoeDownEDup(ds, F.moe, D(L.ffn_down_exps), L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                        d_dn_aq, d_dn_asc, d_moe_dup, d_moe_part, kEmbd, nb);
      } else if (moe_preq && down_e) {
        fs::QuantRows(ds, kEmbd, F.moe, d_h, nb, d_gu_aq, d_gu_asc);
        fs::MoeGuPreq(ds, F.moe, D(L.ffn_gate_up_exps), L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                      d_gu_aq, d_gu_asc, d_ids8, d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, nb);
        Mark("moe_gu");
        fs::QuantRows(ds, nff, F.moe, d_act8, nb * 8, d_dn_aq, d_dn_asc);
        fs::MoeDownEPreq(ds, F.moe, D(L.ffn_down_exps), L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                         d_dn_aq, d_dn_asc, d_ids8, d_wts8, d_moe_part, kEmbd, nb);
      } else {
        fs::MoeGu(ds, F.moe, D(L.ffn_gate_up_exps), L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                  d_h, d_ids8, d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, nb);
        Mark("moe_gu");
        if (down_e)
          fs::MoeDownE(ds, F.moe, D(L.ffn_down_exps), L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                       d_act8, d_ids8, d_wts8, d_moe_part, kEmbd, nb);
        else
          fs::MoeDown(ds, F.moe, D(L.ffn_down_exps), L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                      d_act8, d_ids8, d_wts8, d_moe, kEmbd, nb);
      }
    } else {
      fs::RouteBuild(ds, d_ids8, 8, E, off_d, sorted_d);
      kk::MoeGemm(ds, static_cast<int>(L.ffn_gate_up_exps.type), D(L.ffn_gate_up_exps), 2 * nff,
                  kEmbd, E, L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr, d_h, kEmbd, 8,
                  sorted_d, off_d, gu, 2 * nff, 8);
      kk::Situ(ds, gu, act, nff, 8, cfg->situ_beta, cfg->situ_linear_beta);
      kk::MoeGemm(ds, static_cast<int>(L.ffn_down_exps.type), D(L.ffn_down_exps), kEmbd, nff, E,
                  L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr, act, nff, 0, sorted_d, off_d, ye,
                  kEmbd, 8);
      kk::MoeCombine(ds, ye, d_wts8, d_moe, kEmbd, 1, 8);
    }
    {
      fs::ConvResidArgs ca{};
      ca.x = (F.moe >= 0 && down_e) ? d_moe_part : d_moe;
      ca.nsum = (F.moe >= 0 && down_e) ? 8 : 0;
      ca.w = DS(L.ffn_post_conv);
      ca.slot = slot;
      ca.conv_off = kConvOffFfn;
      ca.scale = 1.0f / std::sqrt(5.0f);
      ca.cur = cur;
      ca.blk = nullptr;
      pend.on = true;
      pend.slot_idx = slot_idx;
      pend.a = ca;
    }
    Mark("moe_dn_tail");
    if (pf_proj_bytes > 0 && visit_no + 1 < static_cast<int>(visit_ip.size())) {
      const LayerWeights& N = w->layers[visit_ip[visit_no + 1]];
      if (lf[visit_ip[visit_no + 1]].proj) {
        fs::PrefetchJob pj{};
        const TensorRef* ws[5] = {&N.attn_q, &N.attn_gate, &N.attn_rel, &N.attn_k, &N.attn_v};
        std::size_t left = pf_proj_bytes;
        for (int i = 0; i < 5 && left > 0; ++i) {
          const std::size_t n = std::min(left, ws[i]->size_bytes);
          pj.p[pj.n] = D(*ws[i]);
          pj.bytes[pj.n++] = n;
          left -= n;
        }
        Fork();
        fs::Prefetch(ds2, pj, d_pf_sink, pf_blocks);
        pf_pending = true;
      }
    }
    ++visit_no;
    if (dbg_tap && !use_graph) {
      FlushPending();
      Check(hipStreamSynchronize(ds), "dbg sync");
      float h[4 * kEmbd];
      Check(hipMemcpy(h, d_cur, nb * kEmbd * 4, hipMemcpyDeviceToHost), "dbg copy");
      for (int b = 0; b < nb; ++b) {
        double sum = 0;
        for (int i = 0; i < kEmbd; ++i) sum += std::abs(h[b * kEmbd + i]);
        std::fprintf(stderr, "TAP ip=%d slot=%d tok=%d cur0=%.6f sumabs=%.6f\n", ip, slot_idx, b, h[b * kEmbd], sum);
      }
    }
  }

  /// Enqueues the whole decode step on `ds` (captured or run directly).
  void BuildDecode(int bucket_ctx) {
    float* cur = d_cur;
    pend.on = false;
    Mark("start");
    kk::EmbedRows(ds, static_cast<int>(w->token_embd.type), D(w->token_embd), kEmbd, d_step, nb, cur,
                  kEmbd);
    kk::RmsNorm(ds, cur, kEmbd, DS(w->token_embd_norm), cur, kEmbd, kEmbd, nb, cfg->rms_eps);
    nblk_alloc = 0;
    d_ns = 0;
    fork_n = 0;
    pf_pending = false;
    visit_no = 0;
    visit_ip.clear();
    for (int ip = 0; ip < static_cast<int>(cfg->core_start); ++ip) visit_ip.push_back(ip);
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass)
      for (int ip = static_cast<int>(cfg->core_start); ip < static_cast<int>(cfg->core_end); ++ip) visit_ip.push_back(ip);
    for (int ip = static_cast<int>(cfg->core_end); ip < static_cast<int>(cfg->n_phys); ++ip) visit_ip.push_back(ip);
    auto maybe_tap_d = [&](int v_id) {
      if (!capture_taps || (!eng->dspark_ && !eng->dflash2_)) return;
      const auto& tv = eng->dflash2_ ? eng->dflash2_->target_visits() : eng->dspark_->target_visits();
      for (int k = 0; k < 3; ++k) {
        if (tv[k] == v_id) {
          FlushPending();
          Check(hipMemcpyAsync(d_taps[k], cur, static_cast<std::size_t>(nb) * kEmbd * 4,
                               hipMemcpyDeviceToDevice, ds),
                "dspark tap");
        }
      }
    };
    int v_id = 0;
    for (int ip = 0; ip < static_cast<int>(cfg->core_start); ++ip) {
      maybe_tap_d(v_id++);
      DLayer(ip, ip, nullptr, bucket_ctx);
    }
    FlushPending();
    Check(hipMemcpyAsync(d_prelude, cur, nb * kEmbd * 4, hipMemcpyDeviceToDevice, ds), "prelude");
    const int prelude_n = d_ns;
    const int core_len = static_cast<int>(cfg->CoreLen());
    const float* bank[16];
    int bank_n = 0;
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass) {
      if (pass > 0) {
        FlushPending();
        bank_n = 0;
        for (int i = prelude_n + 1; i < d_ns; ++i) bank[bank_n++] = d_states[i];
        Check(hipMemcpyAsync(d_bankout, cur, nb * kEmbd * 4, hipMemcpyDeviceToDevice, ds), "bankout");
        Check(hipMemcpyAsync(cur, d_prelude, nb * kEmbd * 4, hipMemcpyDeviceToDevice, ds), "restore");
        d_ns = prelude_n;
      }
      for (int ip = static_cast<int>(cfg->core_start); ip < static_cast<int>(cfg->core_end); ++ip) {
        maybe_tap_d(v_id++);
        if (pass == 0) {
          DLayer(ip, ip, nullptr, bucket_ctx);
        } else {
          fs::MixJob mj{};
          mj.ntok = nb;
          for (int i = 0; i < bank_n; ++i) mj.st[mj.n++] = bank[i];
          mj.st[mj.n++] = d_bankout;
          mj.query = msgq[ip];
          mj.out = d_msgs;
          mj.nq = 4;
          fs::Mix(ds, mj, cfg->rms_eps);
          const int slot = static_cast<int>(cfg->n_phys) + (pass - 1) * core_len +
                           (ip - static_cast<int>(cfg->core_start));
          DLayer(ip, slot, d_msgs, bucket_ctx);
        }
      }
    }
    for (int ip = static_cast<int>(cfg->core_end); ip < static_cast<int>(cfg->n_phys); ++ip) {
      maybe_tap_d(v_id++);
      DLayer(ip, ip, nullptr, bucket_ctx);
    }
    DMix(cur, DS(w->output_res_query), 1, d_mixf);
    kk::RmsNorm(ds, d_mixf, kEmbd, DS(w->output_norm), d_hn, kEmbd, kEmbd, nb, cfg->rms_eps);
    if (capture_taps && (eng->dspark_ || eng->dflash2_)) {
      Check(hipMemcpyAsync(d_taps[3], d_hn, static_cast<std::size_t>(nb) * kEmbd * 4,
                           hipMemcpyDeviceToDevice, ds),
            "spec tap3");
    }
    const int V = static_cast<int>(cfg->n_vocab_text);
    if (head_fast) {
      fs::GemvQ8(ds, kEmbd, D(w->output), d_hn, logits_d, V, cfg->logit_softcap, nb);
    } else {
      kk::Gemm(ds, static_cast<int>(w->output.type), D(w->output), V, kEmbd, d_hn, kEmbd, logits_d, V, 1);
      kk::Softcap(ds, logits_d, V, cfg->logit_softcap);
    }
    Mark("head");
  }

  static int BucketCtx(int pos) {
    int c = 2048;
    while (c < pos + 1) c *= 2;
    return c;
  }

  /// Captures the decode step of the current `nb` and `ctx` into a graph. Returns graphs.end() when the capture
  /// was invalidated: the cache adapter issues hipMemcpy on the legacy stream from other threads without the
  /// engine mutex, and the runtime can refuse such a copy while a capture is open even in thread-local mode.
  std::map<int, hipGraphExec_t>::iterator CaptureGraph(int ctx, int key) {
    // Exclusive: no cache or vision thread may issue a device call while the capture is open.
    const std::unique_lock<std::shared_mutex> gate(CaptureGate());
    if (hipStreamBeginCapture(ds, hipStreamCaptureModeThreadLocal) != hipSuccess) {
      (void)hipGetLastError();
      if (failed_graphs.insert(key).second)
        std::fprintf(stderr, "inkling2: decode graph capture could not start for context bucket %d, width %d; those steps run without a graph\n",
                     ctx, key % 32);
      return graphs.end();
    }
    bool ok = true;
    try {
      BuildDecode(ctx);
    } catch (const std::exception&) {
      ok = false;
    }
    hipGraph_t g = nullptr;
    if (hipStreamEndCapture(ds, &g) != hipSuccess || g == nullptr) ok = false;
    hipGraphExec_t ex = nullptr;
    if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess) ok = false;
    if (g) (void)hipGraphDestroy(g);
    (void)hipGetLastError();
    if (!ok) {
      if (failed_graphs.insert(key).second)
        std::fprintf(stderr, "inkling2: decode graph capture failed for context bucket %d, width %d; those steps run without a graph\n",
                     ctx, key % 32);
      return graphs.end();
    }
    return graphs.emplace(key, ex).first;
  }

  /// All 48 visits can run through the batched fast kernels (needed for nb > 1).
  [[nodiscard]] bool BatchCapable() const {
    if (!head_fast) return false;
    for (const auto& f : lf)
      if (!f.proj || !f.oproj || !f.tiny || f.moe < 0) return false;
    return true;
  }

  void Decode(Session& ss, std::int32_t token, std::vector<float>* out) {
    Session* sp = &ss;
    std::vector<float>* op = out;
    DecodeN(&sp, &token, &op, 1);
  }

  /// One decode step of `n` (<= kMaxB) distinct sessions, one token each, as one graph launch: the
  /// weights are read once for all tokens.
  std::map<int, hipGraphExec_t>::iterator CaptureVerifyGraph(int ctx, int key) {
    const std::unique_lock<std::shared_mutex> gate(CaptureGate());
    if (hipStreamBeginCapture(ds, hipStreamCaptureModeThreadLocal) != hipSuccess) {
      (void)hipGetLastError();
      failed_verify_graphs.insert(key);
      return verify_graphs.end();
    }
    bool ok = true;
    try {
      BuildDecode(ctx);
    } catch (const std::exception&) {
      ok = false;
    }
    hipGraph_t g = nullptr;
    if (hipStreamEndCapture(ds, &g) != hipSuccess || g == nullptr) ok = false;
    hipGraphExec_t ex = nullptr;
    if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess) ok = false;
    if (g) (void)hipGraphDestroy(g);
    (void)hipGetLastError();
    if (!ok) {
      failed_verify_graphs.insert(key);
      return verify_graphs.end();
    }
    return verify_graphs.emplace(key, ex).first;
  }

  void DecodeN(Session* const* sess, const std::int32_t* tokens, std::vector<float>* const* outs, int n) {
    seq_verify = false;
    if (eng->dflash2_ != nullptr) {
      for (int b = 0; b < n; ++b) {
        if (sess[b]->dflash2 != nullptr && !sess[b]->dflash2_ready()) {
          sess[b]->ReanchorDflash2(sess[b]->pos_);
        }
      }
    }
    bool any_tap = false;
    for (int b = 0; b < n; ++b) {
      if ((eng->dspark_ != nullptr && sess[b]->dspark_ready()) ||
          (eng->dflash2_ != nullptr && sess[b]->dflash2_ready())) {
        any_tap = true;
        break;
      }
    }
    capture_taps = any_tap;
    nb = n;
    int maxpos = 0;
    std::int32_t step[2 * kMaxB] = {};
    for (int b = 0; b < n; ++b) {
      const int pos = static_cast<int>(sess[b]->pos_);
      maxpos = std::max(maxpos, pos);
      step[b] = tokens[b];
      step[kMaxB + b] = pos;
    }
    const int ctx = BucketCtx(maxpos);
    Check(hipStreamSynchronize(s), "pre-decode sync");
    Check(hipMemcpyAsync(d_step, step, sizeof step, hipMemcpyHostToDevice, ds), "step");
    for (int b = 0; b < n; ++b)
      SyncSlotTbl(b, sess[b]->tbl_, ds, "slot table");
    if (use_graph) {
      const int key = ctx * 64 + (capture_taps ? 32 : 0) + n;
      auto it = graphs.find(key);
      if (it == graphs.end() && failed_graphs.count(key) == 0) it = CaptureGraph(ctx, key);
      if (it != graphs.end()) {
        Check(hipGraphLaunch(it->second, ds), "graph launch");
      } else {
        BuildDecode(ctx);
      }
    } else {
      BuildDecode(ctx);
    }
    if (any_tap) {
      for (int b = 0; b < n; ++b) {
        const std::size_t off = static_cast<std::size_t>(b) * kEmbd;
        const float* taps[4] = {d_taps[0] + off, d_taps[1] + off, d_taps[2] + off, d_taps[3] + off};
        if (eng->dflash2_ != nullptr && sess[b]->dflash2_ready()) {
          eng->dflash2_->UpdateContext(ds, *sess[b]->dflash2, static_cast<int>(sess[b]->pos_), 1, taps);
          sess[b]->dspark_synced_pos_ = sess[b]->pos_ + 1;
        } else if (eng->dspark_ != nullptr && sess[b]->dspark_ready()) {
          eng->dspark_->UpdateContext(ds, *sess[b]->dspark, static_cast<int>(sess[b]->pos_), 1, taps, 1);
          sess[b]->dspark_synced_pos_ = sess[b]->pos_ + 1;
        }
      }
    }
    const std::size_t V = cfg->n_vocab_text;
    for (int b = 0; b < n; ++b) {
      outs[b]->resize(V);
      Check(hipMemcpyAsync(outs[b]->data(), logits_d + b * V, V * 4, hipMemcpyDeviceToHost, ds), "logits copy");
    }
    Check(hipStreamSynchronize(ds), "decode sync");
    ProfFlush();
    for (int b = 0; b < n; ++b) {
      sess[b]->pos_ += 1;
    }
    capture_taps = false;
    nb = 1;
  }

  void VerifySeqRun(Session& ss, std::span<const std::int32_t> tokens) {
    const int k = static_cast<int>(tokens.size());
    seq_verify = true;
    capture_taps = (eng->dspark_ != nullptr && ss.dspark_ready()) ||
                   (eng->dflash2_ != nullptr && ss.dflash2_ready());
    nb = k;
    const int pos0 = static_cast<int>(ss.pos_);
    const int maxpos = pos0 + k - 1;
    std::int32_t step[2 * kMaxB] = {};
    for (int b = 0; b < k; ++b) {
      step[b] = tokens[b];
      step[kMaxB + b] = pos0 + b;
    }
    const int ctx = BucketCtx(maxpos);
    Check(hipStreamSynchronize(s), "pre-verify sync");
    Check(hipMemcpyAsync(d_step, step, sizeof step, hipMemcpyHostToDevice, ds), "verify step");
    for (int b = 0; b < k; ++b)
      SyncSlotTbl(b, ss.tbl_, ds, "verify slot table");
    const bool use_vgraph = use_graph && (std::getenv("INKLING2_DSPARK_NOGRAPH") == nullptr);
    if (use_vgraph) {
      const int key = ctx * 64 + (capture_taps ? 32 : 0) + k;
      auto it = verify_graphs.find(key);
      if (it == verify_graphs.end() && failed_verify_graphs.count(key) == 0) it = CaptureVerifyGraph(ctx, key);
      if (it != verify_graphs.end()) {
        Check(hipGraphLaunch(it->second, ds), "verify graph launch");
      } else {
        BuildDecode(ctx);
      }
    } else {
      BuildDecode(ctx);
    }
    if (capture_taps) {
      const float* taps[4] = {d_taps[0], d_taps[1], d_taps[2], d_taps[3]};
      if (eng->dflash2_ != nullptr) {
        eng->dflash2_->UpdateContext(ds, *ss.dflash2, pos0, k, taps);
      } else {
        eng->dspark_->UpdateContext(ds, *ss.dspark, pos0, k, taps, k);
      }
    }
  }

  void VerifySeq(Session& ss, std::span<const std::int32_t> tokens, std::vector<float>& all_logits) {
    VerifySeqRun(ss, tokens);
    const int k = static_cast<int>(tokens.size());
    const std::size_t V = cfg->n_vocab_text;
    const std::size_t total_f = static_cast<std::size_t>(k) * V;
    all_logits.resize(total_f);
    if (h_logits_pinned && static_cast<std::size_t>(h_logits_cap) >= total_f) {
      Check(hipMemcpyAsync(h_logits_pinned, logits_d, total_f * sizeof(float), hipMemcpyDeviceToHost, ds),
            "verify logits copy pinned");
      Check(hipStreamSynchronize(ds), "verify sync");
      std::memcpy(all_logits.data(), h_logits_pinned, total_f * sizeof(float));
    } else {
      Check(hipMemcpyAsync(all_logits.data(), logits_d, total_f * sizeof(float), hipMemcpyDeviceToHost, ds),
            "verify logits copy");
      Check(hipStreamSynchronize(ds), "verify sync");
    }
    ProfFlush();
    capture_taps = false;
    seq_verify = false;
    nb = 1;
  }

  void VerifyTreeRun(Session& ss, std::span<const std::int32_t> tokens, std::span<const int> parents) {
    const int k = static_cast<int>(tokens.size());
    tree_verify = true;
    seq_verify = false;
    capture_taps = (eng->dspark_ != nullptr && ss.dspark_ready()) ||
                   (eng->dflash2_ != nullptr && ss.dflash2_ready());
    nb = k;
    const int pos0 = static_cast<int>(ss.pos_);
    fs::TreeVerifyMeta meta{};
    meta.pos0 = pos0;
    int maxpos = pos0;
    std::int32_t step[2 * kMaxB] = {};
    for (int m = 0; m < k; ++m) {
      const int par = parents[m];
      meta.depth[m] = (m == 0) ? 0 : (meta.depth[par] + 1);
      meta.root_pos[m] = pos0;
      meta.local_slot[m] = m;
      meta.pos[m] = pos0 + meta.depth[m];
      maxpos = std::max(maxpos, meta.pos[m]);
      step[m] = tokens[m];
      step[kMaxB + m] = meta.pos[m];
      int p1 = (m == 0) ? -1 : par;
      int p2 = (p1 >= 0) ? ((p1 == 0) ? -1 : parents[p1]) : (p1 - 1);
      int p3 = (p2 >= 0) ? ((p2 == 0) ? -1 : parents[p2]) : (p2 - 1);
      meta.anc3[m][0] = p1;
      meta.anc3[m][1] = p2;
      meta.anc3[m][2] = p3;
      int cur = m;
      for (int dep = meta.depth[m]; dep >= 0; --dep) {
        meta.anc_by_dep[m][dep] = cur;
        if (dep > 0) cur = parents[cur];
      }
    }
    const int ctx = BucketCtx(maxpos);
    Check(hipStreamSynchronize(s), "pre-tree-verify sync");
    Check(hipMemcpyAsync(d_step, step, sizeof step, hipMemcpyHostToDevice, ds), "tree step");
    Check(hipMemcpyAsync(d_tree_meta, &meta, sizeof meta, hipMemcpyHostToDevice, ds), "tree meta");
    for (int b = 0; b < k; ++b)
      SyncSlotTbl(b, ss.tbl_, ds, "tree slot table");
    const bool use_vgraph = use_graph && (std::getenv("INKLING2_DSPARK_NOGRAPH") == nullptr);
    if (use_vgraph) {
      const int key = -(ctx * 64 + (capture_taps ? 32 : 0) + k + 1);
      auto it = verify_graphs.find(key);
      if (it == verify_graphs.end() && failed_verify_graphs.count(key) == 0) it = CaptureVerifyGraph(ctx, key);
      if (it != verify_graphs.end()) {
        Check(hipGraphLaunch(it->second, ds), "tree verify graph launch");
      } else {
        BuildDecode(ctx);
      }
    } else {
      BuildDecode(ctx);
    }
  }

  void VerifyTreeGreedy(Session& ss, std::span<const std::int32_t> tokens, std::span<const int> parents,
                        std::vector<std::int32_t>& out_argmax_ids) {
    VerifyTreeRun(ss, tokens, parents);
    const int k = static_cast<int>(tokens.size());
    const int V = static_cast<int>(cfg->n_vocab_text);
    fs::ArgmaxRows(ds, logits_d, k, V, d_argmax_v, d_argmax_i, d_argmax_out);
    out_argmax_ids.resize(static_cast<std::size_t>(k));
    Check(hipMemcpyAsync(out_argmax_ids.data(), d_argmax_out, static_cast<std::size_t>(k) * sizeof(int),
                         hipMemcpyDeviceToHost, ds),
          "tree verify argmax copy");
    Check(hipStreamSynchronize(ds), "tree verify greedy sync");
    ProfFlush();
    capture_taps = false;
    tree_verify = false;
    nb = 1;
  }

  void ExtractCompactSummaries(int n_rows, std::span<const double> temps,
                               std::vector<fs::CompactSampleSummary>& out_rows) {
    const int V = static_cast<int>(cfg->n_vocab_text);
    double h_t[kMaxB] = {};
    for (int i = 0; i < n_rows; ++i) {
      h_t[i] = (static_cast<std::size_t>(i) < temps.size()) ? temps[static_cast<std::size_t>(i)] : 0.0;
    }
    Check(hipMemcpyAsync(d_sample_temps, h_t, static_cast<std::size_t>(n_rows) * sizeof(double),
                         hipMemcpyHostToDevice, ds),
          "upload sample temps");
    fs::CompactSampleRows(ds, logits_d, n_rows, V, d_sample_temps, sample_ws);
    out_rows.resize(static_cast<std::size_t>(n_rows));
    fs::CompactSampleSummary* dst = h_compact_pinned ? h_compact_pinned : out_rows.data();
    Check(hipMemcpyAsync(dst, sample_ws.d_out,
                         static_cast<std::size_t>(n_rows) * sizeof(fs::CompactSampleSummary),
                         hipMemcpyDeviceToHost, ds),
          "copy compact sample summaries");
    Check(hipStreamSynchronize(ds), "compact sample sync");
    if (h_compact_pinned) {
      std::memcpy(out_rows.data(), h_compact_pinned,
                  static_cast<std::size_t>(n_rows) * sizeof(fs::CompactSampleSummary));
    }
  }

  void VerifySeqSampled(Session& ss, std::span<const std::int32_t> tokens, double temperature,
                        std::vector<fs::CompactSampleSummary>& out_rows) {
    VerifySeqRun(ss, tokens);
    const int k = static_cast<int>(tokens.size());
    double temps[kMaxB];
    for (int i = 0; i < k; ++i) temps[i] = temperature;
    ExtractCompactSummaries(k, std::span<const double>(temps, static_cast<std::size_t>(k)), out_rows);
    ProfFlush();
    capture_taps = false;
    seq_verify = false;
    nb = 1;
  }

  void VerifyTreeSampled(Session& ss, std::span<const std::int32_t> tokens, std::span<const int> parents,
                         double temperature, std::vector<fs::CompactSampleSummary>& out_rows) {
    VerifyTreeRun(ss, tokens, parents);
    const int k = static_cast<int>(tokens.size());
    double temps[kMaxB];
    for (int i = 0; i < k; ++i) temps[i] = temperature;
    ExtractCompactSummaries(k, std::span<const double>(temps, static_cast<std::size_t>(k)), out_rows);
    ProfFlush();
    capture_taps = false;
    tree_verify = false;
    nb = 1;
  }

  void VerifyForestRun(std::span<const Engine::ForestSlice> slices, bool want_logits,
                       std::vector<std::int32_t>& out_argmax_ids, std::vector<float>* out_logits,
                       std::span<const double> row_temperatures = {},
                       std::vector<fs::CompactSampleSummary>* out_compact_rows = nullptr) {
    int total_m = 0;
    bool any_tap = false;
    for (const auto& sl : slices) {
      total_m += static_cast<int>(sl.tokens.size());
      Session& ss = *sl.session;
      if (eng->dflash2_ != nullptr && ss.dflash2 != nullptr && !ss.dflash2_ready()) {
        ss.ReanchorDflash2(ss.pos_);
      }
      if ((eng->dspark_ != nullptr && ss.dspark_ready()) ||
          (eng->dflash2_ != nullptr && ss.dflash2_ready())) {
        any_tap = true;
      }
    }
    tree_verify = true;
    seq_verify = false;
    capture_taps = any_tap;
    nb = total_m;

    fs::TreeVerifyMeta meta{};
    meta.pos0 = slices.empty() ? 0 : static_cast<int>(slices[0].session->pos_);
    int maxpos = 0;
    std::int32_t step[2 * kMaxB] = {};
    int off_b = 0;
    for (const auto& sl : slices) {
      const int k_b = static_cast<int>(sl.tokens.size());
      const int pos0_b = static_cast<int>(sl.session->pos_);
      for (int l = 0; l < k_b; ++l) {
        const int m = off_b + l;
        const int par_l = sl.parents[l];
        meta.root_pos[m] = pos0_b;
        meta.local_slot[m] = l;
        meta.depth[m] = (l == 0) ? 0 : (meta.depth[off_b + par_l] + 1);
        meta.pos[m] = pos0_b + meta.depth[m];
        maxpos = std::max(maxpos, meta.pos[m]);
        step[m] = sl.tokens[l];
        step[kMaxB + m] = meta.pos[m];
        const int p1_l = (l == 0) ? -1 : par_l;
        const int p2_l = (p1_l >= 0) ? ((p1_l == 0) ? -1 : sl.parents[p1_l]) : (p1_l - 1);
        const int p3_l = (p2_l >= 0) ? ((p2_l == 0) ? -1 : sl.parents[p2_l]) : (p2_l - 1);
        meta.anc3[m][0] = (p1_l >= 0) ? (off_b + p1_l) : p1_l;
        meta.anc3[m][1] = (p2_l >= 0) ? (off_b + p2_l) : p2_l;
        meta.anc3[m][2] = (p3_l >= 0) ? (off_b + p3_l) : p3_l;
        int cur_l = l;
        for (int dep = meta.depth[m]; dep >= 0; --dep) {
          meta.anc_by_dep[m][dep] = cur_l;
          if (dep > 0) cur_l = sl.parents[cur_l];
        }
      }
      off_b += k_b;
    }

    const int ctx = BucketCtx(maxpos);
    Check(hipStreamSynchronize(s), "pre-forest-verify sync");
    Check(hipMemcpyAsync(d_step, step, sizeof step, hipMemcpyHostToDevice, ds), "forest step");
    Check(hipMemcpyAsync(d_tree_meta, &meta, sizeof meta, hipMemcpyHostToDevice, ds), "forest meta");
    off_b = 0;
    for (const auto& sl : slices) {
      const int k_b = static_cast<int>(sl.tokens.size());
      for (int l = 0; l < k_b; ++l) {
        SyncSlotTbl(off_b + l, sl.session->tbl_, ds, "forest slot table");
      }
      off_b += k_b;
    }

    const bool use_vgraph = use_graph && (std::getenv("INKLING2_DSPARK_NOGRAPH") == nullptr);
    if (use_vgraph) {
      const int key = -(ctx * 64 + (capture_taps ? 32 : 0) + total_m + 1);
      auto it = verify_graphs.find(key);
      if (it == verify_graphs.end() && failed_verify_graphs.count(key) == 0) it = CaptureVerifyGraph(ctx, key);
      if (it != verify_graphs.end()) {
        Check(hipGraphLaunch(it->second, ds), "forest verify graph launch");
      } else {
        BuildDecode(ctx);
      }
    } else {
      BuildDecode(ctx);
    }

    const int V = static_cast<int>(cfg->n_vocab_text);
    fs::ArgmaxRows(ds, logits_d, total_m, V, d_argmax_v, d_argmax_i, d_argmax_out);
    out_argmax_ids.resize(static_cast<std::size_t>(total_m));
    Check(hipMemcpyAsync(out_argmax_ids.data(), d_argmax_out, static_cast<std::size_t>(total_m) * sizeof(int),
                         hipMemcpyDeviceToHost, ds),
          "forest argmax copy");

    const std::size_t total_f = static_cast<std::size_t>(total_m) * static_cast<std::size_t>(V);
    const bool use_pinned_logits =
        want_logits && out_logits != nullptr && h_logits_pinned != nullptr &&
        static_cast<std::size_t>(h_logits_cap) >= total_f;
    const bool want_compact = (out_compact_rows != nullptr && !row_temperatures.empty());
    if (want_compact) {
      double h_t[kMaxB] = {};
      for (int i = 0; i < total_m; ++i) {
        h_t[i] = (static_cast<std::size_t>(i) < row_temperatures.size())
                     ? row_temperatures[static_cast<std::size_t>(i)]
                     : 0.0;
      }
      Check(hipMemcpyAsync(d_sample_temps, h_t, static_cast<std::size_t>(total_m) * sizeof(double),
                           hipMemcpyHostToDevice, ds),
            "forest sample temps");
      fs::CompactSampleRows(ds, logits_d, total_m, V, d_sample_temps, sample_ws);
      out_compact_rows->resize(static_cast<std::size_t>(total_m));
      fs::CompactSampleSummary* cdst = h_compact_pinned ? h_compact_pinned : out_compact_rows->data();
      Check(hipMemcpyAsync(cdst, sample_ws.d_out,
                           static_cast<std::size_t>(total_m) * sizeof(fs::CompactSampleSummary),
                           hipMemcpyDeviceToHost, ds),
            "forest compact copy");
    }
    if (want_logits && out_logits != nullptr) {
      out_logits->resize(total_f);
      float* dst = use_pinned_logits ? h_logits_pinned : out_logits->data();
      Check(hipMemcpyAsync(dst, logits_d, total_f * sizeof(float), hipMemcpyDeviceToHost, ds),
            "forest logits copy");
    }
    Check(hipStreamSynchronize(ds), "forest verify sync");
    if (want_compact && h_compact_pinned) {
      std::memcpy(out_compact_rows->data(), h_compact_pinned,
                  static_cast<std::size_t>(total_m) * sizeof(fs::CompactSampleSummary));
    }
    if (use_pinned_logits) {
      std::memcpy(out_logits->data(), h_logits_pinned, total_f * sizeof(float));
    }
    ProfFlush();
    capture_taps = false;
    tree_verify = false;
    nb = 1;
  }

  void VerifySeqGreedy(Session& ss, std::span<const std::int32_t> tokens,
                       std::vector<std::int32_t>& out_argmax_ids) {
    VerifySeqRun(ss, tokens);
    const int k = static_cast<int>(tokens.size());
    const int V = static_cast<int>(cfg->n_vocab_text);
    fs::ArgmaxRows(ds, logits_d, k, V, d_argmax_v, d_argmax_i, d_argmax_out);
    out_argmax_ids.resize(static_cast<std::size_t>(k));
    Check(hipMemcpyAsync(out_argmax_ids.data(), d_argmax_out, static_cast<std::size_t>(k) * sizeof(int),
                         hipMemcpyDeviceToHost, ds),
          "verify argmax copy");
    Check(hipStreamSynchronize(ds), "verify greedy sync");
    ProfFlush();
    capture_taps = false;
    seq_verify = false;
    nb = 1;
  }

  void Tap(int visit, const char* what) {
    if (!eng->tap_) return;
    std::vector<float> row(kEmbd);
    Check(hipStreamSynchronize(s), "tap sync");
    Check(hipMemcpy(row.data(), cur, kEmbd * 4, hipMemcpyDeviceToHost), "tap copy");
    eng->tap_(visit, what, row);
  }

  // ---- one ubatch ----
  void Ubatch(Session& ss, std::span<const std::int32_t> tok, int first_idx, bool last_ubatch,
              int prompt_end_pos, const LogitsSink& sink, YieldRun* yr = nullptr) {
    const bool is_final_prompt_ubatch = last_ubatch && (static_cast<int>(ss.pos_) + static_cast<int>(tok.size()) >= prompt_end_pos);
    T = static_cast<int>(tok.size());
    pos0 = static_cast<int>(ss.pos_);
    PMark("p_ub_init");
    Check(hipMemcpyAsync(tok_d, tok.data(), tok.size() * 4, hipMemcpyHostToDevice, s),
          "token copy");
    kk::EmbedRows(s, static_cast<int>(w->token_embd.type), D(w->token_embd), kEmbd, tok_d, T, cur,
                  kEmbd);
    kk::RmsNorm(s, cur, kEmbd, DF(w->token_embd_norm), cur, kEmbd, kEmbd, T, cfg->rms_eps);
    for (const InputRows& r : input_rows) {  // M5 hook: image rows replace the (normed) embeddings
      const std::size_t lo = std::max<std::size_t>(r.first, first_idx);
      const std::size_t hi = std::min<std::size_t>(r.first + r.count, first_idx + static_cast<std::size_t>(T));
      if (lo >= hi) continue;
      Check(hipMemcpyAsync(cur + (lo - first_idx) * kEmbd, r.device + (lo - r.first) * kEmbd,
                           (hi - lo) * kEmbd * sizeof(float), hipMemcpyDeviceToDevice, s),
            "input rows copy");
    }
    kk::LogScale(s, tau, pos0, T, static_cast<float>(cfg->log_scale_floor), cfg->log_scale_alpha);
    nblocks = 0;
    if (fast_prefill && !fast_wmma_p) UploadDenseItems();
    if (eng->dflash2_ != nullptr && ss.dflash2 != nullptr &&
        ss.dspark_synced_pos_ != static_cast<std::size_t>(pos0)) {
      ss.ReanchorDflash2(static_cast<std::size_t>(pos0));
    }
    const bool ds_sync = (((eng->dspark_ != nullptr && ss.dspark != nullptr) ||
                           (eng->dflash2_ != nullptr && ss.dflash2 != nullptr)) &&
                          ss.dspark_synced_pos_ == static_cast<std::size_t>(pos0));
    if (ds_sync && p_taps_cap < T) {
      for (int i = 0; i < 4; ++i) {
        if (p_taps[i]) (void)hipFree(p_taps[i]);
        p_taps[i] = static_cast<float*>(AllocDevice(static_cast<std::size_t>(U) * kEmbd * 4, "prefill taps"));
        scratch_allocs.push_back(p_taps[i]);
      }
      p_taps_cap = U;
    }
    auto maybe_ptap = [&](int v_idx) {
      if (!ds_sync) return;
      const auto& tv = eng->dflash2_ ? eng->dflash2_->target_visits() : eng->dspark_->target_visits();
      for (int k = 0; k < 3; ++k) {
        if (tv[k] == v_idx) {
          Check(hipMemcpyAsync(p_taps[k], cur, static_cast<std::size_t>(T) * kEmbd * 4,
                               hipMemcpyDeviceToDevice, s),
                "prefill tap");
        }
      }
    };

    int visit = 0;
    for (int ip = 0; ip < static_cast<int>(cfg->core_start); ++ip) {
      maybe_ptap(visit);
      Layer(ss, ip, ip, nullptr, is_final_prompt_ubatch, prompt_end_pos);
      Tap(visit++, "l_out");
      MaybeYield(yr, true);  // M2 hook
    }
    kk::Copy(s, cur, prelude, T * kEmbd);
    const int prelude_n = nblocks;
    const int core_len = static_cast<int>(cfg->CoreLen());
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass) {
      int bank_n = 0;
      if (pass > 0) {
        for (int i = prelude_n + 1; i < nblocks; ++i)
          kk::Copy(s, blocks[i], bank[bank_n++], T * kEmbd);
        kk::Copy(s, cur, bankout, T * kEmbd);
        kk::Copy(s, prelude, cur, T * kEmbd);
        nblocks = prelude_n;
      }
      for (int ip = static_cast<int>(cfg->core_start); ip < static_cast<int>(cfg->core_end);
           ++ip) {
        maybe_ptap(visit);
        if (pass == 0) {
          Layer(ss, ip, ip, nullptr, is_final_prompt_ubatch, prompt_end_pos);
        } else {
          if (fast_prefill && fast_msg_mix) {
            fs::MixJob mj{};
            for (int i = 0; i < bank_n; ++i) mj.st[mj.n++] = bank[i];
            mj.st[mj.n++] = bankout;
            mj.query = msgq[ip];
            mj.out = msgs;
            mj.nq = 4;
            mj.ntok = T;
            fs::Mix(s, mj, cfg->rms_eps);
          } else {
            kk::MixStates st{};
            for (int i = 0; i < bank_n; ++i) st.ptr[st.n++] = bank[i];
            st.ptr[st.n++] = bankout;
            kk::Mix(s, st, msgq[ip], 4, kEmbd, T, msgs, cfg->rms_eps);
          }
          const int slot = static_cast<int>(cfg->n_phys) + (pass - 1) * core_len +
                           (ip - static_cast<int>(cfg->core_start));
          Layer(ss, ip, slot, msgs, is_final_prompt_ubatch, prompt_end_pos);
        }
        Tap(visit++, "l_out");
        MaybeYield(yr, true);  // M2 hook
      }
    }
    for (int ip = static_cast<int>(cfg->core_end); ip < static_cast<int>(cfg->n_phys); ++ip) {
      maybe_ptap(visit);
      Layer(ss, ip, ip, nullptr, is_final_prompt_ubatch, prompt_end_pos);
      Tap(visit++, "l_out");
      if (visit < 48) MaybeYield(yr, true);  // M2 hook (the last visit is followed by the head)
    }
    ss.pos_ += T;
    if (!last_ubatch && !sink && !ds_sync) {
      PFlush();
      return;
    }

    // output: attention-residual mix, norm, (DSpark ctx capture), lm head, soft cap, crop
    if (fast_prefill) {
      fs::MixJob mj{};
      kk::MixStates st = States(cur);
      for (int i = 0; i < st.n; ++i) mj.st[mj.n++] = st.ptr[i];
      mj.query = DF(w->output_res_query);
      mj.nq = 1;
      mj.ntok = T;
      mj.outq[0] = hn;
      mj.nw[0] = DF(w->output_norm);
      fs::Mix(s, mj, cfg->rms_eps);
    } else {
      kk::Mix(s, States(cur), DF(w->output_res_query), 1, kEmbd, T, mixf, cfg->rms_eps);
      kk::RmsNorm(s, mixf, kEmbd, DF(w->output_norm), hn, kEmbd, kEmbd, T, cfg->rms_eps);
    }
    PMark("p_out_norm");
    if (ds_sync) {
      const float* ptaps[4] = {p_taps[0], p_taps[1], p_taps[2], hn};
      if (eng->dflash2_ != nullptr) {
        eng->dflash2_->UpdateContext(s, *ss.dflash2, pos0, T, ptaps, prompt_end_pos, !sink);
      } else {
        eng->dspark_->UpdateContext(s, *ss.dspark, pos0, T, ptaps, U, prompt_end_pos, !sink);
      }
      ss.dspark_synced_pos_ = static_cast<std::size_t>(pos0 + T);
      PMark("p_dspark");
    }
    if (!last_ubatch && !sink) {
      PFlush();
      return;
    }
    const int V = static_cast<int>(cfg->n_vocab_text);
    auto chunk = [&](int a, int n, std::vector<float>* host) {
      const float* xp = hn + static_cast<std::size_t>(a) * kEmbd;
      if (n == 1 && fast_prefill && fast_head_p && head_fast) {
        fs::GemvQ8ExactSoftcap(s, D(w->output), V, kEmbd, xp, logits_d, cfg->logit_softcap);
        host->resize(V);
        if (h_logits_pinned && h_logits_cap >= V) {
          Check(hipMemcpyAsync(h_logits_pinned, logits_d, static_cast<std::size_t>(V) * 4,
                               hipMemcpyDeviceToHost, s),
                "logits copy pinned");
          Check(hipStreamSynchronize(s), "logits sync");
          std::memcpy(host->data(), h_logits_pinned, static_cast<std::size_t>(V) * 4);
        } else {
          Check(hipMemcpyAsync(host->data(), logits_d, host->size() * 4, hipMemcpyDeviceToHost, s),
                "logits copy");
          Check(hipStreamSynchronize(s), "logits sync");
        }
        return;
      }
      G(w->output, xp, kEmbd, logits_d, V, n, V);
      kk::Softcap(s, logits_d, static_cast<long>(n) * V, cfg->logit_softcap);
      host->resize(static_cast<std::size_t>(n) * V);
      Check(hipMemcpyAsync(host->data(), logits_d, host->size() * 4, hipMemcpyDeviceToHost, s),
            "logits copy");
      Check(hipStreamSynchronize(s), "logits sync");
    };
    std::vector<float> host;
    if (sink) {
      for (int a = 0; a < T; a += kLogitChunk) {
        const int n = std::min(kLogitChunk, T - a);
        chunk(a, n, &host);
        sink(static_cast<std::size_t>(first_idx + a), n, host.data());
        if (last_ubatch && a + n == T) ss.logits_.assign(host.end() - V, host.end());
      }
    } else {
      chunk(T - 1, 1, &host);
      ss.logits_ = std::move(host);
    }
    PMark("p_head");
    PFlush();
  }
};

// ---------------------------------------------------------------------------------------------
Session::~Session() {
  for (auto& sl : slots_) {
    if (sl.k) (void)hipFree(sl.k);
    if (sl.v) (void)hipFree(sl.v);
    if (sl.conv) (void)hipFree(sl.conv);
  }
  if (tbl_) (void)hipFree(tbl_);
}

Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(std::shared_ptr<const core::GgufReader> reader,
                                       std::uint32_t max_context, std::string* error) {
  try {
    auto e = std::unique_ptr<Engine>(new Engine());
    std::string why;
    auto bound = Inkling2Weights::Bind(*reader, &why);
    if (!bound) {
      if (error) *error = "inkling2: " + why;
      return nullptr;
    }
    e->weights_ = std::move(*bound);
    e->reader_ = std::move(reader);
    e->max_context_ = max_context;
    if (const char* ub = std::getenv("INKLING2_UBATCH")) {
      char* end = nullptr;
      const unsigned long v = std::strtoul(ub, &end, 10);
      if (end == ub || *end != '\0' || v < 256 || v > 4096 || v % 16 != 0)
        throw std::runtime_error(std::string("inkling2: INKLING2_UBATCH=") + ub +
                                 " is not valid: it must be a multiple of 16 from 256 to 4096");
      e->ubatch_ = static_cast<std::uint32_t>(v);
    }
    int dev = 0;
    Check(hipGetDevice(&dev), "device");
    hipDeviceProp_t prop{};
    Check(hipGetDeviceProperties(&prop, dev), "device properties");
    if (prop.warpSize != 32) throw std::runtime_error("inkling2: wave32 device required");
    e->impl_ = std::make_unique<Impl>();
    e->impl_->s = nullptr;
    e->impl_->dw.Upload(*e->reader_, e->weights_, &e->weight_bytes_);
    e->impl_->Init(e.get());
    HardenProcessSvmMappings();
    return e;
  } catch (const std::exception& ex) {
    if (error) *error = ex.what();
    return nullptr;
  }
}

std::size_t Engine::session_bytes() const {
  const std::size_t kv_row = 2 * kKV * 2;  // K and V, f16
  const std::size_t ring = 1024 + ubatch_;
  std::size_t b = 8 * kv_row * max_context_ + 40 * kv_row * ring +
                  48 * static_cast<std::size_t>(kConvChannels) * 3 * 4;
  if (dspark_) b += dspark_->session_bytes();
  if (dflash2_) b += dflash2_->session_bytes();
  return b;
}

bool Engine::AttachDspark(const std::string& gguf_path, std::string* error) {
  if (!impl_->head_fast) {
    if (error) *error = "inkling2 dspark: target lm_head must be Q8_0";
    return false;
  }
  auto ds = DsparkEngine::Load(gguf_path, impl_->D(weights_.output),
                               static_cast<int>(weights_.config.n_vocab_text), max_context_, error);
  if (!ds) return false;
  dspark_ = std::move(ds);
  const std::size_t snap_floats =
      kMaxVerify * 48 * static_cast<std::size_t>(kConvChannels) * 3;
  impl_->d_conv_snap = static_cast<float*>(AllocDevice(snap_floats * 4, "conv snap"));
  impl_->scratch_allocs.push_back(impl_->d_conv_snap);
  impl_->d_tree_conv_rec = static_cast<float*>(AllocDevice(kMaxVerify * 48 * static_cast<std::size_t>(kConvChannels) * 4, "tree conv rec"));
  impl_->scratch_allocs.push_back(impl_->d_tree_conv_rec);
  impl_->d_dspark_emb_raw = impl_->NewBuf(kEmbd);
  return true;
}

bool Engine::AttachDflash2(const std::string& gguf_path, std::string* error) {
  if (!impl_->head_fast) {
    if (error) *error = "inkling2 dflash2: target lm_head must be Q8_0";
    return false;
  }
  auto df = Dflash2Engine::Load(
      gguf_path, impl_->D(weights_.token_embd), static_cast<int>(weights_.token_embd.type),
      impl_->DF(weights_.token_embd_norm), weights_.config.rms_eps, impl_->D(weights_.output),
      static_cast<int>(weights_.config.n_vocab_text), max_context_, ubatch_, error);
  if (!df) return false;
  dflash2_ = std::move(df);
  HardenProcessSvmMappings();
  if (!impl_->d_conv_snap) {
    const std::size_t snap_floats =
        kMaxVerify * 48 * static_cast<std::size_t>(kConvChannels) * 3;
    impl_->d_conv_snap = static_cast<float*>(AllocDevice(snap_floats * 4, "conv snap"));
    impl_->scratch_allocs.push_back(impl_->d_conv_snap);
  }
  if (!impl_->d_tree_conv_rec) {
    impl_->d_tree_conv_rec = static_cast<float*>(
        AllocDevice(kMaxVerify * 48 * static_cast<std::size_t>(kConvChannels) * 4, "tree conv rec"));
    impl_->scratch_allocs.push_back(impl_->d_tree_conv_rec);
  }
  if (!impl_->d_dspark_emb_raw) impl_->d_dspark_emb_raw = impl_->NewBuf(kEmbd);
  return true;
}

std::unique_ptr<Session> Engine::NewSession() {
  std::unique_ptr<Session> s(new Session());
  std::shared_lock<std::shared_mutex> gate(CaptureGate());
  const std::size_t ring = 1024 + ubatch_;
  for (int i = 0; i < 48; ++i) {
    const int phys = i < 24 ? i : 6 + (i - 24) % 12;
    auto& sl = s->slots_[i];
    sl.global = weights_.config.global_layer[phys];
    sl.rows = sl.global ? max_context_ : ring;
    const std::size_t bytes = sl.rows * kKV * 2;
    sl.k = AllocDevice(bytes, "kv cache");
    sl.v = AllocDevice(bytes, "kv cache");
    sl.conv = static_cast<float*>(AllocDevice(kConvChannels * 3 * 4, "conv state"));
    s->bytes_ += 2 * bytes + kConvChannels * 3 * 4;
  }
  {
    fs::SlotEntry host[48];
    for (int i = 0; i < 48; ++i)
      host[i] = {s->slots_[i].k, s->slots_[i].v, s->slots_[i].conv, static_cast<int>(s->slots_[i].rows), 0};
    s->tbl_ = AllocDevice(sizeof host, "slot table");
    Check(hipMemcpy(s->tbl_, host, sizeof host, hipMemcpyHostToDevice), "slot table");
    if (impl_) impl_->InvalidateSlotTblCache();
  }
  if (dspark_) {
    s->dspark = dspark_->NewSessionState();
    s->bytes_ += s->dspark->bytes;
  }
  if (dflash2_) {
    s->dflash2 = dflash2_->NewSessionState();
    s->bytes_ += s->dflash2->bytes;
  }
  gate.unlock();
  Reset(*s);
  return s;
}

void Engine::Reset(Session& s) {
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    for (auto& sl : s.slots_)
      Check(hipMemset(sl.conv, 0, kConvChannels * 3 * 4), "conv reset");
  }
  s.pos_ = 0;
  s.dspark_synced_pos_ = 0;
  if (s.dflash2 != nullptr) s.dflash2->valid_from_pos = 0;
  s.InvalidateArgmax();
  s.logits_.clear();
}

bool Engine::batch_capable() const {
  return impl_->fast_decode && impl_->BatchCapable() && !impl_->no_batch;
}

void Engine::DecodeBatch(std::span<Session* const> sessions, std::span<const std::int32_t> tokens) {
  if (sessions.size() != tokens.size() || sessions.size() > kMaxDecodeBatch)
    throw std::runtime_error("inkling2: bad decode batch");
  const std::lock_guard lock(mutex_);
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    for (std::size_t j = 0; j < i; ++j)
      if (sessions[j] == &s) throw std::runtime_error("inkling2: duplicate session in decode batch");
    if (s.pos_ + 1 > max_context_) throw std::runtime_error("inkling2: context exhausted");
    if (tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  }
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    s.InvalidateArgmax();
    if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);  // M2 hook
  }
  if (sessions.size() >= 2 && batch_capable()) {
    std::vector<float>* outs[Impl::kMaxB];
    for (std::size_t i = 0; i < sessions.size(); ++i) outs[i] = &sessions[i]->logits_;
    impl_->DecodeN(sessions.data(), tokens.data(), outs, static_cast<int>(sessions.size()));
    return;
  }
  for (std::size_t i = 0; i < sessions.size(); ++i) impl_->Decode(*sessions[i], tokens[i], &sessions[i]->logits_);
}

void Engine::Synchronize() {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Check(hipStreamSynchronize(impl_->s), "synchronize");
}

void Engine::Forward(Session& s, std::span<const std::int32_t> tokens, const LogitsSink& sink,
                     const PrefillYield* yield, std::span<const InputRows> rows) {
  std::unique_lock<std::mutex> lock(mutex_);
  s.InvalidateArgmax();
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  for (auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  Impl::YieldRun run;  // M2 hook: layered prefill
  Impl::YieldRun* yr = nullptr;
  if (yield != nullptr && yield->groups >= 2 && yield->yield) {
    const std::size_t ubatches = (tokens.size() + ubatch_ - 1) / ubatch_;
    run.spec = yield;
    run.lock = &lock;
    run.total = ubatches * 48;
    yr = &run;
  }
  for (const auto& r : rows)
    if (r.device == nullptr || r.first + r.count > tokens.size())
      throw std::runtime_error("inkling2: input rows outside the batch");
  struct RowsScope {  // the yield callback may run other sessions: rows belong to this call only
    Impl* i;
    std::span<const InputRows> saved;
    ~RowsScope() { i->input_rows = saved; }
  } rows_scope{impl_.get(), impl_->input_rows};
  impl_->input_rows = rows;
  if (tokens.size() == 1 && rows.empty() && impl_->fast_decode) {
    if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);  // M2 hook
    impl_->Decode(s, tokens[0], &s.logits_);
    if (sink) sink(0, 1, s.logits_.data());
    return;
  }
  const int prompt_end_pos = static_cast<int>(
      s.prefill_target_end() > s.pos_ + tokens.size() ? s.prefill_target_end()
                                                      : (s.pos_ + tokens.size()));
  std::size_t done = 0;
  while (done < tokens.size()) {
    const std::size_t n = std::min<std::size_t>(ubatch_, tokens.size() - done);
    if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + n);  // M2 hook
    impl_->Ubatch(s, tokens.subspan(done, n), static_cast<int>(done), done + n == tokens.size(),
                  prompt_end_pos, sink, yr);
    done += n;
    if (yr != nullptr && done < tokens.size()) impl_->MaybeYield(yr, false);  // between ubatches
  }
  if (static_cast<int>(s.pos_) >= prompt_end_pos) s.SetPrefillTargetEnd(0);
  Check(hipStreamSynchronize(impl_->s), "forward sync");
}

void Engine::DraftTokens(Session& s, std::int32_t anchor_tok, int n_draft,
                         std::vector<std::int32_t>& out_ids) {
  const std::lock_guard lock(mutex_);
  if (!dspark_ || !s.dspark_ready() || s.pos_ < 1)
    throw std::runtime_error("inkling2: DraftTokens called when DSpark state is not ready");
  if (n_draft <= 0 || n_draft > DsparkEngine::kMaxDraft)
    throw std::invalid_argument("dspark DraftTokens invalid n_draft");
  out_ids.resize(static_cast<std::size_t>(n_draft));

  auto run_body = [&]() {
    kk::EmbedRows(impl_->ds, static_cast<int>(weights_.token_embd.type),
                  impl_->D(weights_.token_embd), kEmbd, dspark_->tok_dev_ptr(), 1,
                  impl_->d_dspark_emb_raw, kEmbd);
    kk::RmsNorm(impl_->ds, impl_->d_dspark_emb_raw, kEmbd, impl_->DF(weights_.token_embd_norm),
                dspark_->cur_slot0_ptr(), kEmbd, kEmbd, 1, weights_.config.rms_eps);
    dspark_->DraftBody(impl_->ds, n_draft);
  };

  dspark_->PrepareDraftCall(impl_->ds, *s.dspark, anchor_tok, static_cast<int>(s.pos_));
  const bool use_dg = impl_->use_graph && impl_->dspark_graph &&
                        (std::getenv("INKLING2_DSPARK_NOGRAPH") == nullptr);
  if (use_dg) {
    auto it = impl_->draft_graphs.find(n_draft);
    if (it == impl_->draft_graphs.end() && impl_->failed_draft_graphs.count(n_draft) == 0) {
      const std::unique_lock<std::shared_mutex> gate(CaptureGate());
      if (hipStreamBeginCapture(impl_->ds, hipStreamCaptureModeThreadLocal) == hipSuccess) {
        bool ok = true;
        try {
          run_body();
        } catch (...) {
          ok = false;
        }
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(impl_->ds, &g) != hipSuccess || g == nullptr) ok = false;
        hipGraphExec_t ex = nullptr;
        if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess) ok = false;
        if (g) (void)hipGraphDestroy(g);
        (void)hipGetLastError();
        if (ok) {
          it = impl_->draft_graphs.emplace(n_draft, ex).first;
        } else {
          impl_->failed_draft_graphs.insert(n_draft);
          std::fprintf(stderr, "inkling2: dspark draft graph capture failed for n_draft=%d\n", n_draft);
        }
      } else {
        (void)hipGetLastError();
        impl_->failed_draft_graphs.insert(n_draft);
      }
    }
    if (it != impl_->draft_graphs.end()) {
      Check(hipGraphLaunch(it->second, impl_->ds), "draft graph launch");
    } else {
      run_body();
    }
  } else {
    run_body();
  }
  Check(hipMemcpyAsync(out_ids.data(), dspark_->tok_dev_ptr() + 1,
                       static_cast<std::size_t>(n_draft) * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost, impl_->ds),
        "draft out copy");
  Check(hipStreamSynchronize(impl_->ds), "draft sync");
}

void Engine::DraftTree(Session& s, std::int32_t anchor_tok, int beam_steps,
                       std::vector<dspark::BeamNode>& out_pool) {
  const std::lock_guard lock(mutex_);
  if (!dspark_ || !s.dspark_ready() || s.pos_ < 1)
    throw std::runtime_error("inkling2: DraftTree called when DSpark state is not ready");
  if (beam_steps <= 0 || beam_steps > DsparkEngine::kMaxDraft)
    throw std::invalid_argument("dspark DraftTree invalid beam_steps");
  const int n_nodes = 1 + beam_steps * DsparkEngine::kBeamW;
  out_pool.resize(static_cast<std::size_t>(n_nodes));

  auto run_body = [&]() {
    kk::EmbedRows(impl_->ds, static_cast<int>(weights_.token_embd.type),
                  impl_->D(weights_.token_embd), kEmbd, dspark_->tok_dev_ptr(), 1,
                  impl_->d_dspark_emb_raw, kEmbd);
    kk::RmsNorm(impl_->ds, impl_->d_dspark_emb_raw, kEmbd, impl_->DF(weights_.token_embd_norm),
                dspark_->cur_slot0_ptr(), kEmbd, kEmbd, 1, weights_.config.rms_eps);
    dspark_->DraftTreeBody(impl_->ds, beam_steps, weights_.config.logit_softcap);
  };

  dspark_->PrepareDraftCall(impl_->ds, *s.dspark, anchor_tok, static_cast<int>(s.pos_));
  const bool use_dg = impl_->use_graph && impl_->dspark_graph &&
                        (std::getenv("INKLING2_DSPARK_NOGRAPH") == nullptr);
  const int graph_key = 100 + beam_steps;
  if (use_dg) {
    auto it = impl_->draft_graphs.find(graph_key);
    if (it == impl_->draft_graphs.end() && impl_->failed_draft_graphs.count(graph_key) == 0) {
      const std::unique_lock<std::shared_mutex> gate(CaptureGate());
      if (hipStreamBeginCapture(impl_->ds, hipStreamCaptureModeThreadLocal) == hipSuccess) {
        bool ok = true;
        try {
          run_body();
        } catch (...) {
          ok = false;
        }
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(impl_->ds, &g) != hipSuccess || g == nullptr) ok = false;
        hipGraphExec_t ex = nullptr;
        if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess) ok = false;
        if (g) (void)hipGraphDestroy(g);
        (void)hipGetLastError();
        if (ok) {
          it = impl_->draft_graphs.emplace(graph_key, ex).first;
        } else {
          impl_->failed_draft_graphs.insert(graph_key);
          std::fprintf(stderr, "inkling2: dspark draft tree graph capture failed for beam_steps=%d\n",
                       beam_steps);
        }
      } else {
        (void)hipGetLastError();
        impl_->failed_draft_graphs.insert(graph_key);
      }
    }
    if (it != impl_->draft_graphs.end()) {
      Check(hipGraphLaunch(it->second, impl_->ds), "draft tree graph launch");
    } else {
      run_body();
    }
  } else {
    run_body();
  }
  Check(hipMemcpyAsync(out_pool.data(), dspark_->beam_pool_dev_ptr(),
                       static_cast<std::size_t>(n_nodes) * sizeof(dspark::BeamNode),
                       hipMemcpyDeviceToHost, impl_->ds),
        "draft tree out copy");
  Check(hipStreamSynchronize(impl_->ds), "draft tree sync");
}

void Engine::VerifyBlock(Session& s, std::span<const std::int32_t> tokens,
                         std::vector<float>& all_logits) {
  const std::lock_guard lock(mutex_);
  if (tokens.empty() || tokens.size() > kMaxVerify)
    throw std::runtime_error("inkling2: bad verify block width");
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  for (auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + tokens.size());
  s.InvalidateArgmax();
  impl_->VerifySeq(s, tokens, all_logits);
}

void Engine::VerifyBlockGreedy(Session& s, std::span<const std::int32_t> tokens,
                               std::vector<std::int32_t>& out_argmax_ids) {
  const std::lock_guard lock(mutex_);
  if (tokens.empty() || tokens.size() > kMaxVerify)
    throw std::runtime_error("inkling2: bad verify block width");
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  for (auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + tokens.size());
  s.InvalidateArgmax();
  impl_->VerifySeqGreedy(s, tokens, out_argmax_ids);
}

void Engine::CommitVerified(Session& s, std::size_t pos0, std::size_t accepted,
                            std::size_t total_verified, const float* accepted_logits) {
  const std::lock_guard lock(mutex_);
  if (accepted == 0 || accepted > total_verified || total_verified > kMaxVerify)
    throw std::runtime_error("inkling2: invalid CommitVerified count");
  if (accepted < total_verified) {
    const std::size_t snap_slot_floats = 48 * static_cast<std::size_t>(kConvChannels) * 3;
    fs::RestoreConvSnap(impl_->ds, static_cast<const fs::SlotEntry*>(s.tbl_),
                        impl_->d_conv_snap + (accepted - 1) * snap_slot_floats);
    Check(hipStreamSynchronize(impl_->ds), "restore conv snap");
  }
  s.pos_ = pos0 + accepted;
  s.InvalidateArgmax();
  if ((s.dspark != nullptr || s.dflash2 != nullptr) && s.dspark_synced_pos_ == pos0) {
    s.dspark_synced_pos_ = pos0 + accepted;
  }
  const std::size_t V = weights_.config.n_vocab_text;
  s.logits_.resize(V);
  std::memcpy(s.logits_.data(), accepted_logits, V * sizeof(float));
}

void Engine::CommitVerifiedFromDevice(Session& s, std::size_t pos0, std::size_t accepted,
                                      std::size_t total_verified, std::int32_t last_argmax_tok) {
  const std::lock_guard lock(mutex_);
  if (accepted == 0 || accepted > total_verified || total_verified > kMaxVerify)
    throw std::runtime_error("inkling2: invalid CommitVerifiedFromDevice count");
  if (accepted < total_verified) {
    const std::size_t snap_slot_floats = 48 * static_cast<std::size_t>(kConvChannels) * 3;
    fs::RestoreConvSnap(impl_->ds, static_cast<const fs::SlotEntry*>(s.tbl_),
                        impl_->d_conv_snap + (accepted - 1) * snap_slot_floats);
  }
  const std::size_t V = weights_.config.n_vocab_text;
  s.logits_.resize(V);
  if (impl_->h_logits_pinned && static_cast<std::size_t>(impl_->h_logits_cap) >= V) {
    Check(hipMemcpyAsync(impl_->h_logits_pinned, impl_->logits_d + (accepted - 1) * V, V * sizeof(float),
                         hipMemcpyDeviceToHost, impl_->ds),
          "commit winning logits pinned");
    Check(hipStreamSynchronize(impl_->ds), "commit verified sync");
    std::memcpy(s.logits_.data(), impl_->h_logits_pinned, V * sizeof(float));
  } else {
    Check(hipMemcpyAsync(s.logits_.data(), impl_->logits_d + (accepted - 1) * V, V * sizeof(float),
                         hipMemcpyDeviceToHost, impl_->ds),
          "commit winning logits");
    Check(hipStreamSynchronize(impl_->ds), "commit verified sync");
  }
  s.pos_ = pos0 + accepted;
  s.last_argmax_ = last_argmax_tok;
  s.last_argmax_pos_ = s.pos_;
  if ((s.dspark != nullptr || s.dflash2 != nullptr) && s.dspark_synced_pos_ == pos0) {
    s.dspark_synced_pos_ = pos0 + accepted;
  }
}

void Engine::DraftDflash2Greedy(Session& s, std::int32_t anchor_tok, int n_draft,
                                std::vector<std::int32_t>& out_ids) {
  const std::lock_guard lock(mutex_);
  if (!dflash2_ || !s.dflash2_ready() || s.pos_ < 1)
    throw std::runtime_error("inkling2: DraftDflash2Greedy called when DFlash2 state is not ready");
  if (n_draft <= 0 || n_draft > Dflash2Engine::k_max_draft)
    throw std::invalid_argument("dflash2 DraftDflash2Greedy invalid n_draft");
  out_ids.resize(static_cast<std::size_t>(n_draft));

  auto run_body = [&]() {
    kk::EmbedRows(impl_->ds, static_cast<int>(weights_.token_embd.type),
                  impl_->D(weights_.token_embd), kEmbd, dflash2_->tok_dev_ptr(), 1,
                  impl_->d_dspark_emb_raw, kEmbd);
    kk::RmsNorm(impl_->ds, impl_->d_dspark_emb_raw, kEmbd, impl_->DF(weights_.token_embd_norm),
                dflash2_->cur_slot0_ptr(), kEmbd, kEmbd, 1, weights_.config.rms_eps);
    dflash2_->DraftBody(impl_->ds, n_draft, false);
  };

  dflash2_->PrepareDraftCall(impl_->ds, *s.dflash2, anchor_tok, static_cast<int>(s.pos_), n_draft);
  const bool use_dg = impl_->use_graph && impl_->dspark_graph &&
                      (std::getenv("INKLING2_DFLASH2_NOGRAPH") == nullptr);
  const int graph_key = 200 + n_draft;
  if (use_dg) {
    auto it = impl_->draft_graphs.find(graph_key);
    if (it == impl_->draft_graphs.end() && impl_->failed_draft_graphs.count(graph_key) == 0) {
      const std::unique_lock<std::shared_mutex> gate(CaptureGate());
      if (hipStreamBeginCapture(impl_->ds, hipStreamCaptureModeThreadLocal) == hipSuccess) {
        bool ok = true;
        try {
          run_body();
        } catch (...) {
          ok = false;
        }
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(impl_->ds, &g) != hipSuccess || g == nullptr) ok = false;
        hipGraphExec_t ex = nullptr;
        if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess) ok = false;
        if (g) (void)hipGraphDestroy(g);
        (void)hipGetLastError();
        if (ok) {
          it = impl_->draft_graphs.emplace(graph_key, ex).first;
        } else {
          impl_->failed_draft_graphs.insert(graph_key);
          std::fprintf(stderr, "inkling2: dflash2 draft graph capture failed for n_draft=%d\n", n_draft);
        }
      } else {
        (void)hipGetLastError();
        impl_->failed_draft_graphs.insert(graph_key);
      }
    }
    if (it != impl_->draft_graphs.end()) {
      Check(hipGraphLaunch(it->second, impl_->ds), "dflash2 draft graph launch");
    } else {
      run_body();
    }
  } else {
    run_body();
  }
  Check(hipMemcpyAsync(out_ids.data(), dflash2_->tok_dev_ptr() + 1,
                       static_cast<std::size_t>(n_draft) * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost, impl_->ds),
        "dflash2 out copy");
  Check(hipStreamSynchronize(impl_->ds), "dflash2 sync");
}

namespace {
void HardenProcessSvmMappings() {
  if (const char* env = std::getenv("INKLING2_SVM_GUARD"); env != nullptr && std::atoi(env) == 0) {
    return;
  }
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  if (page_sz <= 0) return;
  const std::size_t ps = static_cast<std::size_t>(page_sz);

  // 1. Release cold .gguf file-backed tensor pages from process PTEs (keeps 64 KiB header safe)
  // so Linux kswapd0 page-cache reclamation never triggers ROCm SVM mmu_notifier queue eviction!
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find(".gguf") == std::string::npos) continue;
    unsigned long start = 0, end = 0;
    char perms[8] = {};
    if (std::sscanf(line.c_str(), "%lx-%lx %4s", &start, &end, perms) != 3) continue;
    if (perms[1] == 'w' || end <= start) continue;
    const std::size_t skip = 65536;
    const unsigned long adv_start = ((start + skip + ps - 1) / ps) * ps;
    if (end > adv_start + ps) {
      (void)::madvise(reinterpret_cast<void*>(adv_start), static_cast<std::size_t>(end - adv_start),
                      MADV_DONTNEED);
    }
  }

  // 2. Lock hot executable segments (capped at 768 MiB) into Unevictable LRU
  static bool locked_exec = false;
  if (!locked_exec) {
    locked_exec = true;
    std::size_t locked_bytes = 0;
    constexpr std::size_t kMaxLockBytes = 768ULL * 1024 * 1024;
    ::dl_iterate_phdr(
        [](struct ::dl_phdr_info* info, std::size_t, void* data) -> int {
          auto* total = static_cast<std::size_t*>(data);
          const long p = ::sysconf(_SC_PAGESIZE);
          const std::size_t align = static_cast<std::size_t>(p > 0 ? p : 4096);
          for (int i = 0; i < info->dlpi_phnum; ++i) {
            const auto& ph = info->dlpi_phdr[i];
            if (ph.p_type != PT_LOAD || (ph.p_flags & PF_X) == 0 || ph.p_memsz == 0) continue;
            const std::uintptr_t beg = (info->dlpi_addr + ph.p_vaddr) & ~(align - 1);
            const std::uintptr_t end =
                (info->dlpi_addr + ph.p_vaddr + ph.p_memsz + align - 1) & ~(align - 1);
            const std::size_t len = end - beg;
            if (*total + len > kMaxLockBytes) continue;
            if (::mlock(reinterpret_cast<const void*>(beg), len) == 0) *total += len;
          }
          return 0;
        },
        &locked_bytes);
  }
}
}  // namespace

void Engine::DraftDflash2Sampled(Session& s, std::int32_t anchor_tok, int n_draft,
                                 float temperature, std::span<const float> sample_uniforms,
                                 std::vector<dflash2_proposal>& out_proposals,
                                 float top_p, float min_p, float point_mass_thr) {
  const std::lock_guard lock(mutex_);
  if (!dflash2_ || !s.dflash2_ready() || s.pos_ < 1)
    throw std::runtime_error("inkling2: DraftDflash2Sampled called when DFlash2 state is not ready");
  if (n_draft <= 0 || n_draft > Dflash2Engine::k_max_draft)
    throw std::invalid_argument("dflash2 DraftDflash2Sampled invalid n_draft");
  auto run_body = [&]() {
    kk::EmbedRows(impl_->ds, static_cast<int>(weights_.token_embd.type),
                  impl_->D(weights_.token_embd), kEmbd, dflash2_->tok_dev_ptr(), 1,
                  impl_->d_dspark_emb_raw, kEmbd);
    kk::RmsNorm(impl_->ds, impl_->d_dspark_emb_raw, kEmbd, impl_->DF(weights_.token_embd_norm),
                dflash2_->cur_slot0_ptr(), kEmbd, kEmbd, 1, weights_.config.rms_eps);
    dflash2_->DraftBody(impl_->ds, n_draft, true);
  };
  dflash2_->PrepareDraftCall(impl_->ds, *s.dflash2, anchor_tok, static_cast<int>(s.pos_),
                             n_draft, temperature, sample_uniforms, top_p, min_p, point_mass_thr);
  const bool use_dg = impl_->use_graph && impl_->dspark_graph &&
                      (std::getenv("INKLING2_DFLASH2_NOGRAPH") == nullptr);
  const int graph_key = 400 + n_draft;
  if (use_dg) {
    auto it = impl_->draft_graphs.find(graph_key);
    if (it == impl_->draft_graphs.end() && impl_->failed_draft_graphs.count(graph_key) == 0) {
      const std::unique_lock<std::shared_mutex> gate(CaptureGate());
      if (hipStreamBeginCapture(impl_->ds, hipStreamCaptureModeThreadLocal) == hipSuccess) {
        bool ok = true;
        try { run_body(); } catch (...) { ok = false; }
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(impl_->ds, &g) != hipSuccess || g == nullptr) ok = false;
        hipGraphExec_t ex = nullptr;
        if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess) ok = false;
        if (g) (void)hipGraphDestroy(g);
        (void)hipGetLastError();
        if (ok) it = impl_->draft_graphs.emplace(graph_key, ex).first;
        else impl_->failed_draft_graphs.insert(graph_key);
      } else {
        (void)hipGetLastError();
        impl_->failed_draft_graphs.insert(graph_key);
      }
    }
    if (it != impl_->draft_graphs.end()) {
      Check(hipGraphLaunch(it->second, impl_->ds), "dflash2 sampled graph launch");
    } else {
      run_body();
    }
  } else {
    run_body();
  }
  dflash2_->CopySampledProposals(impl_->ds, n_draft, out_proposals);
}

void Engine::DraftDflash2Tree(Session& s, std::int32_t anchor_tok, int beam_steps,
                              std::vector<dflash2::dflash2_beam_node>& out_pool) {
  const std::lock_guard lock(mutex_);
  if (!dflash2_ || !s.dflash2_ready() || s.pos_ < 1)
    throw std::runtime_error("inkling2: DraftDflash2Tree called when DFlash2 state is not ready");
  if (beam_steps <= 0 || beam_steps > Dflash2Engine::k_max_draft)
    throw std::invalid_argument("dflash2 DraftDflash2Tree invalid beam_steps");
  const int n_nodes = 1 + beam_steps * Dflash2Engine::k_beam_w;
  out_pool.resize(static_cast<std::size_t>(n_nodes));
  auto run_body = [&]() {
    kk::EmbedRows(impl_->ds, static_cast<int>(weights_.token_embd.type),
                  impl_->D(weights_.token_embd), kEmbd, dflash2_->tok_dev_ptr(), 1,
                  impl_->d_dspark_emb_raw, kEmbd);
    kk::RmsNorm(impl_->ds, impl_->d_dspark_emb_raw, kEmbd, impl_->DF(weights_.token_embd_norm),
                dflash2_->cur_slot0_ptr(), kEmbd, kEmbd, 1, weights_.config.rms_eps);
    dflash2_->DraftTreeBody(impl_->ds, beam_steps);
  };
  dflash2_->PrepareDraftCall(impl_->ds, *s.dflash2, anchor_tok, static_cast<int>(s.pos_), beam_steps);
  const bool use_dg = impl_->use_graph && impl_->dspark_graph &&
                      (std::getenv("INKLING2_DFLASH2_NOGRAPH") == nullptr);
  const int graph_key = 300 + beam_steps;
  if (use_dg) {
    auto it = impl_->draft_graphs.find(graph_key);
    if (it == impl_->draft_graphs.end() && impl_->failed_draft_graphs.count(graph_key) == 0) {
      const std::unique_lock<std::shared_mutex> gate(CaptureGate());
      if (hipStreamBeginCapture(impl_->ds, hipStreamCaptureModeThreadLocal) == hipSuccess) {
        bool ok = true;
        try { run_body(); } catch (...) { ok = false; }
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(impl_->ds, &g) != hipSuccess || g == nullptr) ok = false;
        hipGraphExec_t ex = nullptr;
        if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess) ok = false;
        if (g) (void)hipGraphDestroy(g);
        (void)hipGetLastError();
        if (ok) it = impl_->draft_graphs.emplace(graph_key, ex).first;
        else impl_->failed_draft_graphs.insert(graph_key);
      } else {
        (void)hipGetLastError();
        impl_->failed_draft_graphs.insert(graph_key);
      }
    }
    if (it != impl_->draft_graphs.end()) {
      Check(hipGraphLaunch(it->second, impl_->ds), "dflash2 tree graph launch");
    } else {
      run_body();
    }
  } else {
    run_body();
  }
  Check(hipMemcpyAsync(out_pool.data(), dflash2_->beam_pool_dev_ptr(),
                       static_cast<std::size_t>(n_nodes) * sizeof(dflash2::dflash2_beam_node),
                       hipMemcpyDeviceToHost, impl_->ds),
        "dflash2 tree out copy");
  Check(hipStreamSynchronize(impl_->ds), "dflash2 tree sync");
}

void Engine::VerifyTreeGreedy(Session& s, std::span<const std::int32_t> tokens,
                              std::span<const int> parents, std::vector<std::int32_t>& out_argmax_ids) {
  const std::lock_guard lock(mutex_);
  if (tokens.empty() || tokens.size() > kMaxVerify || parents.size() != tokens.size())
    throw std::runtime_error("inkling2: bad tree verify width");
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
    if ((i == 0 && parents[i] != -1) || (i > 0 && (parents[i] < 0 || parents[i] >= static_cast<int>(i))))
      throw std::runtime_error("inkling2: invalid tree parent");
  }
  int max_dep = 0;
  std::vector<int> dep(tokens.size(), 0);
  for (std::size_t i = 1; i < tokens.size(); ++i) {
    dep[i] = dep[parents[i]] + 1;
    max_dep = std::max(max_dep, dep[i]);
  }
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + tokens.size());
  s.InvalidateArgmax();
  impl_->VerifyTreeGreedy(s, tokens, parents, out_argmax_ids);
}

void Engine::VerifySeqSampled(Session& s, std::span<const std::int32_t> tokens, double temperature,
                              std::vector<fast::CompactSampleSummary>& out_rows) {
  const std::lock_guard lock(mutex_);
  if (tokens.empty() || tokens.size() > kMaxVerify)
    throw std::runtime_error("inkling2: bad VerifySeqSampled width");
  for (const auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + tokens.size());
  s.InvalidateArgmax();
  impl_->VerifySeqSampled(s, tokens, temperature, out_rows);
}

void Engine::VerifyTreeSampled(Session& s, std::span<const std::int32_t> tokens,
                               std::span<const int> parents, double temperature,
                               std::vector<fast::CompactSampleSummary>& out_rows) {
  const std::lock_guard lock(mutex_);
  if (tokens.empty() || tokens.size() > kMaxVerify || parents.size() != tokens.size())
    throw std::runtime_error("inkling2: bad VerifyTreeSampled width");
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
    if ((i == 0 && parents[i] != -1) || (i > 0 && (parents[i] < 0 || parents[i] >= static_cast<int>(i))))
      throw std::runtime_error("inkling2: invalid tree parent");
  }
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  if (s.hooks_ != nullptr) s.hooks_->BeforeWrite(s.pos_, s.pos_ + tokens.size());
  s.InvalidateArgmax();
  impl_->VerifyTreeSampled(s, tokens, parents, temperature, out_rows);
}

void Engine::FetchVerifiedLogitRow(int slot_idx, std::vector<float>& out_row) {
  const std::lock_guard lock(mutex_);
  if (slot_idx < 0 || static_cast<std::size_t>(slot_idx) >= kMaxVerify)
    throw std::runtime_error("inkling2: FetchVerifiedLogitRow slot out of range");
  const std::size_t V = weights_.config.n_vocab_text;
  out_row.resize(V);
  if (impl_->h_logits_pinned && static_cast<std::size_t>(impl_->h_logits_cap) >= V) {
    Check(hipMemcpyAsync(impl_->h_logits_pinned, impl_->logits_d + static_cast<std::size_t>(slot_idx) * V,
                         V * sizeof(float), hipMemcpyDeviceToHost, impl_->ds),
          "fetch verified row pinned");
    Check(hipStreamSynchronize(impl_->ds), "fetch verified row sync");
    std::memcpy(out_row.data(), impl_->h_logits_pinned, V * sizeof(float));
  } else {
    Check(hipMemcpyAsync(out_row.data(), impl_->logits_d + static_cast<std::size_t>(slot_idx) * V,
                         V * sizeof(float), hipMemcpyDeviceToHost, impl_->ds),
          "fetch verified row");
    Check(hipStreamSynchronize(impl_->ds), "fetch verified row sync");
  }
}

void Engine::CommitTreeVerifiedFromDevice(Session& s, std::size_t pos0, std::span<const int> win_nodes,
                                          std::int32_t last_argmax_tok) {
  const std::lock_guard lock(mutex_);
  const std::size_t accepted = win_nodes.size();
  if (accepted == 0 || accepted > kMaxVerify)
    throw std::runtime_error("inkling2: invalid CommitTreeVerifiedFromDevice count");
  fs::WinCommitArgs wa{};
  wa.n_acc = static_cast<int>(accepted);
  wa.pos0 = static_cast<int>(pos0);
  wa.slot_base = 0;
  for (std::size_t i = 0; i < accepted; ++i) wa.win_nodes[i] = win_nodes[i];
  const bool update_ds = (((dspark_ != nullptr && s.dspark != nullptr) ||
                           (dflash2_ != nullptr && s.dflash2 != nullptr)) &&
                          s.dspark_synced_pos_ == pos0);
  float* const dst_taps[4] = {impl_->d_win_taps[0], impl_->d_win_taps[1], impl_->d_win_taps[2], impl_->d_win_taps[3]};
  const float* const src_taps[4] = {impl_->d_taps[0], impl_->d_taps[1], impl_->d_taps[2], impl_->d_taps[3]};
  fs::CommitTreeWin(impl_->ds, static_cast<const fs::SlotEntry*>(s.tbl_), impl_->d_tree_conv_rec, wa,
                    update_ds ? dst_taps : nullptr, update_ds ? src_taps : nullptr);
  if (update_ds) {
    if (dflash2_ != nullptr) {
      dflash2_->UpdateContext(impl_->ds, *s.dflash2, static_cast<int>(pos0), wa.n_acc, dst_taps);
    } else {
      dspark_->UpdateContext(impl_->ds, *s.dspark, static_cast<int>(pos0), wa.n_acc, dst_taps, wa.n_acc);
    }
    s.dspark_synced_pos_ = pos0 + accepted;
  }
  const int win_last = win_nodes.back();
  const std::size_t V = weights_.config.n_vocab_text;
  s.logits_.resize(V);
  if (impl_->h_logits_pinned && static_cast<std::size_t>(impl_->h_logits_cap) >= V) {
    Check(hipMemcpyAsync(impl_->h_logits_pinned, impl_->logits_d + static_cast<std::size_t>(win_last) * V,
                         V * sizeof(float), hipMemcpyDeviceToHost, impl_->ds),
          "commit winning tree logits pinned");
    Check(hipStreamSynchronize(impl_->ds), "commit tree sync");
    std::memcpy(s.logits_.data(), impl_->h_logits_pinned, V * sizeof(float));
  } else {
    Check(hipMemcpyAsync(s.logits_.data(), impl_->logits_d + static_cast<std::size_t>(win_last) * V,
                         V * sizeof(float), hipMemcpyDeviceToHost, impl_->ds),
          "commit winning tree logits");
    Check(hipStreamSynchronize(impl_->ds), "commit tree sync");
  }
  s.pos_ = pos0 + accepted;
  s.last_argmax_ = last_argmax_tok;
  s.last_argmax_pos_ = s.pos_;
}

void Engine::VerifyForest(std::span<const ForestSlice> slices, bool want_logits,
                          std::vector<std::int32_t>& out_argmax_ids,
                          std::vector<float>* out_logits,
                          std::span<const double> row_temperatures,
                          std::vector<fast::CompactSampleSummary>* out_compact_rows) {
  const std::lock_guard lock(mutex_);
  if (slices.empty() || slices.size() > kMaxDecodeBatch)
    throw std::runtime_error("inkling2: bad forest slice count");
  std::size_t total_m = 0;
  for (std::size_t b = 0; b < slices.size(); ++b) {
    const auto& sl = slices[b];
    if (sl.session == nullptr || sl.tokens.empty() || sl.parents.size() != sl.tokens.size())
      throw std::runtime_error("inkling2: invalid forest slice");
    for (std::size_t p = 0; p < b; ++p)
      if (slices[p].session == sl.session)
        throw std::runtime_error("inkling2: duplicate session in VerifyForest");
    for (std::size_t l = 0; l < sl.tokens.size(); ++l) {
      if (sl.tokens[l] < 0 || static_cast<std::uint32_t>(sl.tokens[l]) >= weights_.config.n_vocab_text)
        throw std::runtime_error("inkling2: forest token id out of range");
      if ((l == 0 && sl.parents[l] != -1) ||
          (l > 0 && (sl.parents[l] < 0 || sl.parents[l] >= static_cast<int>(l))))
        throw std::runtime_error("inkling2: invalid forest tree parent");
    }
    if (sl.session->pos_ + sl.tokens.size() > max_context_)
      throw std::runtime_error("inkling2: context exhausted in VerifyForest");
    total_m += sl.tokens.size();
  }
  if (total_m == 0 || total_m > kMaxVerify)
    throw std::runtime_error("inkling2: forest total nodes exceed kMaxVerify");
  for (const auto& sl : slices) {
    if (sl.session->hooks_ != nullptr)
      sl.session->hooks_->BeforeWrite(sl.session->pos_, sl.session->pos_ + sl.tokens.size());
    sl.session->InvalidateArgmax();
  }
  impl_->VerifyForestRun(slices, want_logits, out_argmax_ids, out_logits, row_temperatures, out_compact_rows);
}

void Engine::CommitForest(std::span<const ForestCommit> commits) {
  const std::lock_guard lock(mutex_);
  if (commits.empty() || commits.size() > kMaxDecodeBatch)
    throw std::runtime_error("inkling2: bad CommitForest count");
  const std::size_t V = weights_.config.n_vocab_text;
  float* const dst_taps[4] = {impl_->d_win_taps[0], impl_->d_win_taps[1], impl_->d_win_taps[2], impl_->d_win_taps[3]};
  const float* const src_taps[4] = {impl_->d_taps[0], impl_->d_taps[1], impl_->d_taps[2], impl_->d_taps[3]};

  std::size_t d2h_count = 0;
  for (const auto& c : commits) {
    if (c.session == nullptr || c.win_nodes.empty() || c.win_nodes.size() > kMaxVerify)
      throw std::runtime_error("inkling2: invalid ForestCommit entry");
    if (c.win_nodes[0] != c.slot_base)
      throw std::runtime_error("inkling2: ForestCommit root mismatch");
    if (c.host_logits == nullptr) ++d2h_count;
  }
  const bool use_pinned =
      d2h_count > 0 && impl_->h_logits_pinned != nullptr &&
      static_cast<std::size_t>(impl_->h_logits_cap) >= d2h_count * V;

  std::size_t d2h_idx = 0;
  std::vector<std::size_t> pinned_slot(commits.size(), ~std::size_t{0});
  for (std::size_t b = 0; b < commits.size(); ++b) {
    const auto& c = commits[b];
    Session& s = *c.session;
    const std::size_t accepted = c.win_nodes.size();
    fs::WinCommitArgs wa{};
    wa.n_acc = static_cast<int>(accepted);
    wa.pos0 = static_cast<int>(c.pos0);
    wa.slot_base = c.slot_base;
    for (std::size_t i = 0; i < accepted; ++i) wa.win_nodes[i] = c.win_nodes[i];
    const bool update_ds = (((dspark_ != nullptr && s.dspark != nullptr) ||
                             (dflash2_ != nullptr && s.dflash2 != nullptr)) &&
                            s.dspark_synced_pos_ == c.pos0);
    fs::CommitTreeWin(impl_->ds, static_cast<const fs::SlotEntry*>(s.tbl_), impl_->d_tree_conv_rec, wa,
                      update_ds ? dst_taps : nullptr, update_ds ? src_taps : nullptr);
    if (update_ds) {
      if (dflash2_ != nullptr) {
        dflash2_->UpdateContext(impl_->ds, *s.dflash2, static_cast<int>(c.pos0), wa.n_acc, dst_taps);
      } else {
        dspark_->UpdateContext(impl_->ds, *s.dspark, static_cast<int>(c.pos0), wa.n_acc, dst_taps, wa.n_acc);
      }
      s.dspark_synced_pos_ = c.pos0 + accepted;
    }
    if (c.host_logits == nullptr) {
      const int win_last = c.win_nodes.back();
      s.logits_.resize(V);
      float* dst = nullptr;
      if (use_pinned) {
        dst = impl_->h_logits_pinned + d2h_idx * V;
        pinned_slot[b] = d2h_idx;
      } else {
        dst = s.logits_.data();
      }
      ++d2h_idx;
      Check(hipMemcpyAsync(dst, impl_->logits_d + static_cast<std::size_t>(win_last) * V,
                           V * sizeof(float), hipMemcpyDeviceToHost, impl_->ds),
            "commit forest logits");
    }
  }
  Check(hipStreamSynchronize(impl_->ds), "commit forest sync");

  for (std::size_t b = 0; b < commits.size(); ++b) {
    const auto& c = commits[b];
    Session& s = *c.session;
    const std::size_t accepted = c.win_nodes.size();
    s.logits_.resize(V);
    if (c.host_logits != nullptr) {
      std::memcpy(s.logits_.data(), c.host_logits, V * sizeof(float));
    } else if (use_pinned) {
      std::memcpy(s.logits_.data(), impl_->h_logits_pinned + pinned_slot[b] * V, V * sizeof(float));
    }
    s.pos_ = c.pos0 + accepted;
    s.last_argmax_ = c.last_argmax_tok;
    s.last_argmax_pos_ = s.pos_;
  }
}

}  // namespace gufo::models::inkling2
