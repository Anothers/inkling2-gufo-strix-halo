#include "src/dspark.hpp"
#include "src/hip/fast.hpp"
#include <cstdlib>

#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace gufo::models::inkling2 {
namespace {

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dspark: ") + what + ": " + hipGetErrorString(e));
}

void* AllocDev(std::size_t bytes, const char* what) {
  void* p = nullptr;
  hipError_t e = hipMalloc(&p, bytes);
  if (e == hipErrorOutOfMemory) {
    (void)hipGetLastError();
    e = hipMallocManaged(&p, bytes, hipMemAttachGlobal);
    if (e == hipSuccess) (void)hipMemAdvise(p, bytes, hipMemAdviseSetCoarseGrain, 0);
    (void)hipGetLastError();
  }
  if (e != hipSuccess || p == nullptr)
    throw std::runtime_error(std::string("inkling2 dspark: alloc failed ") + what + ": " +
                             hipGetErrorString(e));
  return p;
}

std::optional<std::uint64_t> MetaU64(const core::GgufReader& r, std::string_view k) {
  const auto* m = r.FindMetadata(k);
  if (!m) return std::nullopt;
  return std::visit([](const auto& v) -> std::optional<std::uint64_t> {
    using T = std::decay_t<decltype(v)>;
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>)
      return static_cast<std::uint64_t>(v);
    return std::nullopt;
  }, m->value);
}

std::optional<double> MetaF64(const core::GgufReader& r, std::string_view k) {
  const auto* m = r.FindMetadata(k);
  if (!m) return std::nullopt;
  return std::visit([](const auto& v) -> std::optional<double> {
    using T = std::decay_t<decltype(v)>;
    if constexpr (std::is_floating_point_v<T>) return static_cast<double>(v);
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) return static_cast<double>(v);
    return std::nullopt;
  }, m->value);
}

}  // namespace

DsparkSessionState::~DsparkSessionState() {
  for (int i = 0; i < 3; ++i) {
    if (ctx_k[i]) (void)hipFree(ctx_k[i]);
    if (ctx_v[i]) (void)hipFree(ctx_v[i]);
  }
  if (frnn_ring) (void)hipFree(frnn_ring);
}

DsparkEngine::~DsparkEngine() {
  for (void* p : allocs_)
    if (p) (void)hipFree(p);
  for (int i = 0; i < 3; ++i)
    if (d_ctx_fused_[i]) (void)hipFree(d_ctx_fused_[i]);
  if (d_ctx_k_tmp_) (void)hipFree(d_ctx_k_tmp_);
  if (d_ctx_v_tmp_) (void)hipFree(d_ctx_v_tmp_);
  if (d_ctx_f16_) (void)hipFree(d_ctx_f16_);
}

std::unique_ptr<DsparkEngine> DsparkEngine::Load(
    const std::string& gguf_path, const void* target_lm_head_q8, int vocab_unpadded,
    std::uint32_t max_context, std::string* error) {
  try {
    if (target_lm_head_q8 == nullptr)
      throw std::runtime_error("target lm_head is not Q8_0 (required for DSpark)");
    core::GgufOpenOptions open;
    std::string why;
    auto reader = core::GgufReader::OpenFile(gguf_path, &why, open);
    if (!reader) throw std::runtime_error("cannot open " + gguf_path + ": " + why);

    const auto* arch_m = reader->FindMetadata("general.architecture");
    const auto* arch =
        arch_m ? std::get_if<std::string_view>(&arch_m->value) : nullptr;
    if (!arch || *arch != "dflash")
      throw std::runtime_error("expected general.architecture=dflash in " + gguf_path);

    auto eng = std::unique_ptr<DsparkEngine>(new DsparkEngine());
    eng->max_context_ = max_context;
    eng->w_.target_lm_head_q8 = target_lm_head_q8;
    eng->w_.vocab_unpadded = vocab_unpadded;
    eng->w_.rms_eps = static_cast<float>(MetaF64(*reader, "dflash.attention.layer_norm_rms_epsilon").value_or(1e-6));
    eng->w_.rope_theta = static_cast<float>(MetaF64(*reader, "dflash.rope.freq_base").value_or(1000000.0));
    eng->w_.swa_win = static_cast<int>(MetaU64(*reader, "dflash.attention.sliding_window").value_or(1024));
    eng->w_.rank = static_cast<int>(MetaU64(*reader, "dflash.dspark.markov_rank").value_or(256));

    if (const auto* tv = reader->FindMetadata("dflash.target_layers")) {
      std::vector<int> vs;
      if (const auto* uvec = std::get_if<std::vector<std::uint64_t>>(&tv->value)) {
        for (auto v : *uvec) vs.push_back(static_cast<int>(v));
      } else if (const auto* ivec = std::get_if<std::vector<std::int64_t>>(&tv->value)) {
        for (auto v : *ivec) vs.push_back(static_cast<int>(v));
      }
      if (vs.size() == 4)
        for (int i = 0; i < 4; ++i) eng->target_visits_[i] = vs[i];
    }
    if (const auto* swp = reader->FindMetadata("dflash.attention.sliding_window_pattern")) {
      if (const auto* uvec = std::get_if<std::vector<std::uint64_t>>(&swp->value)) {
        for (std::size_t i = 0; i < std::min<std::size_t>(3, uvec->size()); ++i)
          eng->w_.layers[i].is_swa = ((*uvec)[i] != 0);
      } else if (const auto* ivec = std::get_if<std::vector<std::int64_t>>(&swp->value)) {
        for (std::size_t i = 0; i < std::min<std::size_t>(3, ivec->size()); ++i)
          eng->w_.layers[i].is_swa = ((*ivec)[i] != 0);
      } else {
        eng->w_.layers[0].is_swa = true;
        eng->w_.layers[1].is_swa = false;
        eng->w_.layers[2].is_swa = true;
      }
    } else {
      eng->w_.layers[0].is_swa = true;
      eng->w_.layers[1].is_swa = false;
      eng->w_.layers[2].is_swa = true;
    }

    auto upload = [&](std::string_view name, core::GgmlType want_type, const char* label) -> const void* {
      const auto* t = reader->FindTensor(name);
      if (!t) throw std::runtime_error(std::string("missing tensor ") + std::string(name));
      if (t->type != want_type)
        throw std::runtime_error(std::string("tensor ") + std::string(name) + " unexpected type");
      void* dev = AllocDev(t->size_bytes, label);
      eng->allocs_.push_back(dev);
      CheckHip(hipMemcpy(dev, t->data, t->size_bytes, hipMemcpyHostToDevice), label);
      eng->weight_bytes_ += t->size_bytes;
      return dev;
    };
    auto uf32 = [&](std::string_view name) -> const float* {
      return static_cast<const float*>(upload(name, core::GgmlType::kF32, "dspark f32"));
    };
    auto uq8 = [&](std::string_view name) -> const void* {
      return upload(name, core::GgmlType::kQ8_0, "dspark q8_0");
    };
    auto ubf16 = [&](std::string_view name) -> const void* {
      return upload(name, core::GgmlType::kBF16, "dspark bf16");
    };

    eng->w_.fuse_weight = uf32("dspark_fuse.weight");
    eng->w_.mask_embd = uf32("mask_embd.weight");
    eng->w_.output_norm = uf32("output_norm.weight");
    eng->w_.markov_dflare_norm = uf32("dspark_norm.weight");
    eng->w_.markov_w1 = ubf16("markov_w1.weight");
    eng->w_.joint_proj_w = ubf16("joint_proj.weight");
    eng->w_.joint_proj_b = uf32("joint_proj.bias");
    eng->w_.hidden_out_w = ubf16("dspark_hidden_out.weight");
    eng->w_.hidden_out_b = uf32("dspark_hidden_out.bias");

    for (int il = 0; il < 3; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      auto& L = eng->w_.layers[il];
      L.dflare_norm = uf32(p + "dflare_norm.weight");
      L.input_norm = uf32(p + "attn_norm.weight");
      L.post_attn_norm = uf32(p + "ffn_norm.weight");
      L.q_norm = uf32(p + "attn_q_norm.weight");
      L.k_norm = uf32(p + "attn_k_norm.weight");
      L.k_ctx_norm = uf32(p + "attn_k_ctx_norm.weight");
      L.q_proj = uq8(p + "attn_q.weight");
      L.k_proj = uq8(p + "attn_k.weight");
      L.v_proj = uq8(p + "attn_v.weight");
      L.o_proj = uq8(p + "attn_output.weight");
      L.k_proj_ctx = uq8(p + "attn_k_ctx.weight");
      L.v_proj_ctx = uq8(p + "attn_v_ctx.weight");
      L.gate_proj = uq8(p + "ffn_gate.weight");
      L.up_proj = uq8(p + "ffn_up.weight");
      L.down_proj = uq8(p + "ffn_down.weight");
    }

    auto alloc_sc = [&](std::size_t bytes, const char* what) -> void* {
      void* p = AllocDev(bytes, what);
      eng->allocs_.push_back(p);
      return p;
    };
    constexpr std::size_t B = kBlockSize;
    eng->d_cur_ = static_cast<float*>(alloc_sc(B * 2304 * 4, "ds_cur"));
    eng->d_h_ = static_cast<float*>(alloc_sc(B * 2304 * 4, "ds_h"));
    eng->d_q_ = static_cast<float*>(alloc_sc(B * 3072 * 4, "ds_q"));
    eng->d_k_ = static_cast<float*>(alloc_sc(B * 1024 * 4, "ds_k"));
    eng->d_v_ = static_cast<float*>(alloc_sc(B * 1024 * 4, "ds_v"));
    eng->d_ao_ = static_cast<float*>(alloc_sc(B * 3072 * 4, "ds_ao"));
    eng->d_mg_ = static_cast<float*>(alloc_sc(B * 9216 * 4, "ds_mg"));
    eng->d_mu_ = static_cast<float*>(alloc_sc(B * 9216 * 4, "ds_mu"));
    eng->d_frnn_ = static_cast<float*>(alloc_sc(2304 * 4, "ds_frnn"));
    eng->d_st_[0] = static_cast<float*>(alloc_sc(eng->w_.rank * 4, "ds_st0"));
    eng->d_st_[1] = static_cast<float*>(alloc_sc(eng->w_.rank * 4, "ds_st1"));
    eng->d_lat_ = static_cast<float*>(alloc_sc(eng->w_.rank * 4, "ds_lat"));
    eng->d_corr_ = static_cast<float*>(alloc_sc(2304 * 4, "ds_corr"));
    eng->d_cand_v_ = static_cast<float*>(alloc_sc(kMaxDraft * 512 * 4, "ds_candv"));
    eng->d_cand_i_ = static_cast<std::int32_t*>(alloc_sc(kMaxDraft * 512 * 4, "ds_candi"));
    eng->d_cand_tmp_v_ = static_cast<float*>(alloc_sc(32 * 4, "ds_candtmpv"));
    eng->d_cand_tmp_i_ = static_cast<std::int32_t*>(alloc_sc(32 * 4, "ds_candtmpi"));
    eng->d_tok_dev_ = static_cast<std::int32_t*>(alloc_sc(B * 4, "ds_tok"));
    eng->d_params_ = static_cast<dspark::DraftRuntimeParams*>(
        alloc_sc(sizeof(dspark::DraftRuntimeParams), "ds_params"));
    eng->d_beam_pool_ = static_cast<dspark::BeamNode*>(
        alloc_sc(kBeamPoolMax * sizeof(dspark::BeamNode), "ds_beam_pool"));
    for (int i = 0; i < 2; ++i) {
      eng->d_beam_st_[i] = static_cast<float*>(alloc_sc(kBeamW * eng->w_.rank * 4, "ds_beam_st"));
      eng->d_beam_act_node_[i] = static_cast<std::int32_t*>(alloc_sc(kBeamW * 4, "ds_beam_anode"));
      eng->d_beam_act_tok_[i] = static_cast<std::int32_t*>(alloc_sc(kBeamW * 4, "ds_beam_atok"));
      eng->d_beam_act_lp_[i] = static_cast<float*>(alloc_sc(kBeamW * 4, "ds_beam_alp"));
    }
    eng->d_beam_tmp_st_ = static_cast<float*>(alloc_sc(kBeamW * eng->w_.rank * 4, "ds_beam_tmpst"));
    eng->d_beam_lat_ = static_cast<float*>(alloc_sc(kBeamW * eng->w_.rank * 4, "ds_beam_lat"));
    eng->d_beam_corr_ = static_cast<float*>(alloc_sc(kBeamW * 2304 * 4, "ds_beam_corr"));
    eng->d_beam_logits_ = static_cast<float*>(alloc_sc(kBeamW * 512 * 4, "ds_beam_logits"));

    if (const char* t = std::getenv("INKLING2_DSPARK_Q4_HEAD"))
      eng->q4_head_ = (std::atoi(t) != 0);
    if (const char* t = std::getenv("INKLING2_FAST_DSPARK_CTX"))
      eng->fast_ctx_ = (std::atoi(t) != 0);
    if (eng->q4_head_) {
      const std::size_t q4_bytes =
          static_cast<std::size_t>(vocab_unpadded) * (2304 / 32) * 18;
      void* q4_dev = alloc_sc(q4_bytes, "ds_lm_head_q4");
      dspark::ConvertLmHeadQ8ToQ4(nullptr, target_lm_head_q8, q4_dev, vocab_unpadded);
      CheckHip(hipDeviceSynchronize(), "convert lm_head q4");
      eng->w_.target_lm_head_q4 = q4_dev;
      eng->weight_bytes_ += q4_bytes;
    }

    eng->fingerprint_ = core::GgufIdentityHex(*reader);
    return eng;
  } catch (const std::exception& ex) {
    if (error) *error = ex.what();
    return nullptr;
  }
}

std::size_t DsparkEngine::session_bytes() const {
  std::size_t b = static_cast<std::size_t>(max_context_) * 2304 * 2;  // frnn
  for (int i = 0; i < 3; ++i) {
    const std::size_t cap = w_.layers[i].is_swa ? static_cast<std::size_t>(kSwaRing) : max_context_;
    b += cap * 1024 * 2 * 2;  // K + V
  }
  return b;
}

std::unique_ptr<DsparkSessionState> DsparkEngine::NewSessionState() const {
  auto ss = std::make_unique<DsparkSessionState>();
  ss->frnn_cap = static_cast<int>(max_context_);
  const std::size_t fb = static_cast<std::size_t>(ss->frnn_cap) * 2304 * 2;
  ss->frnn_ring = AllocDev(fb, "dspark frnn");
  ss->bytes += fb;
  for (int i = 0; i < 3; ++i) {
    ss->kv_cap[i] = w_.layers[i].is_swa ? kSwaRing : static_cast<int>(max_context_);
    const std::size_t kb = static_cast<std::size_t>(ss->kv_cap[i]) * 1024 * 2;
    ss->ctx_k[i] = AllocDev(kb, "dspark ctx k");
    ss->ctx_v[i] = AllocDev(kb, "dspark ctx v");
    ss->bytes += 2 * kb;
  }
  return ss;
}

void DsparkEngine::EnsureCtxScratch(int n) {
  if (n <= ctx_cap_) return;
  for (int i = 0; i < 3; ++i) {
    if (d_ctx_fused_[i]) (void)hipFree(d_ctx_fused_[i]);
    d_ctx_fused_[i] = nullptr;
  }
  if (d_ctx_k_tmp_) (void)hipFree(d_ctx_k_tmp_);
  if (d_ctx_v_tmp_) (void)hipFree(d_ctx_v_tmp_);
  if (d_ctx_f16_) (void)hipFree(d_ctx_f16_);
  d_ctx_k_tmp_ = nullptr;
  d_ctx_v_tmp_ = nullptr;
  d_ctx_f16_ = nullptr;

  const int new_cap = std::max(n, 64);
  for (int i = 0; i < 3; ++i)
    d_ctx_fused_[i] = static_cast<float*>(AllocDev(static_cast<std::size_t>(new_cap) * 2304 * 4, "ds ctx fused"));
  d_ctx_k_tmp_ = static_cast<float*>(AllocDev(static_cast<std::size_t>(new_cap) * 1024 * 4, "ds ctx k"));
  d_ctx_v_tmp_ = static_cast<float*>(AllocDev(static_cast<std::size_t>(new_cap) * 1024 * 4, "ds ctx v"));
  d_ctx_f16_ = AllocDev(static_cast<std::size_t>(new_cap) * 2304 * 2, "ds ctx f16");
  ctx_cap_ = new_cap;
}

void DsparkEngine::UpdateContext(hipStream_t s, DsparkSessionState& ss, int pos0, int n,
                                 const float* const taps[4], std::size_t,
                                 int prompt_end_pos, bool allow_lazy_swa) {
  if (n <= 0) return;
  EnsureCtxScratch(n);
  static const bool lazy_swa_on = []() {
    const char* v = std::getenv("INKLING2_DSPARK_LAZY_P");
    return v == nullptr || std::atoi(v) != 0;
  }();
  const bool only_l1_global =
      w_.layers[0].is_swa && !w_.layers[1].is_swa && w_.layers[2].is_swa;
  const bool global_only = allow_lazy_swa && lazy_swa_on && only_l1_global &&
                           prompt_end_pos > 0 && (pos0 + n <= prompt_end_pos - kSwaRing);
  const float* norms[4] = {
      w_.layers[0].dflare_norm,
      w_.layers[1].dflare_norm,
      w_.layers[2].dflare_norm,
      w_.markov_dflare_norm,
  };
  dspark::FuseTaps(s, w_.fuse_weight, norms, taps, n, pos0, ss.frnn_cap, d_ctx_fused_, ss.frnn_ring,
                   w_.rms_eps, global_only);
  for (int il = 0; il < 3; ++il) {
    const auto& L = w_.layers[il];
    if (global_only && L.is_swa) continue;
    if (fast_ctx_ && n >= 128) {
      fast::CvtF16(s, d_ctx_fused_[il], d_ctx_f16_, static_cast<std::size_t>(n) * 2304);
      const fast::DenseProjJob jobs[2] = {{L.k_proj_ctx, d_ctx_k_tmp_, 1024},
                                          {L.v_proj_ctx, d_ctx_v_tmp_, 1024}};
      fast::GemmDenseMulti(s, jobs, 2, 2304, d_ctx_f16_, n);
    } else {
      dspark::GemmQ8(s, 1024, 2304, L.k_proj_ctx, d_ctx_fused_[il], d_ctx_k_tmp_, n);
      dspark::GemmQ8(s, 1024, 2304, L.v_proj_ctx, d_ctx_fused_[il], d_ctx_v_tmp_, n);
    }
    dspark::WriteCtxKv(s, d_ctx_k_tmp_, d_ctx_v_tmp_, L.k_ctx_norm, pos0, n, ss.kv_cap[il],
                       ss.ctx_k[il], ss.ctx_v[il], w_.rms_eps, w_.rope_theta);
  }
}

void DsparkEngine::PrepareDraftCall(hipStream_t s, const DsparkSessionState& ss, int anchor_tok,
                                    int anchor_pos) {
  h_anchor_ = anchor_tok;
  h_params_.anchor_pos = anchor_pos;
  h_params_.frnn_cap = ss.frnn_cap;
  h_params_.frnn_ring = ss.frnn_ring;
  for (int i = 0; i < 3; ++i) {
    h_params_.kv_cap[i] = ss.kv_cap[i];
    h_params_.ctx_k[i] = ss.ctx_k[i];
    h_params_.ctx_v[i] = ss.ctx_v[i];
  }
  CheckHip(hipMemcpyAsync(d_tok_dev_, &h_anchor_, sizeof(std::int32_t), hipMemcpyHostToDevice, s),
           "anchor copy");
  CheckHip(hipMemcpyAsync(d_params_, &h_params_, sizeof(h_params_), hipMemcpyHostToDevice, s),
           "draft params copy");
}

void DsparkEngine::DraftBody(hipStream_t s, int n_draft) {
  constexpr int B = kBlockSize;
  dspark::DraftInitState(s, w_.mask_embd, d_params_, d_cur_, d_frnn_, d_st_[0], B, w_.rank);

  for (int il = 0; il < 3; ++il) {
    const auto& L = w_.layers[il];
    dspark::DraftRmsNorm(s, d_cur_, L.input_norm, d_h_, B, w_.rms_eps);
    dspark::GemmQkvQ8(s, L.q_proj, L.k_proj, L.v_proj, d_h_, d_q_, d_k_, d_v_, B);
    dspark::DraftQkNormRope(s, d_q_, d_k_, L.q_norm, L.k_norm, d_params_, B, w_.rms_eps,
                            w_.rope_theta);
    dspark::DraftBlockAttn(s, d_q_, d_params_, il, d_k_, d_v_, L.is_swa ? w_.swa_win : 0, B, d_ao_);
    dspark::GemmQ8(s, 2304, 3072, L.o_proj, d_ao_, d_h_, B);
    dspark::DraftAdd(s, d_cur_, d_h_, B * 2304);

    dspark::DraftRmsNorm(s, d_cur_, L.post_attn_norm, d_h_, B, w_.rms_eps);
    dspark::GateUpSwiGluQ8(s, L.gate_proj, L.up_proj, d_h_, d_mg_, 9216, B);
    dspark::GemmQ8(s, 2304, 9216, L.down_proj, d_mg_, d_h_, B);
    dspark::DraftAdd(s, d_cur_, d_h_, B * 2304);
  }

  dspark::DraftRmsNorm(s, d_cur_, w_.output_norm, d_cur_, B, w_.rms_eps);
  const bool use_q4 = (w_.target_lm_head_q4 != nullptr);
  if (use_q4)
    dspark::ScreenLmHeadQ4(s, w_.target_lm_head_q4, d_cur_ + 2304, n_draft, w_.vocab_unpadded,
                           d_cand_v_, d_cand_i_);
  else
    dspark::ScreenLmHeadQ8(s, w_.target_lm_head_q8, d_cur_ + 2304, n_draft, w_.vocab_unpadded,
                           d_cand_v_, d_cand_i_);

  for (int step = 1; step <= n_draft; ++step) {
    float* st_in = (step & 1) ? d_st_[0] : d_st_[1];
    float* st_out = (step & 1) ? d_st_[1] : d_st_[0];
    dspark::MarkovStepAndPick(
        s, d_tok_dev_ + (step - 1), st_in, st_out, d_lat_, d_corr_,
        d_cur_ + static_cast<std::size_t>(step) * 2304, d_frnn_, w_.markov_w1, w_.joint_proj_w,
        w_.joint_proj_b, w_.hidden_out_w, w_.hidden_out_b, w_.target_lm_head_q8,
        d_cand_v_ + static_cast<std::size_t>(step - 1) * 512,
        d_cand_i_ + static_cast<std::size_t>(step - 1) * 512, d_cand_tmp_v_, d_cand_tmp_i_,
        d_tok_dev_ + step, 2304, w_.rank, use_q4);
  }
}

void DsparkEngine::DraftTreeBody(hipStream_t s, int n_draft, float softcap) {
  constexpr int B = kBlockSize;
  dspark::DraftInitState(s, w_.mask_embd, d_params_, d_cur_, d_frnn_, d_st_[0], B, w_.rank);

  for (int il = 0; il < 3; ++il) {
    const auto& L = w_.layers[il];
    dspark::DraftRmsNorm(s, d_cur_, L.input_norm, d_h_, B, w_.rms_eps);
    dspark::GemmQkvQ8(s, L.q_proj, L.k_proj, L.v_proj, d_h_, d_q_, d_k_, d_v_, B);
    dspark::DraftQkNormRope(s, d_q_, d_k_, L.q_norm, L.k_norm, d_params_, B, w_.rms_eps,
                            w_.rope_theta);
    dspark::DraftBlockAttn(s, d_q_, d_params_, il, d_k_, d_v_, L.is_swa ? w_.swa_win : 0, B, d_ao_);
    dspark::GemmQ8(s, 2304, 3072, L.o_proj, d_ao_, d_h_, B);
    dspark::DraftAdd(s, d_cur_, d_h_, B * 2304);

    dspark::DraftRmsNorm(s, d_cur_, L.post_attn_norm, d_h_, B, w_.rms_eps);
    dspark::GateUpSwiGluQ8(s, L.gate_proj, L.up_proj, d_h_, d_mg_, 9216, B);
    dspark::GemmQ8(s, 2304, 9216, L.down_proj, d_mg_, d_h_, B);
    dspark::DraftAdd(s, d_cur_, d_h_, B * 2304);
  }

  dspark::DraftRmsNorm(s, d_cur_, w_.output_norm, d_cur_, B, w_.rms_eps);
  const bool use_q4 = (w_.target_lm_head_q4 != nullptr);
  if (use_q4)
    dspark::ScreenLmHeadQ4(s, w_.target_lm_head_q4, d_cur_ + 2304, n_draft, w_.vocab_unpadded,
                           d_cand_v_, d_cand_i_);
  else
    dspark::ScreenLmHeadQ8(s, w_.target_lm_head_q8, d_cur_ + 2304, n_draft, w_.vocab_unpadded,
                           d_cand_v_, d_cand_i_);

  dspark::BeamInit(s, d_tok_dev_, d_beam_pool_, d_beam_act_node_[0], d_beam_act_tok_[0],
                   d_beam_act_lp_[0]);

  for (int step = 1; step <= n_draft; ++step) {
    const int in_idx = (step & 1) ? 0 : 1;
    const int out_idx = 1 - in_idx;
    const int w_in = (step == 1) ? 1 : kBeamW;
    const float* st_in = (step == 1) ? d_st_[0] : d_beam_st_[in_idx];
    dspark::BeamMarkovStep(
        s, step, w_in, d_beam_act_node_[in_idx], d_beam_act_tok_[in_idx], d_beam_act_lp_[in_idx],
        st_in, d_beam_tmp_st_, d_beam_lat_, d_beam_corr_, d_beam_logits_, d_beam_st_[out_idx],
        d_beam_pool_, d_beam_act_node_[out_idx], d_beam_act_tok_[out_idx], d_beam_act_lp_[out_idx],
        d_cur_ + static_cast<std::size_t>(step) * 2304, d_frnn_, w_.markov_w1, w_.joint_proj_w,
        w_.joint_proj_b, w_.hidden_out_w, w_.hidden_out_b, w_.target_lm_head_q8,
        d_cand_v_ + static_cast<std::size_t>(step - 1) * 512,
        d_cand_i_ + static_cast<std::size_t>(step - 1) * 512,
        w_.vocab_unpadded, w_.rank, softcap, use_q4);
  }
}

void DsparkEngine::Draft(hipStream_t s, DsparkSessionState& ss, int anchor_tok, int anchor_pos,
                         int n_draft, std::int32_t* out_ids) {
  if (n_draft <= 0 || n_draft > kMaxDraft || anchor_pos < 1)
    throw std::invalid_argument("dspark Draft invalid args");
  PrepareDraftCall(s, ss, anchor_tok, anchor_pos);
  DraftBody(s, n_draft);
  CheckHip(hipMemcpyAsync(out_ids, d_tok_dev_ + 1, static_cast<std::size_t>(n_draft) * sizeof(std::int32_t),
                          hipMemcpyDeviceToHost, s),
           "draft out copy");
  CheckHip(hipStreamSynchronize(s), "draft sync");
}

}  // namespace gufo::models::inkling2
