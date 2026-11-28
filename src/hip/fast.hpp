// Fast kernels for the Inkling 2 Mini forward pass (milestone M2): the validated lab kernels
// (ext/lab: GEMV, fused projections, router, SITU MoE, split-K attention, WMMA grouped GEMMs)
// integrated into the engine, plus the small fused per-visit ops. MIT.
// Weight formats with a fast path: Q8_0 (dense, experts) and NVFP4 (experts). The engine falls
// back to the simple kernels of kernels.hpp for every other type.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace gufo::models::inkling2::fast {

/// Device table entry of one visit slot of a session (KV cache and conv history). The engine
/// keeps one table on the device that is overwritten from the running session before every decode
/// step, so a captured graph does not depend on the session.
struct SlotEntry {
  void* k;
  void* v;
  float* conv;
  int cap;  // KV rows (position p lives in row p % cap)
  int pad;
};

enum Fmt : int { kFmtQ8 = 0, kFmtNvfp4 = 1 };

/// Kernel variant selectors for benchmarking (0 = default); see fast.hip.
void SetTune(int proj, int gu, int down);
/// Decode GEMVs quantise activations to int8 (per-16 scale); with `on` a second int8 plane carries
/// the rounding residual (KL 1.47e-3 instead of 1.65e-3 on the wiki test, about 4 % slower).
void SetActResidual(bool on);

// ------------------------------------------------------------------ decode GEMV family (T = 1)
struct ProjSpec {  // fused Q8_0 GEMV over up to 5 matrices of K = 2304
  const void* w[5];
  int m[5];
  int in[5];  // input vector index (0..ni-1)
  int n;
  // Optional extra matrices of 24..64 rows (F32 / F16 / BF16, ggml types) computed by the first blocks of the
  // same launch from the un-quantised inputs: y[b * tys + r] = W[r] . x[b][tin] (sink and dynamic-tap projections).
  int tn = 0;
  const void* tw[3];
  int ttype[3];
  int trows[3];
  int tin[3];
  float* ty[3];
  int tys[3];
};
/// y[yoff_i + r] for matrix i, x = [ni][2304]. Batched (M3): `nb` tokens share one read of the weights;
/// token b reads x + b * ldx and writes y + b * ldy (nb = 1: ldx, ldy unused).
void ProjMulti(hipStream_t s, const ProjSpec& p, const float* x, int ni, float* y, int nb = 1, int ldx = 0,
               int ldy = 0);
/// y[r] = (softcap > 0 ? softcap * tanh(. / softcap) : .) of W[r] . x, Q8_0 with K 2304 or 3072.
/// Batched: x = [nb][k] contiguous, y = [nb][m].
void GemvQ8(hipStream_t s, int k, const void* w, const float* x, float* y, int m, float softcap, int nb = 1);
/// F32 (or F16 when `half`) [128][2304] router: logits workspace [nb][128], counter [nb] (zero, self-resetting), ids / wts [nb][8],
/// x [nb][2304].
void Router(hipStream_t s, const void* w, const float* bias, const float* x, float* logit_ws,
            unsigned* counter, int* ids, float* wts, float rscale, int nb = 1, bool half = false);
/// Batched: x [nb][2304], ids [nb][8], a [nb * 8][ff]. One block row per (token, slot) pair.
void MoeGu(hipStream_t s, int fmt, const void* w, const float* escale, const float* x,
           const int* ids, float* a, int ff, float beta, float lb, int nb = 1);
/// Batched: a [nb][8][ff], ids / wts [nb][8], y [nb][d].
void MoeDown(hipStream_t s, int fmt, const void* w, const float* escale, const float* a,
             const int* ids, const float* wts, float* y, int d, int nb = 1);
/// Same maths with one block row per (token, expert) pair: yp [nb][8][d] weighted partial outputs that the next
/// ConvResid adds in slot order (ConvResidArgs::nsum = 8). Smaller blocks (one expert's activations to quantise).

void MoeDownE(hipStream_t s, int fmt, const void* w, const float* escale, const float* a, const int* ids,
              const float* wts, float* yp, int d, int nb = 1);

struct CoalGroup {
  int e;
  int cnt;
  int p_idx[4];
  float w[4];
};
void BuildMoeCoal(hipStream_t s, const int* ids, const float* wts, int n, CoalGroup* out);
void MoeGuCoal(hipStream_t s, int fmt, const void* w, const float* escale, const float* x,
               const CoalGroup* coal, float* a, int ff, float beta, float lb, int nb);
void MoeDownECoal(hipStream_t s, int fmt, const void* w, const float* escale, const float* a,
                  const CoalGroup* coal, float* yp, int d, int nb);
void MoeGuCoalV2(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                 const float* asc, const CoalGroup* coal, float* a, int ff, float beta, float lb, int nb);
void MoeDownECoalV2(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                    const float* asc, const CoalGroup* coal, float* yp, int d, int nb);

void QuantRows(hipStream_t s, int k, int fmt, const float* x, int n_rows, void* out_aq, float* out_asc);
void MoeGuPreq(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
               const float* asc, const int* ids, float* a, int ff, float beta, float lb, int nb);
void MoeDownEPreq(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                  const float* asc, const int* ids, const float* wts, float* yp, int d, int nb);

struct DupGroup {
  int e;
  int cnt;
  int p0, p1, p2, p3;
  float w0, w1, w2, w3;
};
void BuildMoeSplit(hipStream_t s, const int* ids, const float* wts, int n, int* solo, DupGroup* dup);
void MoeGuSolo(hipStream_t s, int fmt, const void* w, const float* escale, const float* x,
               const int* ids, const int* solo, float* a, int ff, float beta, float lb, int nb);
void MoeGuDup(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
              const float* asc, const DupGroup* dup, float* a, int ff, float beta, float lb, int nb);
void MoeDownESolo(hipStream_t s, int fmt, const void* w, const float* escale, const float* a,
                  const int* ids, const float* wts, const int* solo, float* yp, int d, int nb);
void MoeDownEDup(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                 const float* asc, const DupGroup* dup, float* yp, int d, int nb);
void ArgmaxRows(hipStream_t s, const float* logits, int n_rows, int V, float* tmp_v, int* tmp_i,
                int* out_ids);

struct CompactSampleSummary {
  static constexpr int kTopK = 256;
  float max_logit;
  float unseen_max;
  double total_exp_sum;
  float cand_val[kTopK];
  int cand_id[kTopK];
};

struct CompactSampleScratch {
  static constexpr int kParts = 128;
  float* part_top_v = nullptr;   // [max_rows * kParts * 4]
  int* part_top_i = nullptr;     // [max_rows * kParts * 4]
  float* part_unseen = nullptr;  // [max_rows * kParts]
  double* part_dsum = nullptr;   // [max_rows * kParts]
  CompactSampleSummary* d_out = nullptr;  // [max_rows]
};

void CompactSampleRows(hipStream_t s, const float* logits, int n_rows, int V,
                       const double* d_temps, const CompactSampleScratch& ws);

// ------------------------------------------------------------------ small fused ops
/// out = (x conv-history) conv; block != null: blk = cur, cur = conv; else cur = cur + conv.
struct ConvResidArgs {
  const float* x;      // [2304] projection output
  const float* w;      // [2304][4]
  const SlotEntry* slot;
  int conv_off;
  float scale;
  float* cur;
  float* blk;  // may be null
  int nsum = 0;  // > 1: x holds [nb][nsum][2304] partial rows that are added in slot order first
};
/// Batched (nb tokens): x, cur, blk are [nb][2304]; token b uses slot[b * 48].
void ConvResid(hipStream_t s, const ConvResidArgs& a, int nb = 1);

/// Sequential single-session ConvResid / KvPrep for `nb` consecutive tokens starting at pos0.
/// Writes per-token post-step history into `snap_base` ([nb][48][6656][3]) for partial-accept rollback.
void ConvResidSeq(hipStream_t s, const ConvResidArgs& a, int nb, float* snap_base, int snap_slot_idx);
void RestoreConvSnap(hipStream_t s, const SlotEntry* slots48, const float* snap_src);


/// Attention-residual mix: states (<= 8 vectors of 2304) RMS-normalised, softmax of
/// query . state / sqrt(2304), out[q] = sum_j p_j S_j / rms_j. One block per query row.
struct MixJob {
  const float* st[8];
  int n;
  const float* query;  // [nq][2304]
  float* out;          // [nq][2304]
  int nq;
  int ntok = 1;        // prefill: token count; every state pointer is then a [ntok][2304] matrix
  float* outq[4];      // optional per-query output matrices [ntok][2304] (else `out`)
  const float* nw[4];  // when non-null: out rows are additionally RMS-normalised with this weight
  int has_cr;          // nq == 1 only: apply `cr` (post-conv + residual of the previous op) first
  ConvResidArgs cr;
  int ostride = 0;     // token stride of `out` (0: nq * 2304); decode batches
  void* outq16[4] = {};  // optional FP16 mirror of outq[q] (prefill only)
};
void Mix(hipStream_t s, const MixJob& j, float eps);

/// Several RMS norms of 2304 rows in one launch.
struct NormJobs {
  const float* x[3];
  const float* w[3];  // may be null
  float* out[3];
  int n;
  int xs[3];  // token strides (decode batches)
  int os[3];
};
void Rms(hipStream_t s, const NormJobs& j, float eps, int nb = 1);

struct CtlJobs {  // loop controllers of up to 4 streams
  const float* x[4];
  const float* msg[4];
  const void* down[4];    // [64][4608]  F32, or F16 when `half`
  const void* gain[4];    // [2304][64]
  const void* forget[4];  // [2304][64]
  int half = 0;
  float* g64[4];
  float* out[4];
  int n;
  int xs[4], ms[4], gs[4], os[4];  // token strides of x, msg, g64, out (decode batches)
};
void CtlGate(hipStream_t s, const CtlJobs& j, float eps, int nb = 1);
void CtlApply(hipStream_t s, const CtlJobs& j, int nb = 1);

struct TinyJobs {  // y = W x for matrices with 32..64 rows of K = 2304, F32 / F16 / BF16
  const void* w[3];
  int type[3];  // ggml type
  const float* x[3];
  float* y[3];
  int rows[3];
  int n;
  int xs[3], ys[3];  // token strides (decode batches)
};
void Tiny(hipStream_t s, const TinyJobs& j, int nb = 1);

struct KvPrepArgs {
  const float* k;   // [1024] raw K projection
  const float* v;   // [1024]
  const float* dk;  // [8][4] dynamic taps or null
  const float* dv;
  const float* wk;  // [1024][4] static taps
  const float* wv;
  const SlotEntry* slot;
  int conv_off_k, conv_off_v;  // float offsets of the conv history inside the slot
  const int* pos;
  float scale, qk_thr, eps;
  int ld = 0, ldd = 0;  // token strides of k / v and of dk / dv (decode batches); slot advances 48 entries per token
};
void KvPrep(hipStream_t s, const KvPrepArgs& a, int nb = 1);
void KvPrepSeq(hipStream_t s, const KvPrepArgs& a, int nb, float* snap_base, int snap_slot_idx);

struct AttnArgs {
  const SlotEntry* slot;
  const int* pos;
  const float* q;       // [24][128] raw
  const float* r;       // [24][16] raw
  const float* qscale;  // [24][128]
  const float* rclip;   // [24][16]
  const void* bt;       // f16 [1024][16]
  const float* sink;    // [24]
  const float* gate;    // [24*128] or null
  float* out;           // [24][128]
  float* ws_o;
  float* ws_m;
  float* ws_l;
  int swa;
  int chunk, nsplit;
  float qk_thr, r_thr, tau_floor, tau_alpha;
  int ldp = 0;     // token stride of q / r / gate (decode batches); out is [nb][3072], sink [nb][24]
  int ws_tok = 0;  // token stride of ws_m / ws_l (floats); ws_o is ws_tok * 128
};
void AttnDecode(hipStream_t s, const AttnArgs& a, int nb = 1);
void AttnDecodeSeq(hipStream_t s, const AttnArgs& a, int nb);

struct TreeVerifyMeta {
  int pos[12];
  int depth[12];
  int anc3[12][3];        // [0]=parent, [1]=grandparent, [2]=great-grandparent (<0 => slot conv lag); GLOBAL node indices 0..nb-1
  int anc_by_dep[12][12]; // anc_by_dep[m][dep] = LOCAL slot offset (0..slice_k-1) of ancestor at depth `dep`
  int root_pos[12];       // per-node session root position pos0_b
  int local_slot[12];     // per-node local slot index inside its session (0..slice_k-1)
  int pos0;
};
struct WinCommitArgs {
  int n_acc;
  int pos0;
  int slot_base;          // global node offset of this session's root in the forest (0 for single-session)
  int win_nodes[12];      // GLOBAL node indices in [slot_base, slot_base + slice_k)
};
void KvPrepTree(hipStream_t s, const KvPrepArgs& a, int nb, const TreeVerifyMeta* meta,
                float* rec_base, int slot_idx);
void ConvResidTree(hipStream_t s, const ConvResidArgs& a, int nb, float* conv_in_ws,
                   const TreeVerifyMeta* meta, float* rec_base, int slot_idx);
void AttnDecodeTree(hipStream_t s, const AttnArgs& a, int nb, const TreeVerifyMeta* meta);
void CommitTreeWin(hipStream_t s, const SlotEntry* slots48, const float* rec_base,
                   const WinCommitArgs& w, float* const dst_taps[4], const float* const src_taps[4]);

/// Touches up to 6 byte ranges with plain loads (grid x 256 threads) so that the data is resident in the
/// memory-side cache (MALL) when the next GEMV streams it. `sink` is a scratch float (never changes).
struct PrefetchJob {
  const void* p[6];
  size_t bytes[6];
  int n;
};
void Prefetch(hipStream_t s, const PrefetchJob& j, float* sink, int blocks);

/// Counting sort of pair -> expert (P <= 4096): offsets [E+1], sorted pair ids.
void RouteBuild(hipStream_t s, const int* ids, int p, int e, int* off, int* sorted);


// ------------------------------------------------------------------ prefill (T > 1)
struct GemmItems {  // work-item list for a dense GEMM over T tokens (built on the host per ubatch)
  const int* nitems;
  const int* item_e;
  const int* item_start;
  const int* item_n;
  int max_items;
};
struct MoeWs {  // device scratch of the expert grouping (multi-tile BN=64/32/16)
  int *cnt, *goff, *fill;
  int *nitems, *item_e, *item_start, *item_n;
  int *nitems32, *item_e32, *item_start32, *item_n32;
  int *nitems16, *item_e16, *item_start16, *item_n16;
  int *postok, *pair;
  float* posw;
};
struct DenseProjJob {
  const void* w;
  float* out;
  int m;  // rows, multiple of 64
};
struct DenseMultiSpec {
  const void* w[5];
  float* out[5];
  int m[5];
  int cum_rgn[6];
  int n;
  int tot_rgn;
};
void CvtF16(hipStream_t s, const float* x, void* h, size_t n);
struct RmsF16Job {
  const float* x;
  int ldx;
  const float* w;
  float* out_f32;
  void* out_f16;
};
/// Exact 0-ULP multi-job RMSNorm (K = 2304) producing optional F32 and FP16 outputs in one pass.
void RmsNormExactF16(hipStream_t s, const RmsF16Job* jobs, int njobs, int T, float eps);
/// out[t][r] = W[r] . x[t] (Q8_0, K 2304 or 3072, m % 64 == 0); activations f16 [T][k].
void GemmDense(hipStream_t s, const void* w, int m, int k, const void* ah, float* out,
               const GemmItems& it);
/// Direct contiguous dense Q8_0 WMMA GEMM without host-built GemmItems (`n >= 1`, `m % 64 == 0`).
void GemmQ8Direct(hipStream_t s, const void* w, int m, int k, const void* ah, float* out, int n);
/// Fused multi-matrix Q8_0 WMMA GEMM sharing activation `ah[ntok][k]` (m_i % 64 == 0, n_jobs <= 5).
void GemmDenseMulti(hipStream_t s, const DenseProjJob* jobs, int njobs, int k, const void* ah, int ntok);
/// Exact 0-ULP Q8_0 matrix-vector product + softcap for n = 1 final prefill logits (`k <= 3072`).
void GemvQ8ExactSoftcap(hipStream_t s, const void* w, int m, int k, const float* x, float* out,
                        float softcap);
/// Groups the p = T*8 (token, slot) pairs by expert into work items of `tile` tokens.
int MoeTilePref();
void MoeRoute(hipStream_t s, const int* ids, const float* wts, int p, int tile, const MoeWs& ws);
void MoeGuPrefill(hipStream_t s, int fmt, int tile, const void* w, const float* escale, const void* ah,
                  void* act16, const MoeWs& ws, int max_items, float beta, float lb, int ff);
/// y[t] = sum of the 8 weighted expert outputs of token t, added in slot order (deterministic).
/// `pairs`: scratch of ntok * 8 * d floats.
void MoeDownPrefill(hipStream_t s, int fmt, int tile, const void* w, const float* escale,
                    const void* act16, float* y, float* pairs, int ntok, const MoeWs& ws, int max_items,
                    int d, bool sum_pairs = true, int prefix_cut = 0, int k_eff = 8);

struct PrefillAttn {
  int n, pos0, cap, swa;
  const float *k, *v;      // [n][1024] post-conv (or raw Kb/Vb when fuse_kv_conv == 1)
  const float *q, *r;      // [n][24][128], [n][24][16] raw
  const float *qscale, *rclip;
  void *kc, *vc;           // f16 caches
  void* qn;                // f16 [n][3072] scratch
  float* rn;               // f32 [n][384] scratch
  const void* bt;
  const float *sink, *gate;
  float* out;              // [n][24][128]
  float qk_thr, r_thr, eps, tau_floor, tau_alpha;
  // Optional fused ShortConv4 + state update + kv_write (0-ULP)
  const float *wk = nullptr, *wv = nullptr, *dk = nullptr, *dv = nullptr;
  float *cs_k = nullptr, *cs_v = nullptr;
  float conv_scale = 0.f;
  int fuse_kv_conv = 0;
  int is_last_ubatch = 0;
};

/// Controlled lossy prefill master switch (`INKLING2_LOSSY_PREFILL`, default true).
bool LossyPrefillEnabled();
/// kv_write (optionally fused with K/V ShortConv4) + Q/R prologue + WMMA flash attention.
void AttnPrefill(hipStream_t s, const PrefillAttn& a);
/// Fused post-attn ShortConv4 + state update + residual/block update (0-ULP, no AO buffer).
void PostConvResidPrefill(hipStream_t s, const float* x, float* state, const float* w,
                          float* cur, float* blk, int t_count, float scale);
/// Fused k_sum_pairs(ye) + FFN ShortConv4 + state update + residual add (0-ULP, no moe/AO buffers).
void SumPairsConvResidPrefill(hipStream_t s, const float* pairs, float* state, const float* w,
                              float* cur, int t_count, float scale,
                              int prefix_cut = 0, int k_eff = 8);


/// Prefill loop controller and router over T tokens (F32 weights, tiled SIMT).
struct CtlPJob {
  const float* x;    // [T][ldx]
  int ldx;
  const float* msg;  // [T][ldm]
  int ldm;
  const float* down;    // [64][4608]
  const float* gain;    // [2304][64]
  const float* forget;  // [2304][64]
  float* g64;           // [T][64] scratch
  float* out;           // [T][2304]
  const void* down_h = nullptr;    // optional __half [64][4608]
  const void* gain_h = nullptr;    // optional __half [2304][64]
  const void* forget_h = nullptr;  // optional __half [2304][64]
};
struct CtlPJobs {
  CtlPJob j[3];
  int n;
};
void CtlPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps);
void CtlGateOnlyPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps);
void CtlApplyOnePrefill(hipStream_t s, const CtlPJobs& jobs, int job_idx, int t);
/// logits[t][r] = W[r] . x[t] for the F32 [128][2304] router.
void RouterPrefill(hipStream_t s, const float* w, const float* x, float* logits, int t);
/// FP16 WMMA router logits [t][128] = ah[t][2304] * w_f16[128][2304]^T (lossy prefill fast path).
void RouterWmmaF16(hipStream_t s, const void* w_f16, const void* ah_f16, float* logits, int t);
/// Sigmoid, biased top-k and renormalisation of router logits [t][128] (wave per token).
void TopkPrefill(hipStream_t s, const float* logits, const float* bias, int* ids, float* wts, int t,
                 float rscale, int prefix_cut = 0, int k_eff = 8);
struct SkinnyJob {
  const float* x;
  int ldx;
  const float* w;
  int rows;
  float* out;
  int ldo;
};
/// out[t][r] = W[r] . x[t] (r < rows <= 64, K = 2304, W padded to 64 rows, F32).
void SkinnyPrefill(hipStream_t s, const float* x, int ldx, const float* w, int rows, float* out,
                   int ldo, int t);
void SkinnyPrefillMulti(hipStream_t s, const SkinnyJob* jobs, int njobs, int t);

}  // namespace gufo::models::inkling2::fast
