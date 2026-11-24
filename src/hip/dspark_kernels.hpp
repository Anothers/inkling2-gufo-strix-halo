#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace gufo::models::inkling2::dspark {

struct LayerDeviceWeights {
  const float* dflare_norm = nullptr;      // [2304] F32
  const float* input_norm = nullptr;       // [2304] F32
  const float* post_attn_norm = nullptr;   // [2304] F32
  const float* q_norm = nullptr;           // [128] F32
  const float* k_norm = nullptr;           // [128] F32
  const float* k_ctx_norm = nullptr;       // [128] F32
  const void* q_proj = nullptr;            // Q8_0 [3072, 2304]
  const void* k_proj = nullptr;            // Q8_0 [1024, 2304]
  const void* v_proj = nullptr;            // Q8_0 [1024, 2304]
  const void* o_proj = nullptr;            // Q8_0 [2304, 3072]
  const void* k_proj_ctx = nullptr;        // Q8_0 [1024, 2304]
  const void* v_proj_ctx = nullptr;        // Q8_0 [1024, 2304]
  const void* gate_proj = nullptr;         // Q8_0 [9216, 2304]
  const void* up_proj = nullptr;           // Q8_0 [9216, 2304]
  const void* down_proj = nullptr;         // Q8_0 [2304, 9216]
  bool is_swa = true;
};

struct ModelDeviceWeights {
  LayerDeviceWeights layers[3]{};
  const float* fuse_weight = nullptr;        // [4, 4] F32
  const float* mask_embd = nullptr;          // [2304] F32
  const float* output_norm = nullptr;        // [2304] F32
  const float* markov_dflare_norm = nullptr; // [2304] F32
  const void* markov_w1 = nullptr;           // BF16 [201024, 256]
  const void* joint_proj_w = nullptr;        // BF16 [768, 5120]
  const float* joint_proj_b = nullptr;       // [768] F32
  const void* hidden_out_w = nullptr;        // BF16 [2304, 256]
  const float* hidden_out_b = nullptr;       // [2304] F32

  // Borrowed from target Inkling 2 Mini engine
  const void* target_embed = nullptr;
  int target_embed_type = 0;
  const float* target_embed_norm = nullptr;
  const void* target_lm_head_q8 = nullptr;   // Q8_0 [>=vocab_unpadded, 2304]
  const void* target_lm_head_q4 = nullptr;   // Optional packed Q4_0 shadow [vocab_unpadded, 2304]

  int hidden = 2304;
  int inter = 9216;
  int n_head = 24;
  int n_kv = 8;
  int head_dim = 128;
  int rank = 256;
  int swa_win = 1024;
  int vocab_unpadded = 200058;
  float rms_eps = 1e-6f;
  float rope_theta = 1000000.0f;
};

/// Dynamic per-call/per-session device arguments read directly by captured Draft HIP Graph kernels.
struct DraftRuntimeParams {
  int32_t anchor_pos;
  int32_t frnn_cap;
  int32_t kv_cap[3];
  int32_t pad0;
  const void* frnn_ring;
  const void* ctx_k[3];
  const void* ctx_v[3];
};

void FuseTaps(hipStream_t s, const float* fuse_weight, const float* const dflare_norms[4],
              const float* const taps[4], int n, int pos0, int frnn_cap, float* out_ctx[3],
              void* frnn_ring, float eps, bool global_only = false);

void GemmQ8(hipStream_t s, int m, int k, const void* w_q8, const float* x, float* y, int n);

/// Fused Q+K+V Q8_0 matmul for B=8, K=2304 reading input `x[8][2304]` once.
void GemmQkvQ8(hipStream_t s, const void* wq, const void* wk, const void* wv,
               const float* x, float* yq, float* yk, float* yv, int B);

/// Fused Gate+Up Q8_0 matmul + SwiGLU for B=8, K=2304, FF=9216.
void GateUpSwiGluQ8(hipStream_t s, const void* w_gate, const void* w_up,
                    const float* x, float* out_mg, int FF, int B);

void WriteCtxKv(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w,
                int pos0, int n, int kv_cap, void* k_dst_f16, void* v_dst_f16, float eps,
                float rope_theta);

void DraftInitState(hipStream_t s, const float* mask_embd, const DraftRuntimeParams* params,
                    float* cur, float* ctx_frnn, float* markov_state, int B, int rank);

void DraftRmsNorm(hipStream_t s, const float* x, const float* w, float* y, int rows, float eps);

void DraftQkNormRope(hipStream_t s, float* q, float* k, const float* q_norm_w,
                     const float* k_norm_w, const DraftRuntimeParams* params, int B, float eps,
                     float rope_theta);

void DraftBlockAttn(hipStream_t s, const float* q, const DraftRuntimeParams* params, int layer_idx,
                    const float* drf_k, const float* drf_v, int swa_win, int B, float* out);

void DraftSwiGLU(hipStream_t s, float* mg, const float* mu, int n);
void DraftAdd(hipStream_t s, float* y, const float* dx, int n);

/// Convert Q8_0 `target_lm_head_q8` [V, 2304] into packed Q4_0 shadow [V, 72*18 B] on GPU.
void ConvertLmHeadQ8ToQ4(hipStream_t s, const void* lm_head_q8, void* lm_head_q4, int vocab);

void ScreenLmHeadQ8(hipStream_t s, const void* lm_head_q8, const float* cur_steps, int n_draft,
                    int vocab_unpadded, float* cand_v, int32_t* cand_i);

void ScreenLmHeadQ4(hipStream_t s, const void* lm_head_q4, const float* cur_steps, int n_draft,
                    int vocab_unpadded, float* cand_v, int32_t* cand_i);

/// If `rescore_full` is true (Q4 head screen path), evaluates exact `(cur_step + corr) · lm_head_q8[vid]`.
/// Otherwise evaluates `cand_v[c] + corr · lm_head_q8[vid]`. Multi-block (32x256) + 1-block reduce.
void MarkovStepAndPick(hipStream_t s, const int32_t* prev_tok_dev, float* state_in,
                       float* state_out, float* latent_ws, float* corr_ws,
                       const float* cur_step, const float* ctx_frnn,
                       const void* markov_w1_bf16, const void* joint_proj_w_bf16,
                       const float* joint_proj_b, const void* hidden_out_w_bf16,
                       const float* hidden_out_b, const void* lm_head_q8,
                       const float* cand_v, const int32_t* cand_i,
                       float* cand_tmp_v, int32_t* cand_tmp_i,
                       int32_t* out_tok_dev, int D, int rank, bool rescore_full);


struct BeamNode {
  int32_t tok;
  int32_t parent;
  int32_t depth;
  float cum_lp;
};

void BeamInit(hipStream_t s, const int32_t* anchor_tok_dev, BeamNode* pool, int32_t* act_node,
              int32_t* act_tok, float* act_lp);

void BeamMarkovStep(hipStream_t s, int step, int w_in, const int32_t* act_node_in,
                    const int32_t* act_tok_in, const float* act_lp_in, const float* state_in,
                    float* tmp_state, float* beam_lat, float* beam_corr, float* beam_logits,
                    float* state_out, BeamNode* pool, int32_t* act_node_out,
                    int32_t* act_tok_out, float* act_lp_out, const float* cur_step,
                    const float* ctx_frnn, const void* markov_w1_bf16,
                    const void* joint_proj_w_bf16, const float* joint_proj_b,
                    const void* hidden_out_w_bf16, const float* hidden_out_b,
                    const void* lm_head_q8, const float* cand_v, const int32_t* cand_i,
                    int vocab_unpadded, int rank, float softcap, bool rescore_full);

}  // namespace gufo::models::inkling2::dspark
