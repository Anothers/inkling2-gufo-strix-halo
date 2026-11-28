#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace gufo::models::inkling2::dflash2 {

constexpr int k_dim = 2304;
constexpr int k_q_heads = 32;
constexpr int k_kv_heads = 8;
constexpr int k_head_dim = 128;
constexpr int k_q_dim = 4096;
constexpr int k_kv_dim = 1024;
constexpr int k_qkv_dim = 6144;
constexpr int k_ff_dim = 6912;
constexpr int k_layers = 5;
constexpr int k_conv_kernel = 2;
constexpr int k_conv_group = 16;
constexpr int k_conv_groups = k_dim / k_conv_group;  // 144
constexpr int k_dyn_dim = 2 * k_conv_kernel * k_conv_groups;  // 576
constexpr int k_rank = 256;
constexpr int k_top_k = 16;
constexpr int k_max_block = 8;
constexpr int k_max_draft = 7;
constexpr int k_head_blocks = 256;
constexpr int k_q4_cand = 1024;
constexpr int k_beam_w = 4;
constexpr int k_beam_pool_max = 1 + k_max_draft * k_beam_w;
constexpr int k_max_preq_nu = 9216 / 32;  // 288 blocks max (covers K=2304, 4096, 6912, 9216)

struct dflash2_beam_node {
  std::int32_t parent;
  std::int32_t tok;
  float lp;
  float cum_lp;
};

struct prequant_scratch {
  void* aq_hi = nullptr;   // [max_rows * k_max_preq_nu * 32B]
  void* aq_lo = nullptr;   // [max_rows * k_max_preq_nu * 32B]
  float* asc = nullptr;    // [max_rows * k_max_preq_nu]
};

struct layer_device_weights {
  const float* attn_norm = nullptr;       // [2304]
  const float* attn_conv_base = nullptr;  // [2, 2, 2304]
  const void* attn_conv_proj = nullptr;   // Q8_0 [576, 2304]
  const void* qkv_proj = nullptr;         // Q8_0 [6144, 2304]
  const float* q_norm = nullptr;          // [128]
  const float* k_norm = nullptr;          // [128]
  const void* o_proj = nullptr;           // Q8_0 [2304, 4096]
  const float* ffn_norm = nullptr;        // [2304]
  const float* ffn_conv_base = nullptr;   // [2, 2, 2304]
  const void* ffn_conv_proj = nullptr;    // Q8_0 [576, 2304]
  const void* gate_proj = nullptr;        // Q8_0 [6912, 2304]
  const void* up_proj = nullptr;          // Q8_0 [6912, 2304]
  const void* down_proj = nullptr;        // Q8_0 [2304, 6912]
};

struct model_device_weights {
  const void* fc_proj = nullptr;             // Q8_0 [2304, 9216]
  const float* fc_norm = nullptr;            // [2304]
  const void* all_ctx_kv_proj = nullptr;     // Q8_0 [10240, 2304]
  const float* all_ctx_k_norm = nullptr;     // [5 * 128]
  layer_device_weights layers[k_layers]{};
  const float* output_norm = nullptr;        // [2304]
  const void* selector_hidden = nullptr;     // Q8_0 [256, 2304]
  const void* pred_codebook_bf16 = nullptr;  // BF16 [vocab_padded, 256]
  const void* succ_codebook_bf16 = nullptr;  // BF16 [vocab_padded, 256]
  const void* target_lm_head_q8 = nullptr;   // Q8_0 [vocab_padded, 2304]
  void* target_lm_head_q4 = nullptr;         // Optional Q4_0 shadow [vocab_unpadded, 2304]
  const float* mask_embd_normed = nullptr;   // Precomputed [2304]

  int vocab_unpadded = 200064;
  int mask_token_id = 200056;
  int swa_win = 2048;
  float rms_eps = 1e-6f;
  float rope_theta = 10000.0f;
  float post_softcap = 30.0f;
};

struct draft_runtime_params {
  std::int32_t anchor_pos = 0;
  std::int32_t kv_cap = 2048;
  std::int32_t n_draft = 7;
  std::int32_t sampled = 0;
  std::int32_t valid_from_pos = 0;
  const void* ctx_k[k_layers]{};
  const void* ctx_v[k_layers]{};
  float temperature = 0.0f;
  float post_softcap = 30.0f;
  float tail_mult = 8.0f;
  float top_p = 1.0f;
  float min_p = 0.0f;
  float point_mass_thr = 0.72f;
};

void cat_target_taps(hipStream_t stream, const float* const taps[4], int row_offset, int n_rows,
                     float* out_cat);

void rms_norm_rows(hipStream_t stream, const float* x, const float* w, float* y, int n_rows,
                   float eps);

void prequant_act_dual(hipStream_t stream, const float* x, int k, int n_rows,
                       const prequant_scratch& pq);

void gemm_q8_preq_dual(hipStream_t stream, int m, int k, const void* w_q8,
                       const prequant_scratch& pq, float* y, int n_rows);

void gemm_q8_fp32(hipStream_t stream, int m, int k, const void* w_q8, const float* x, float* y,
                  int n_rows, const prequant_scratch* pq = nullptr);

void gate_up_swiglu_q8_fp32(hipStream_t stream, int m, int k, const void* w_gate_q8,
                            const void* w_up_q8, const float* x, float* y, int n_rows,
                            const prequant_scratch* pq = nullptr);

void write_all_layers_ctx_kv(hipStream_t stream, const float* all_kv_in,
                             const float* all_k_norm_w, int pos0, int n_rows, int kv_cap,
                             void* const ctx_k_f16[k_layers], void* const ctx_v_f16[k_layers],
                             float eps, float rope_theta);

void init_draft_block(hipStream_t stream, const float* mask_embd_normed, float* cur_block,
                      int block_count);

void grouped_dynamic_conv(hipStream_t stream, const float* input, const float* dyn_coeff,
                          const float* base_kernel, float* output, const float* residual_add,
                          int block_count, int side);

void grouped_dynamic_conv_resid_rmsnorm(hipStream_t stream, const float* input,
                                        const float* dyn_coeff, const float* base_kernel,
                                        float* cur_inout, const float* next_norm_w,
                                        float* next_norm_out, int block_count, float eps,
                                        bool norm_skip_slot0 = false);

void qk_norm_rope_block(hipStream_t stream, float* qkv_buf, const float* q_norm_w,
                        const float* k_norm_w, const draft_runtime_params* params, int block_count,
                        float eps, float rope_theta);

void noncausal_swa_block_attn(hipStream_t stream, const float* qkv_buf,
                              const draft_runtime_params* params, int layer_idx, int swa_win,
                              int block_count, float* attn_out);

void convert_lm_head_q8_to_q4(hipStream_t stream, const void* lm_head_q8, void* lm_head_q4,
                              int vocab_rows);

void head_q8_top16(hipStream_t stream, const void* lm_head_q8, const float* prop_normed,
                   int n_draft, int vocab_unpadded, float* partial_scores,
                   std::int32_t* partial_ids);

void head_q4_screen_and_rescore_top16(hipStream_t stream, const void* lm_head_q4,
                                      const void* lm_head_q8, const float* prop_normed,
                                      int n_draft, int vocab_unpadded, float* screen_scores,
                                      std::int32_t* screen_ids, float* partial_scores,
                                      std::int32_t* partial_ids);

void selector_chain_pick(hipStream_t stream, const float* partial_scores,
                         const std::int32_t* partial_ids, int partial_blocks,
                         const float* sel_hidden, const void* pred_codebook_bf16,
                         const void* succ_codebook_bf16, const draft_runtime_params* params,
                         const float* uniforms_dev, std::int32_t* tok_chain_dev,
                         std::int32_t* out_cand_ids_dev, float* out_cand_probs_dev, int n_draft);

void selector_beam_tree(hipStream_t stream, const float* partial_scores,
                        const std::int32_t* partial_ids, int partial_blocks,
                        const float* sel_hidden, const void* pred_codebook_bf16,
                        const void* succ_codebook_bf16, const draft_runtime_params* params,
                        std::int32_t* tok_chain_dev, dflash2_beam_node* out_beam_pool_dev,
                        int n_draft);

}  // namespace gufo::models::inkling2::dflash2
