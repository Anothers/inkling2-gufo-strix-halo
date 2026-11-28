#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/hip/dflash2_kernels.hpp"

namespace gufo::models::inkling2 {

struct dflash2_session_state {
  void* ctx_k[dflash2::k_layers]{};  // [kv_cap][8][128] __half
  void* ctx_v[dflash2::k_layers]{};  // [kv_cap][8][128] __half
  int kv_cap = 0;
  int valid_from_pos = 0;
  std::size_t bytes = 0;

  ~dflash2_session_state();
  dflash2_session_state() = default;
  dflash2_session_state(const dflash2_session_state&) = delete;
  dflash2_session_state& operator=(const dflash2_session_state&) = delete;
};

struct dflash2_proposal {
  std::int32_t token = 0;
  float probability = 1.0f;
  std::array<std::uint32_t, dflash2::k_top_k> ids{};
  std::array<float, dflash2::k_top_k> probabilities{};
};

class Dflash2Engine {
public:
  static constexpr int k_block_size = 8;
  static constexpr int k_max_draft = 7;
  static constexpr int k_beam_w = dflash2::k_beam_w;
  static constexpr int k_beam_pool_max = dflash2::k_beam_pool_max;

  [[nodiscard]] static std::unique_ptr<Dflash2Engine> Load(
      const std::string& gguf_path, const void* target_token_embd, int target_token_embd_type,
      const float* target_token_embd_norm, float target_rms_eps, const void* target_lm_head_q8,
      int vocab_unpadded, std::uint32_t max_context, std::uint32_t ubatch, std::string* error);

  ~Dflash2Engine();

  [[nodiscard]] const std::array<int, 4>& target_visits() const { return target_visits_; }
  [[nodiscard]] std::size_t weight_bytes() const { return weight_bytes_; }
  [[nodiscard]] std::size_t session_bytes() const;
  [[nodiscard]] const std::string& fingerprint() const { return fingerprint_; }
  [[nodiscard]] int mask_token_id() const { return w_.mask_token_id; }

  [[nodiscard]] std::unique_ptr<dflash2_session_state> NewSessionState() const;

  void UpdateContext(hipStream_t stream, dflash2_session_state& ss, int pos0, int n_rows,
                     const float* const taps[4], int prompt_end_pos = -1,
                     bool allow_lazy_swa = false);

  float* cur_slot0_ptr() { return d_cur_; }
  std::int32_t* tok_dev_ptr() { return d_tok_dev_; }
  const float* prop_normed_dev_ptr() const { return d_prop_normed_; }
  const dflash2::dflash2_beam_node* beam_pool_dev_ptr() const { return d_beam_pool_; }

  void PrepareDraftCall(hipStream_t stream, const dflash2_session_state& ss, int anchor_tok,
                        int anchor_pos, int n_draft, float temperature = 0.0f,
                        std::span<const float> sample_uniforms = {},
                        float top_p = 1.0f, float min_p = 0.0f, float point_mass_thr = 0.72f);

  /// Graph-capturable 5-layer block forward + fused Top-16 head + 7-step selector DP.
  void DraftBody(hipStream_t stream, int n_draft, bool want_candidates = false);

  /// Graph-capturable 5-layer block forward + fused Top-16 head + W=4 parallel selector beam tree!
  void DraftTreeBody(hipStream_t stream, int beam_steps);

  void CopySampledProposals(hipStream_t stream, int n_draft,
                            std::vector<dflash2_proposal>& out_proposals) const;

private:
  Dflash2Engine() = default;
  void EnsureCtxScratch(int n_rows);
  int RunTrunkAndHead(hipStream_t stream, int n_draft);

  dflash2::model_device_weights w_{};
  std::array<int, 4> target_visits_{5, 23, 41, 48};
  std::uint32_t max_context_ = 0;
  int kv_ring_cap_ = 2560;
  std::size_t weight_bytes_ = 0;
  std::string fingerprint_;
  std::vector<void*> allocs_;

  // Context injection scratch
  int ctx_cap_ = 0;
  float* d_ctx_cat_ = nullptr;     // [ctx_cap, 9216]
  float* d_ctx_fused_ = nullptr;   // [ctx_cap, 2304]
  float* d_ctx_all_kv_ = nullptr;  // [ctx_cap, 10240]

  // Zero-LDS prequantized dual-plane activation scratch (<= 116 KB, stays hot in L2/MALL!)
  dflash2::prequant_scratch pq_{};

  // Fixed B=8 draft block scratch
  float* d_cur_ = nullptr;             // [8, 2304]
  float* d_normed_ = nullptr;          // [8, 2304]
  float* d_dyn_ = nullptr;             // [8, 576]
  float* d_conv_ = nullptr;            // [8, 2304]
  float* d_qkv_ = nullptr;             // [8, 6144]
  float* d_attn_out_ = nullptr;        // [8, 4096]
  float* d_proj_out_ = nullptr;        // [8, 2304]
  float* d_ffn_gate_ = nullptr;        // [8, 6912]
  float* d_prop_normed_ = nullptr;     // [7, 2304]
  float* d_sel_hidden_ = nullptr;      // [7, 256]
  float* d_partial_scores_ = nullptr;  // [7, 256 * 16]
  std::int32_t* d_partial_ids_ = nullptr;
  float* d_screen_scores_ = nullptr;   // [7, 1024]
  std::int32_t* d_screen_ids_ = nullptr;
  float* d_uniforms_ = nullptr;        // [8]
  std::int32_t* d_tok_dev_ = nullptr;  // [8]
  std::int32_t* d_cand_ids_ = nullptr; // [7, 16]
  float* d_cand_probs_ = nullptr;      // [7, 16]
  dflash2::dflash2_beam_node* d_beam_pool_ = nullptr;  // [29]

  dflash2::draft_runtime_params* d_params_ = nullptr;
  dflash2::draft_runtime_params h_params_{};
  std::int32_t h_anchor_ = 0;
  float h_uniforms_[8]{};
  bool use_q4_head_ = true;
  float tail_mult_ = 8.0f;
};

}  // namespace gufo::models::inkling2
