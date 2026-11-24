#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/hip/dspark_kernels.hpp"

namespace gufo::models::inkling2 {

struct DsparkSessionState {
  void* ctx_k[3]{};      // [cap][8][128] __half
  void* ctx_v[3]{};      // [cap][8][128] __half
  int kv_cap[3]{};       // swa layers: 2048 ring; global layer: max_context
  void* frnn_ring{};     // [max_context][2304] __half
  int frnn_cap = 0;
  std::size_t bytes = 0;

  ~DsparkSessionState();
  DsparkSessionState() = default;
  DsparkSessionState(const DsparkSessionState&) = delete;
  DsparkSessionState& operator=(const DsparkSessionState&) = delete;
};

class DsparkEngine {
public:
  static constexpr int kBlockSize = 8;
  static constexpr int kMaxDraft = 7;
  static constexpr int kBeamW = 4;
  static constexpr int kBeamPoolMax = 1 + kMaxDraft * kBeamW;
  static constexpr int kSwaRing = 2048;

  [[nodiscard]] static std::unique_ptr<DsparkEngine> Load(
      const std::string& gguf_path, const void* target_lm_head_q8, int vocab_unpadded,
      std::uint32_t max_context, std::string* error);

  ~DsparkEngine();

  [[nodiscard]] const std::array<int, 4>& target_visits() const { return target_visits_; }
  [[nodiscard]] std::size_t weight_bytes() const { return weight_bytes_; }
  [[nodiscard]] std::size_t session_bytes() const;
  [[nodiscard]] const std::string& fingerprint() const { return fingerprint_; }

  [[nodiscard]] std::unique_ptr<DsparkSessionState> NewSessionState() const;

  /// Append `n` consecutive tokens' 4-tap states into session DSpark KV and f_rnn starting at `pos0`.
  void UpdateContext(hipStream_t s, DsparkSessionState& ss, int pos0, int n,
                     const float* const taps[4], std::size_t scratch_cap_tokens,
                     int prompt_end_pos = -1, bool allow_lazy_swa = false);

  /// Draft `n_draft` (1..7) greedy tokens into `out_ids`. Caller must ensure `cur[0..2303]` of
  /// internal draft buffer (exposed via `cur_slot0_ptr()`) already holds rms(embed(anchor_tok)).
  float* cur_slot0_ptr() { return d_cur_; }
  std::int32_t* tok_dev_ptr() { return d_tok_dev_; }
  const dspark::BeamNode* beam_pool_dev_ptr() const { return d_beam_pool_; }
  /// Prepares runtime params & copies anchor token to device before launching `DraftBody`.
  void PrepareDraftCall(hipStream_t s, const DsparkSessionState& ss, int anchor_tok, int anchor_pos);
  /// Graph-capturable body (uses `d_params_` + `d_cur_[0..2303]` + `d_tok_dev_[0]`).
  void DraftBody(hipStream_t s, int n_draft);
  /// Graph-capturable W=4 beam tree draft body (`1 + n_draft * 4` BeamNodes written to `d_beam_pool_`).
  void DraftTreeBody(hipStream_t s, int n_draft, float softcap);
  /// Legacy/direct convenience entry (non-graph wrapper).
  void Draft(hipStream_t s, DsparkSessionState& ss, int anchor_tok, int anchor_pos, int n_draft,
             std::int32_t* out_ids);

private:
  DsparkEngine() = default;
  void EnsureCtxScratch(int n);

  dspark::ModelDeviceWeights w_{};
  std::array<int, 4> target_visits_{5, 23, 41, 48};
  std::uint32_t max_context_ = 0;
  std::size_t weight_bytes_ = 0;
  std::string fingerprint_;
  std::vector<void*> allocs_;

  // Context scratch (grows up to ubatch)
  int ctx_cap_ = 0;
  float* d_ctx_fused_[3]{};
  float* d_ctx_k_tmp_ = nullptr;
  float* d_ctx_v_tmp_ = nullptr;
  void* d_ctx_f16_ = nullptr;
  bool fast_ctx_ = true;

  // Fixed B=8 draft scratch
  float* d_cur_ = nullptr;
  float* d_h_ = nullptr;
  float* d_q_ = nullptr;
  float* d_k_ = nullptr;
  float* d_v_ = nullptr;
  float* d_ao_ = nullptr;
  float* d_mg_ = nullptr;
  float* d_mu_ = nullptr;
  float* d_frnn_ = nullptr;
  float* d_st_[2]{};
  float* d_lat_ = nullptr;
  float* d_corr_ = nullptr;
  float* d_cand_v_ = nullptr;
  std::int32_t* d_cand_i_ = nullptr;
  float* d_cand_tmp_v_ = nullptr;
  std::int32_t* d_cand_tmp_i_ = nullptr;
  std::int32_t* d_tok_dev_ = nullptr;  // [8] device token chain: [0]=anchor, [1..n_draft]=drafts
  dspark::DraftRuntimeParams* d_params_ = nullptr;
  dspark::DraftRuntimeParams h_params_{};
  std::int32_t h_anchor_{0};
  bool q4_head_{true};

  // Beam-tree (W=4) draft scratch
  dspark::BeamNode* d_beam_pool_ = nullptr;
  float* d_beam_st_[2]{};
  float* d_beam_tmp_st_ = nullptr;
  float* d_beam_lat_ = nullptr;
  float* d_beam_corr_ = nullptr;
  float* d_beam_logits_ = nullptr;
  std::int32_t* d_beam_act_node_[2]{};
  std::int32_t* d_beam_act_tok_[2]{};
  float* d_beam_act_lp_[2]{};
};

}  // namespace gufo::models::inkling2
