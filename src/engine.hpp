// Inkling 2 Mini forward pass on HIP (milestone M1: simple, correct, slow).
// Implements notes/B-forward-spec.md sections 2-3: 48 layer visits per token (24 physical
// layers, the core layers 6..17 applied three times), block attention residuals, loop message
// controllers, short convolutions, content-conditioned relative-bias attention with sinks,
// sigmoid-routed MoE and the softcapped LM head. F32 activations; weights stay in their file
// formats; KV is f16.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include <gufo/ext/gguf_reader.hpp>

#include "src/config.hpp"
#include "src/dspark.hpp"
#include "src/dflash2.hpp"
#include "src/hip/fast.hpp"
#include "src/weights.hpp"

namespace gufo::models::inkling2 {

class Engine;

/// HIP refuses (and invalidates) a graph capture when another thread issues a copy on the legacy
/// stream while it is open. Graph capture takes this gate exclusively; every device call made by
/// the cache or vision threads without the engine mutex takes it shared (`std::shared_lock` on this mutex).
/// Gufo's own cache-thread HIP calls (pinned host registration) cannot be gated; if one of them invalidates a
/// capture, the decode path falls back to eager execution for that context bucket and width (a failed capture is not retried).
std::shared_mutex& CaptureGate();
class SessionStateAccess;  // state_layout.hpp (M2 cache layer)

// ---- M2 hook (ext-p): session/cache layer <-> engine ------------------------------------------
/// Installed on a Session by the cache adapter. Called on the host, inside Forward, before an
/// ubatch writes rows [first, end) (absolute positions) of the session's state, so the cache can
/// preserve checkpoints that borrow them. Must not call Engine::Forward on the same session.
class SessionHooks {
public:
  virtual ~SessionHooks() = default;
  virtual void BeforeWrite(std::size_t first, std::size_t end) = 0;
};

/// Layered prefill request for one Forward call (M2): split the pass into `groups` groups of
/// visits of similar cost and call `yield` between them. The engine mutex is released and the
/// transient activations are spilled around `yield`, so it may run Forward on OTHER sessions.
struct PrefillYield {
  std::size_t groups = 1;
  std::function<void()> yield;
};
// ---- end M2 hook -------------------------------------------------------------------------------

// ---- M5 hook: image rows --------------------------------------------------------------------------
/// Input rows that replace the embedding (token_embd + token_embd_norm) of tokens [first, first+count)
/// of one Forward call: `device` points to [count][2304] floats on the device, used as they are (the
/// image projector's output is not normed). The ids at those positions are placeholders and only need
/// to be valid. Rows must stay valid until Forward returns.
struct InputRows {
  std::size_t first = 0;
  std::size_t count = 0;
  const float* device = nullptr;
};
// ---- end M5 hook -------------------------------------------------------------------------------

/// Per-sequence state: 48 visit slots of KV (8 global, 40 sliding-window rings) and 48 slots
/// of short-convolution history. Owned device memory.
class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] std::size_t position() const { return pos_; }
  /// Logits (vocab_text floats, soft-capped) of the last evaluated token; empty before any.
  [[nodiscard]] const std::vector<float>& logits() const { return logits_; }
  [[nodiscard]] std::size_t allocated_bytes() const { return bytes_; }
  [[nodiscard]] bool dspark_ready() const { return dspark != nullptr && dspark_synced_pos_ == pos_; }
  [[nodiscard]] bool dflash2_ready() const { return dflash2 != nullptr && dspark_synced_pos_ == pos_; }
  [[nodiscard]] bool speculative_ready() const { return (dspark != nullptr || dflash2 != nullptr) && dspark_synced_pos_ == pos_; }
  void ReanchorDflash2(std::size_t pos) {
    if (dflash2 != nullptr) {
      dflash2->valid_from_pos = static_cast<int>(pos);
      dspark_synced_pos_ = pos;
    }
  }
  [[nodiscard]] std::size_t dspark_synced_pos() const { return dspark_synced_pos_; }
  [[nodiscard]] std::int32_t last_argmax() const { return last_argmax_; }
  [[nodiscard]] std::size_t last_argmax_pos() const { return last_argmax_pos_; }
  void InvalidateDspark() { dspark_synced_pos_ = kInvalidDsparkPos; }
  void InvalidateArgmax() {
    last_argmax_ = -1;
    last_argmax_pos_ = kInvalidDsparkPos;
  }
  void SetPrefillTargetEnd(std::size_t end) { prefill_target_end_ = end; }
  [[nodiscard]] std::size_t prefill_target_end() const { return prefill_target_end_; }

private:
  friend class Engine;
  friend class SessionStateAccess;  // M2 hook: export/import of the per-visit state
  Session() = default;
  static constexpr std::size_t kInvalidDsparkPos = ~std::size_t{0};
  SessionHooks* hooks_ = nullptr;  // M2 hook
  std::size_t pos_ = 0;
  std::size_t dspark_synced_pos_ = 0;
  std::int32_t last_argmax_ = -1;
  std::size_t last_argmax_pos_ = kInvalidDsparkPos;
  std::size_t prefill_target_end_ = 0;
  std::size_t bytes_ = 0;
  std::vector<float> logits_;
  std::unique_ptr<DsparkSessionState> dspark;
  std::unique_ptr<dflash2_session_state> dflash2;
  struct Slot {
    void* k = nullptr;  // f16 [rows][1024]
    void* v = nullptr;
    float* conv = nullptr;  // [6656][3]
    bool global = false;
    std::size_t rows = 0;  // global: max_context; SWA: ring size
  };
  std::array<Slot, 48> slots_{};
  void* tbl_ = nullptr;  // device table of the 48 slots (fast::SlotEntry[48])
};

class Engine {
public:
  /// Binds and uploads the weights of `reader` (must stay alive as long as the Engine).
  [[nodiscard]] static std::unique_ptr<Engine> Create(
      std::shared_ptr<const core::GgufReader> reader, std::uint32_t max_context,
      std::string* error);
  ~Engine();

  [[nodiscard]] const Inkling2Config& config() const { return weights_.config; }
  [[nodiscard]] std::size_t weight_bytes() const { return weight_bytes_; }
  [[nodiscard]] std::size_t session_bytes() const;
  [[nodiscard]] std::uint32_t ubatch() const { return ubatch_; }
  [[nodiscard]] std::uint32_t max_context() const { return max_context_; }
  /// Rows of one sliding-window ring (window + ubatch); the cache layer (M2) sizes against it.
  [[nodiscard]] std::uint32_t ring_rows() const { return 1024 + ubatch_; }

  [[nodiscard]] bool AttachDspark(const std::string& gguf_path, std::string* error);
  [[nodiscard]] bool AttachDflash2(const std::string& gguf_path, std::string* error);
  [[nodiscard]] bool has_dspark() const { return dspark_ != nullptr; }
  [[nodiscard]] bool has_dflash2() const { return dflash2_ != nullptr; }
  [[nodiscard]] bool has_speculative() const { return dspark_ != nullptr || dflash2_ != nullptr; }
  [[nodiscard]] const DsparkEngine* dspark() const { return dspark_.get(); }
  [[nodiscard]] const Dflash2Engine* dflash2() const { return dflash2_.get(); }

  [[nodiscard]] std::unique_ptr<Session> NewSession();
  void Reset(Session& s);

  /// Receives the logits of `count` consecutive positions starting at `first` (index into the
  /// `tokens` span of the Forward call), `count x vocab_text` floats, soft-capped.
  using LogitsSink = std::function<void(std::size_t first, std::size_t count, const float* data)>;

  /// Evaluates `tokens` at the session position (ubatched). Afterwards `s.logits()` holds the
  /// last token's logits. With `sink`, the logits of every token are also delivered.
  /// Throws std::runtime_error on failure or when the context is exhausted.
  /// With `yield` (M2), groups >= 2 and a callback, the call yields between visit groups.
  /// With `rows` (M5), the listed token positions take the given input rows instead of an embedding.
  void Forward(Session& s, std::span<const std::int32_t> tokens, const LogitsSink& sink = {},
               const PrefillYield* yield = nullptr, std::span<const InputRows> rows = {});

  /// Waits for all queued device work (M2: the cache adapter copies state with hipMemcpy).
  void Synchronize();

  static constexpr std::size_t kMaxDecodeBatch = 4;
  static constexpr std::size_t kMaxVerify = 12;
  /// One decode step (one token each) for up to 4 distinct sessions under a single lock. The runner's
  /// `AdvanceBatch` calls it. M3: one graph launch reads the weights once for all tokens (GEMV -> small
  /// GEMM over the tokens, MoE per (token, expert) pair, attention per session); each session's
  /// `logits()` holds its result. `BeforeWrite` fires for every session. Falls back to running the
  /// sessions one after another when a layer has no fast kernels or INKLING2_NOBATCH is set.
  /// True when DecodeBatch can run several sessions as one step (otherwise it runs them one by one).
  [[nodiscard]] bool batch_capable() const;
  void DecodeBatch(std::span<Session* const> sessions, std::span<const std::int32_t> tokens);

  /// Generate `n_draft` (1..7) greedy draft tokens anchored on `anchor_tok` at `s.position() + 1`.
  void DraftTokens(Session& s, std::int32_t anchor_tok, int n_draft,
                   std::vector<std::int32_t>& out_ids);
  void DraftDflash2Greedy(Session& s, std::int32_t anchor_tok, int n_draft,
                          std::vector<std::int32_t>& out_ids);
  void DraftDflash2Sampled(Session& s, std::int32_t anchor_tok, int n_draft, float temperature,
                           std::span<const float> sample_uniforms,
                           std::vector<dflash2_proposal>& out_proposals,
                           float top_p = 1.0f, float min_p = 0.0f, float point_mass_thr = 0.72f);
  void DraftDflash2Tree(Session& s, std::int32_t anchor_tok, int beam_steps,
                        std::vector<dflash2::dflash2_beam_node>& out_pool);

  /// Generate a W=4 beam tree (`1 + beam_steps * 4` BeamNodes, node 0 = anchor) in `out_pool`.
  void DraftTree(Session& s, std::int32_t anchor_tok, int beam_steps,
                 std::vector<dspark::BeamNode>& out_pool);

  /// Evaluate `K` (1..kMaxVerify) consecutive candidate tokens of `s` starting at `s.position()`.
  /// Writes `K * vocab_text` soft-capped logits into `all_logits` without advancing `s.pos_`.
  /// Must be paired with `CommitVerified(s, accepted, ...)`.
  void VerifyBlock(Session& s, std::span<const std::int32_t> tokens,
                   std::vector<float>& all_logits);

  /// Fast greedy verification path: evaluates `K` tokens on device, runs two-stage GPU argmax over
  /// the `K` logit rows, and transfers only `K * 4` bytes to `out_argmax_ids` (0 MiB D2H).
  void VerifyBlockGreedy(Session& s, std::span<const std::int32_t> tokens,
                         std::vector<std::int32_t>& out_argmax_ids);

  /// Commit the first `accepted` (1..K) verified tokens, restoring ShortConv4 state if `accepted < K`.
  void CommitVerified(Session& s, std::size_t pos0, std::size_t accepted, std::size_t total_verified,
                      const float* accepted_logits);

  /// Fast greedy commit: restores short-conv snapshot if needed, copies ONLY the single winning
  /// logit row (`logits_d + (accepted - 1) * V`) to `s.logits_`, and caches `last_argmax_tok`.
  void CommitVerifiedFromDevice(Session& s, std::size_t pos0, std::size_t accepted,
                                std::size_t total_verified, std::int32_t last_argmax_tok);

  /// Tree verification greedy entry: evaluates `tokens.size()` (<= kMaxVerify) tree nodes where
  /// node 0 is root at `s.position()` (parent=-1), `parents[i]` in `[0..i-1]` for i>0.
  void VerifyTreeGreedy(Session& s, std::span<const std::int32_t> tokens,
                        std::span<const int> parents, std::vector<std::int32_t>& out_argmax_ids);

  void VerifySeqSampled(Session& s, std::span<const std::int32_t> tokens, double temperature,
                        std::vector<fast::CompactSampleSummary>& out_rows);

  void VerifyTreeSampled(Session& s, std::span<const std::int32_t> tokens,
                         std::span<const int> parents, double temperature,
                         std::vector<fast::CompactSampleSummary>& out_rows);

  /// On-demand single-row fallback D2H fetch (`slot_idx` in `[0, kMaxVerify)`) from the last verify pass.
  void FetchVerifiedLogitRow(int slot_idx, std::vector<float>& out_row);

  /// Commit the winning path `win_nodes` (`[0]=0`, increasing depths) after VerifyTreeGreedy.
  void CommitTreeVerifiedFromDevice(Session& s, std::size_t pos0, std::span<const int> win_nodes,
                                    std::int32_t last_argmax_tok);

  struct ForestSlice {
    Session* session = nullptr;
    std::span<const std::int32_t> tokens;  // local nodes 0..k_b-1 (node 0 = root at session->position())
    std::span<const int> parents;          // local parent indices: parents[0] == -1, parents[l] in [0..l-1]
  };
  struct ForestCommit {
    Session* session = nullptr;
    std::size_t pos0 = 0;
    int slot_base = 0;                     // global node offset of this session's root in the forest
    std::span<const int> win_nodes;        // GLOBAL node indices [slot_base, ...], win_nodes[0] == slot_base
    std::int32_t last_argmax_tok = -1;     // cached GPU argmax for next step (-1 if unavailable/sampled)
    const float* host_logits = nullptr;    // if non-null, copy winning logits from host instead of D2H
  };

  /// Verify a multi-session forest (total nodes 1..kMaxVerify across 1..kMaxDecodeBatch distinct sessions)
  /// in ONE single weight pass. Always populates `out_argmax_ids` (size = total_nodes).
  /// When `want_logits` is true, also copies all `total_nodes * vocab_text` logits into `*out_logits`.
  void VerifyForest(std::span<const ForestSlice> slices, bool want_logits,
                    std::vector<std::int32_t>& out_argmax_ids,
                    std::vector<float>* out_logits = nullptr,
                    std::span<const double> row_temperatures = {},
                    std::vector<fast::CompactSampleSummary>* out_compact_rows = nullptr);

  /// Commit all sessions in a verified forest with a single GPU stream sync.
  void CommitForest(std::span<const ForestCommit> commits);

  /// Optional per-visit hidden-state tap for bisecting against llama.cpp: called with the
  /// visit index (0..47), a label ("l_out" or "ffn_inp") and the first token's [2304] row.
  using Tap = std::function<void(int visit, const char* what, const std::vector<float>& row)>;
  void SetTap(Tap tap) { tap_ = std::move(tap); }

private:
  Engine() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Inkling2Weights weights_;
  std::shared_ptr<const core::GgufReader> reader_;
  std::unique_ptr<DsparkEngine> dspark_;
  std::unique_ptr<Dflash2Engine> dflash2_;
  std::size_t weight_bytes_ = 0;
  std::uint32_t max_context_ = 0;
  std::uint32_t ubatch_ = 2048;  // INKLING2_UBATCH overrides (256..4096, multiple of 16)
  Tap tap_;
  std::mutex mutex_;
};

}  // namespace gufo::models::inkling2
