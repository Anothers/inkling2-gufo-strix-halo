// Gufo text runner for Inkling 2 Mini: component cache (cache_adapter.*, state_layout.*) with prefix
// reuse, RAM and disk cache, --sessions N with per-session memory claims, layered prefill, batched
// decode across sessions (docs/dev/M2-cache.md, docs/dev/M3-decode.md). Speculative decoding is not
// implemented and is refused at load time.
//
// M5 (docs/dev/M5-vision.md): image input. The mmproj (--mmproj) is encoded by VisionEncoder; the prompt
// carries <|content_image|>, one placeholder token per image row, <|end_message|>, and Prefill injects the
// rows in place of the placeholders' embeddings (Engine::Forward InputRows). The cache identity carries
// the content hash of every image.
#include "src/runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <cmath>
#include <vector>
#include <array>

#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/transfer_pool.hpp>

#include "src/cache_adapter.hpp"
#include "src/core/image.hpp"
#include "src/engine.hpp"
#include "src/vision/vision_encoder.hpp"
#include "text/gguf_meta.hpp"
#include "text/gufo_adapter.hpp"

namespace gufo::models::inkling2 {
namespace {

namespace g = ::gufo::ext;
namespace ga = ::inkling2::text::gufo_adapter;

constexpr std::string_view kStateAbi = "inkling2-hip-m2-v1";
/// Layer groups one pass may be split into (48 visits; the host caps it by pass length).
constexpr std::size_t kMaxLayerGroups = 16;
constexpr std::string_view kModelId = "inkling-2-mini";

struct Inkling2PromptContext;

class Inkling2State final : public g::TextRunnerState {
public:
  Inkling2State(Inkling2Slot& slot, cache::Adapter& adapter)
      : slot_(&slot), session_(&slot.session()), adapter_(&adapter), block(slot.block) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  [[nodiscard]] Session& session() const { return *session_; }
  /// Where the generated text stands inside the model's block structure (see Piece()). Lives in
  /// the slot: it is part of a checkpoint's metadata.
  Block& block;
  /// The request turned reasoning off: no thinking block may open (see SelectNext). Set per request
  /// by SetPromptContext; not part of a checkpoint.
  bool reasoning_off{false};
  /// Reasoning off and a call is required: after a header the model writes one declared function
  /// name, then the invoke token (see SelectNext). Token ids of each declared name, as the template
  /// writes it, and the name tokens written since the last header.
  bool call_required{false};
  std::vector<std::vector<g::TextRunnerToken>> call_names;
  std::vector<g::TextRunnerToken> call_prefix;
  /// Reasoning off and no tools: the first answer block is the whole reply. After its <|end_message|> the model
  /// may open another block (observed: a thinking block, which SelectNext forbids, so it would write the answer
  /// a second time); the turn ends there instead. `answer_done` is set by Advance, per request.
  bool answer_only{false};
  bool answer_done{false};
  std::optional<std::size_t> reasoning_budget_tokens;
  std::size_t reasoning_tokens_used{0};
  bool reasoning_budget_done{false};
  bool reasoning_last_partial_utf8{false};
  static constexpr std::size_t kSuffixHashBuckets = 4096;
  static constexpr std::size_t kMaxHistoryKeep = 32768;
  std::vector<std::int32_t> history_tokens;
  std::array<int, kSuffixHashBuckets> suffix_head{};
  std::vector<int> suffix_prev;
  int suffix_cool_rem{0};
  const sampling::TokenConstraint* tracked_constraint{nullptr};
  sampling::JsonConstraint::State shadow_cstate;
  std::size_t shadow_cstate_pos{0};
  double ewma_acc{1.65};
  double ewma_trials{3.0};
  int ar_probe_rem{0};
  int ar_probe_interval{8};
  bool ar_probe_next{false};
  int consec_reject{0};
  int cool_rem{0};

  static std::size_t Hash2Gram(std::int32_t a, std::int32_t b) noexcept {
    const std::uint64_t u = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) * 0x9E3779B185EBCA87ULL) ^
                            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL);
    return static_cast<std::size_t>((u >> 52) & (kSuffixHashBuckets - 1));
  }
  void RebuildSuffixIndex() {
    suffix_head.fill(-1);
    const int n = static_cast<int>(history_tokens.size());
    suffix_prev.assign(static_cast<std::size_t>(n), -1);
    for (int i = 1; i < n; ++i) {
      const std::size_t h = Hash2Gram(history_tokens[static_cast<std::size_t>(i - 1)],
                                      history_tokens[static_cast<std::size_t>(i)]);
      suffix_prev[static_cast<std::size_t>(i)] = suffix_head[h];
      suffix_head[h] = i;
    }
  }
  void PushHistoryToken(std::int32_t tok) {
    if (history_tokens.size() >= kMaxHistoryKeep) {
      history_tokens.erase(history_tokens.begin(), history_tokens.begin() + (kMaxHistoryKeep / 2));
      history_tokens.push_back(tok);
      RebuildSuffixIndex();
      return;
    }
    const int idx = static_cast<int>(history_tokens.size());
    history_tokens.push_back(tok);
    suffix_prev.push_back(-1);
    if (idx >= 1) {
      const std::size_t h = Hash2Gram(history_tokens[static_cast<std::size_t>(idx - 1)], tok);
      suffix_prev[static_cast<std::size_t>(idx)] = suffix_head[h];
      suffix_head[h] = idx;
    }
  }
  /// The request's images (set by SetPromptContext; null for a text-only prompt).
  std::shared_ptr<const Inkling2PromptContext> prompt;
  [[nodiscard]] g::TextRunnerMeasuredResources MeasuredResources() const noexcept override {
    return {.per_request_state_bytes = session_->allocated_bytes(), .temporary_scratch_bytes = 0};
  }

private:
  Inkling2Slot* slot_;
  Session* session_;
  cache::Adapter* adapter_;
};

Inkling2State& Require(g::TextRunnerState& s) {
  auto* p = dynamic_cast<Inkling2State*>(&s);
  if (p == nullptr) throw std::logic_error("text runner state is not Inkling 2 Mini");
  return *p;
}
const Inkling2State& Require(const g::TextRunnerState& s) {
  const auto* p = dynamic_cast<const Inkling2State*>(&s);
  if (p == nullptr) throw std::logic_error("text runner state is not Inkling 2 Mini");
  return *p;
}

/// One image of a request: its decoded pixels and, once a prefill needs them, its encoder rows.
struct ImageEntry {
  vision::ImageU8 pixels;
  std::size_t first = 0;  // prompt index of the first placeholder token
  std::size_t count = 0;  // rows = placeholder tokens
  std::array<std::uint8_t, 32> digest{};  // SHA-256 of the decoded RGB pixels and size
  // Filled by Inkling2Runner::EnsureRows (under `mutex`): device [count][2304] floats.
  std::mutex mutex;
  float* rows = nullptr;
  double encode_ms = 0;
  ImageEntry() = default;
  ImageEntry(const ImageEntry&) = delete;
  ~ImageEntry() {
    if (rows != nullptr) {
      // Same gate as the other device calls made outside the engine mutex: no graph capture may be open.
      const std::shared_lock<std::shared_mutex> gate(CaptureGate());
      (void)hipFree(rows);
    }
  }
};

/// What a request tells the runner beyond its tokens (SetPromptContext).
struct Inkling2PromptContext final : g::TextPromptContext {
  bool reasoning_off{false};
  bool call_required{false};
  bool answer_only{false};
  std::optional<std::size_t> reasoning_budget_tokens;
  std::vector<std::vector<g::TextRunnerToken>> call_names;
  std::vector<std::unique_ptr<ImageEntry>> images;
};

std::vector<std::int32_t> ToIds(std::span<const g::TextRunnerToken> t) {
  return {t.begin(), t.end()};
}

class Inkling2Runner final : public g::HipTextModelRunner {
public:
  Inkling2Runner(std::shared_ptr<Engine> engine, std::unique_ptr<::inkling2::text::Tokenizer> tok,
                 std::uint32_t max_context, cache::Identity identity, bool durable,
                 std::unique_ptr<vision::VisionEncoder> vision = nullptr, std::string vision_identity = {},
                 std::uint32_t max_draft_tokens = 5)
      : engine_(std::move(engine)),
        tok_(std::move(tok)),
        max_context_(max_context),
        identity_(std::move(identity)),
        durable_(durable),
        vision_(std::move(vision)),
        vision_identity_(std::move(vision_identity)),
        max_draft_tokens_(std::clamp<std::uint32_t>(max_draft_tokens, 1u, static_cast<std::uint32_t>(Engine::kMaxVerify - 1))) {
    namespace d = ::inkling2::text::dialect;
    const auto id = [&](std::string_view spelling) {
      const auto t = tok_->FindSpecial(spelling);
      return t ? static_cast<g::TextRunnerToken>(*t) : g::TextRunnerToken{0xFFFFFFFFu};
    };
    t_header_ = id(d::kHeader);
    t_text_ = id(d::kContentText);
    t_thinking_ = id(d::kThinking);
    t_end_message_ = id(d::kEndMessage);
    t_invoke_ = id(d::kInvokeJson);
    const std::size_t vocab_n = tok_->VocabSize();
    partial_utf8_.assign(vocab_n, false);
    for (std::size_t tid = 0; tid < vocab_n; ++tid) {
      const std::string_view text = tok_->TokenBytes(static_cast<::inkling2::text::TokenId>(tid));
      bool complete = text.empty();
      for (std::size_t i = 1; i <= std::min<std::size_t>(4, text.size()); ++i) {
        const auto byte = static_cast<unsigned char>(text[text.size() - i]);
        if ((byte & 0xC0U) != 0x80U) {
          complete = i >= (byte >= 0xF0U ? 4U : byte >= 0xE0U ? 3U : byte >= 0xC0U ? 2U : 1U);
          break;
        }
      }
      partial_utf8_[tid] = !complete;
    }
    if (const char* env_n = std::getenv("INKLING2_DSPARK_N")) {
      const int v = std::atoi(env_n);
      if (v >= 1 && v <= static_cast<int>(Engine::kMaxVerify - 1)) {
        max_draft_tokens_ = static_cast<std::uint32_t>(v);
        user_set_max_draft_ = true;
      }
    }
    if (const char* env_a = std::getenv("INKLING2_DSPARK_ADAPT"))
      dspark_adapt_ = (std::atoi(env_a) != 0);
    if (const char* env_l = std::getenv("INKLING2_LOOKUP"))
      lookup_enabled_ = (std::atoi(env_l) != 0);
    if (const char* env_p = std::getenv("INKLING2_DSPARK_PROFILE"))
      dspark_profile_ = (std::atoi(env_p) != 0);
    if (const char* env_dp = std::getenv("INKLING2_DFLASH2_PROFILE"))
      dspark_profile_ = dspark_profile_ || (std::atoi(env_dp) != 0);
    if (const char* env_dr = std::getenv("INKLING2_DFLASH2_REJECTION_SAMPLE"))
      dflash2_rejection_ = (std::atoi(env_dr) != 0);
    if (const char* env_dft = std::getenv("INKLING2_DFLASH2_TREE"))
      dflash2_tree_ = (std::atoi(env_dft) != 0);
    if (const char* env_dfbatch = std::getenv("INKLING2_DFLASH2_BATCH"))
      dflash2_batch_ = (std::atoi(env_dfbatch) != 0);
    if (const char* env_dfm = std::getenv("INKLING2_DFLASH2_MAX_M"))
      dflash2_max_m_ = std::clamp(std::atoi(env_dfm), 2, static_cast<int>(Engine::kMaxVerify));
    if (const char* env_dfb = std::getenv("INKLING2_DFLASH2_BEAM_STEPS"))
      dflash2_beam_steps_ = std::clamp(std::atoi(env_dfb), 1, Dflash2Engine::k_max_draft);
    if (const char* env_dfa = std::getenv("INKLING2_DFLASH2_ALPHA")) {
      const double v = std::atof(env_dfa);
      if (v > 0.05 && v <= 4.0) dflash2_alpha_ = v;
    }
    if (const char* env_dfp = std::getenv("INKLING2_DFLASH2_PSCALE")) {
      const double v = std::atof(env_dfp);
      if (v > 0.05 && v <= 2.0) dflash2_pscale_ = v;
    }
    if (const char* env_dfc = std::getenv("INKLING2_DFLASH2_COOL_THR")) {
      const double v = std::atof(env_dfc);
      if (v >= 0.0 && v <= 0.9) dflash2_cool_thr_ = v;
    }
    if (const char* env_dfs = std::getenv("INKLING2_DFLASH2_SAMPLE_ADAPT"))
      dflash2_sample_adapt_ = (std::atoi(env_dfs) != 0);
    if (const char* env_dss = std::getenv("INKLING2_DFLASH2_SAMPLE_STEPS"))
      dflash2_sample_steps_ = std::clamp(std::atoi(env_dss), 1, Dflash2Engine::k_max_draft);
    if (const char* env_ga = std::getenv("INKLING2_GPU_ARGMAX"))
      gpu_argmax_ = (std::atoi(env_ga) != 0);
    if (const char* env_gm = std::getenv("INKLING2_EWMA_GAMMA")) {
      const double g = std::atof(env_gm);
      if (g > 0.0 && g < 1.0) ewma_gamma_ = g;
    }
    if (const char* env_dt = std::getenv("INKLING2_DSPARK_TREE"))
      dspark_tree_ = (std::atoi(env_dt) != 0);
    if (const char* env_sf = std::getenv("INKLING2_SUFFIX_FAST"))
      suffix_fast_ = (std::atoi(env_sf) != 0);
    if (const char* env_sm = std::getenv("INKLING2_SUFFIX_MAX_D"))
      suffix_max_d_ = std::clamp(std::atoi(env_sm), 2, static_cast<int>(Engine::kMaxVerify - 1));
    if (const char* env_tm = std::getenv("INKLING2_TREE_MAX_M"))
      tree_max_m_ = std::clamp(std::atoi(env_tm), 2, static_cast<int>(Engine::kMaxVerify));
    if (const char* env_al = std::getenv("INKLING2_TREE_ALPHA")) {
      const double a = std::atof(env_al);
      if (a > 0.05 && a <= 4.0) tree_alpha_ = a;
    }
    if (const char* env_cl = std::getenv("INKLING2_TREE_COOL"))
      tree_cool_ = std::clamp(std::atoi(env_cl), 0, 32);
    if (const char* env_gr = std::getenv("INKLING2_GRAFT_4GRAM"))
      graft_4gram_ = (std::atoi(env_gr) != 0);
    if (const char* env_bs = std::getenv("INKLING2_BEAM_STEPS"))
      beam_steps_ = std::clamp(std::atoi(env_bs), 3, 7);
    if (const char* env_ps = std::getenv("INKLING2_TREE_PSCALE")) {
      const double ps = std::atof(env_ps);
      if (ps > 0.05 && ps <= 2.0) tree_pscale_ = ps;
    }
    if (const char* env_sg = std::getenv("INKLING2_SUFFIX_MIN_GRAM"))
      suffix_min_gram_ = std::clamp(std::atoi(env_sg), 4, 8);
    if (const char* env_ct = std::getenv("INKLING2_COOL_THR")) {
      const double ct = std::atof(env_ct);
      if (ct >= 0.0 && ct <= 0.9) tree_cool_thr_ = ct;
    }
    if (const char* env_mm = std::getenv("INKLING2_SUFFIX_MIN_MATCHES"))
      suffix_min_matches_ = std::clamp(std::atoi(env_mm), 1, 4);
    if (const char* env_fm = std::getenv("INKLING2_FORCE_M"))
      force_m_ = std::clamp(std::atoi(env_fm), 0, static_cast<int>(Engine::kMaxVerify));
    if (const char* env_pc = std::getenv("INKLING2_PROFILE_COSTS"))
      profile_costs_ = (std::atoi(env_pc) != 0);
    if (const char* env_cs = std::getenv("INKLING2_COMPACT_SAMPLE"))
      compact_sample_ = (std::atoi(env_cs) != 0);
    if (const char* env_dtp = std::getenv("INKLING2_DRAFT_TOPP"))
      draft_top_p_ = (std::atoi(env_dtp) != 0);
    if (const char* env_pm = std::getenv("INKLING2_POINT_MASS_THR"))
      point_mass_thr_ = static_cast<float>(std::clamp(std::atof(env_pm), 0.0, 1.0));
    if (const char* env_st = std::getenv("INKLING2_SAMPLED_TREE"))
      sampled_tree_ = (std::atoi(env_st) != 0);
    if (const char* env_stt = std::getenv("INKLING2_SAMPLED_TREE_THR"))
      sampled_tree_thr_ = std::clamp(std::atof(env_stt), 0.10, 0.98);
    if (const char* env_csp = std::getenv("INKLING2_CONSTRAINED_SPEC"))
      constrained_spec_ = (std::atoi(env_csp) != 0);
    if (const char* env_sv2 = std::getenv("INKLING2_SUFFIX_V2"))
      suffix_v2_ = (std::atoi(env_sv2) != 0);
  }

  // ---- descriptor, claim, plans ----
  [[nodiscard]] g::TextRunnerDescriptor Descriptor() const override {
    g::TextRunnerDescriptor d;
    d.model_id = std::string(kModelId);
    d.state_abi = std::string(kStateAbi);
    d.max_context = max_context_;
    d.capabilities.supports_vision = vision_ != nullptr;
    d.capabilities.incremental_prefill = true;
    d.capabilities.final_token_advance_required = false;
    d.capabilities.incremental_text_is_exact = true;  // the streamed pieces are the text (Piece())
    d.capabilities.multi_token_decode = engine_->has_speculative();
    d.capabilities.batched_multi_token_decode =
        engine_->has_dflash2() && engine_->batch_capable() && dflash2_batch_;
    d.capabilities.batched_multi_token_decode_max_width =
        d.capabilities.batched_multi_token_decode ? Engine::kMaxDecodeBatch : 0;
    d.capabilities.prefix_reuse = true;
    d.capabilities.in_pass_checkpoint = false;  // checkpoints are taken between prefill passes
    sampling::TextSamplingValues v;  // Unsloth/OpenAI defaults: temperature 1, no truncation
    v.temperature = 1.0F;
    v.top_k = 0;
    v.top_p = 1.0F;
    v.min_p = 0.0F;
    d.sampling_defaults = sampling::TextSamplingDefaults{v, v, v};
    // A pass of one engine ubatch takes seconds on the M1 kernels: split it by visits so other
    // sessions keep decoding. The engine splits at visit boundaries (Engine::Forward, PrefillYield)
    // and the arithmetic of every visit is unchanged.
    d.scheduling = g::TextSchedulingProfile{
        .pass_tokens = engine_->ubatch(), .max_layer_groups = kMaxLayerGroups, .max_yield_decode_width = 1};
    return d;
  }
  [[nodiscard]] g::TextRunnerResourceClaim ResourceClaim() const override {
    g::TextRunnerResourceClaim c;
    c.resident_weights_bytes = engine_->weight_bytes();
    // One session = its device KV (8 global visits x max_context rows + 40 rings) + conv history.
    // The host multiplies by --sessions and checks the product against state_capacity_bytes, so a
    // --sessions/--context pair that cannot fit is refused at load with a message that names both.
    c.per_request_state_bytes = engine_->session_bytes();
    // Activations and MoE staging are shared by all sessions and already allocated by the engine.
    c.temporary_scratch_bytes = 0;
    if (engine_->has_dspark()) {
      c.resident_weights_bytes = c.resident_weights_bytes.value_or(0) + engine_->dspark()->weight_bytes();
    }
    if (engine_->has_dflash2()) {
      c.resident_weights_bytes = c.resident_weights_bytes.value_or(0) + engine_->dflash2()->weight_bytes();
    }
    if (vision_) {  // the encoder's weights (~0.65 GB as f16) and its workspace for a 4096-token image
      c.resident_weights_bytes = c.resident_weights_bytes.value_or(0) + vision_->device_bytes();
      c.temporary_scratch_bytes = c.temporary_scratch_bytes.value_or(0) + kVisionScratchBytes;
    }
    if (const auto memory = gufo::hip::QueryAdmissionMemory()) c.state_capacity_bytes = memory->free_bytes;
    // RAM cache budget (--cache-ram-bytes caps it) and the host memory kept free above it.
    c.retained_snapshot_capacity_bytes = g::HostSnapshotBudgetBytes();
    c.retained_snapshot_ceiling_bytes = g::HostSnapshotCeilingBytes();
    c.requires_device_runtime_lock = true;
    return c;
  }
  [[nodiscard]] std::vector<g::TextExecutionPlan> SupportedPlans() const override {
    // Batched decode (M3): one weight pass for up to Engine kMaxDecodeBatch sessions (AdvanceBatch).
    std::vector<g::TextExecutionPlan> plans{{.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1}};
    if (engine_->batch_capable())
      for (std::size_t w = 2; w <= Engine::kMaxDecodeBatch; ++w)
        plans.push_back({.kind = g::TextExecutionPlanKind::kBatched, .physical_width = w});
    return plans;
  }

  // ---- block framing ----
  // The model writes a turn as blocks: <|message_model|><|content_thinking|>R<|end_message|> then
  // either <|message_model|><|content_text|>A<|end_message|> or a tool block
  // <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>.
  // Gufo's response parsers know one reasoning span and "content", and v0.35.0's tool grammar can
  // name a function only once, so the framing the host does not need is not streamed: the text
  // reads "<|message_model|><|content_thinking|>R<|end_message|>" (reasoning open/close, see
  // ReasoningDelimiters), then A for a text block, or "<|content_invoke_tool_json|>{...}
  // <|end_message|>" for a call (stream_dialect.hpp). The decision uses only committed state
  // (Advance), so previewing a token twice is harmless. Decode() stays literal.
  [[nodiscard]] std::string Piece(Block block, g::TextRunnerToken token) const {
    if (token == t_header_) return {};
    switch (block) {
      case Block::kAfterHeader:
        if (token == t_text_) return {};
        if (token == t_thinking_)
          return std::string(::inkling2::text::dialect::kHeader) + std::string(tok_->TokenBytes(token));
        // The invoke token right after a header (a call written without the first function name):
        // the call starts here. Otherwise the first token of the function name, which is written
        // again inside the JSON.
        return token == t_invoke_ ? std::string(tok_->TokenBytes(token)) : std::string{};
      case Block::kTool:
        return token == t_invoke_ ? std::string(tok_->TokenBytes(token)) : std::string{};
      case Block::kText:
        if (token == t_end_message_) return {};
        break;
      default: break;
    }
    return std::string(tok_->TokenBytes(token));
  }
  [[nodiscard]] Block NextBlock(Block block, g::TextRunnerToken token) const {
    if (token == t_header_) return Block::kAfterHeader;
    switch (block) {
      case Block::kAfterHeader:
        if (token == t_text_) return Block::kText;
        if (token == t_thinking_) return Block::kThinking;
        return token == t_invoke_ ? Block::kToolBody : Block::kTool;
      case Block::kTool:
        if (token == t_invoke_) return Block::kToolBody;
        return token == t_end_message_ ? Block::kIdle : block;
      default:
        return token == t_end_message_ ? Block::kIdle : block;
    }
  }

  // ---- text front-end (src/text) ----
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary> BuildConstraintVocabulary()
      const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(tok_->VocabSize()), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{std::string(tok_->TokenBytes(id)),
                                                       tok_->IsStop(id)};
        });
  }
  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(::inkling2::text::dialect::kId);
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override { return ga::BudgetTags(); }
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    // The streamed text carries the open framing and one <|end_message|> closing the block (see
    // Piece(); a text block's own header is dropped, so no <|content_text|> follows the close).
    return {std::string(::inkling2::text::dialect::kReasoningOpen),
            std::string(::inkling2::text::dialect::kEndMessage)};
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tok_->VocabSize());
  }
  [[nodiscard]] std::vector<g::TextRunnerToken> Tokenize(std::string_view text) const override {
    const auto ids = tok_->Encode(text, true);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<g::TextRunnerToken>> RenderAndTokenize(
      const g::ChatRequest& request) const override {
    return ga::RenderAndTokenize(*tok_, request);
  }
  /// The cache snapshots the prompt before the assistant framing this runner appends when reasoning
  /// is off (<|message_model|><|content_text|> ...): the next turn writes those tokens as part of
  /// the assistant message, so a checkpoint that includes them can never be reused.
  [[nodiscard]] std::optional<g::TextPreparedPrompt> PreparePrompt(
      const g::ChatRequest& request) const override {
    // Images: decode them all first (the row count of each sets how many placeholders the template
    // writes), in the order the template renders them (message order, then part order).
    std::vector<std::unique_ptr<ImageEntry>> images;
    for (const auto& message : request.messages) {
      for (const auto& part : message.images) {
        if (!vision_) throw std::invalid_argument("image input requires the model's mmproj (--mmproj)");
        if (!part.bytes || part.bytes->empty()) throw std::invalid_argument("empty image");
        auto entry = std::make_unique<ImageEntry>();
        // Gufo's decoder (PNG, JPEG, WebP; display orientation, RGB8), the one that validated the upload.
        try {
          const core::Image decoded = core::DecodeImage(*part.bytes);
          entry->pixels.w = static_cast<int>(decoded.width);
          entry->pixels.h = static_cast<int>(decoded.height);
          entry->pixels.rgb = decoded.pixels;
          // detail: low caps the longer side at 512 pixels (at most 13 x 13 = 169 rows), as Gufo's Qwen path does.
          if (part.detail == g::ChatMessage::ImageDetail::kLow) vision::ShrinkToFit(&entry->pixels, kLowDetailMaxSide);
        } catch (const std::exception& e) {
          throw std::invalid_argument(std::string("image decode failed: ") + e.what());
        }
        entry->count = static_cast<std::size_t>(vision::VisionEncoder::CountTokens(entry->pixels.w, entry->pixels.h));
        images.push_back(std::move(entry));
      }
    }
    std::vector<std::size_t> counts;
    for (const auto& e : images) counts.push_back(e->count);
    ::inkling2::text::PromptTokens pt;
    auto tokens = ga::RenderAndTokenize(*tok_, request, &counts, &pt);
    if (!tokens) return std::nullopt;
    const std::size_t framing = ga::GenerationFramingTokens(request);
    const std::size_t prefix = framing != 0 && tokens->size() > framing ? tokens->size() - framing : 0;
    auto context = std::make_shared<Inkling2PromptContext>();
    context->reasoning_off = ga::ReasoningOff(request);
    context->call_required = context->reasoning_off && ga::CallRequired(request);
    context->answer_only = context->reasoning_off && (request.tools.empty() || request.tool_choice == g::ChatRequest::ToolChoice::kNone);
    if (!context->reasoning_off) context->reasoning_budget_tokens = request.reasoning.budget_tokens;
    if (context->call_required) {
      for (const auto& tool : request.tools) {
        std::vector<::inkling2::text::TokenId> ids;
        tok_->EncodeOrdinary(tool.name, &ids);
        context->call_names.emplace_back(ids.begin(), ids.end());
      }
    }
    if (!images.empty()) {
      // The placeholders of image k are the next images[k]->count entries of pt.image_positions.
      std::size_t at = 0;
      for (auto& e : images) {
        if (at + e->count > pt.image_positions.size()) throw std::logic_error("image placeholders lost");
        e->first = pt.image_positions[at];
        at += e->count;
        crypto::Sha256Hasher h;
        const std::uint64_t dims[2] = {static_cast<std::uint64_t>(e->pixels.w), static_cast<std::uint64_t>(e->pixels.h)};
        h.Update({reinterpret_cast<const std::uint8_t*>(dims), sizeof dims});
        h.Update(e->pixels.rgb);
        e->digest = h.Finish();
      }
      if (at != pt.image_positions.size()) throw std::logic_error("image placeholders left over");
      // Cache identity: SHA-256 over the encoder identity and, per image, its position, row count and
      // pixels. The tokens (placeholders) are a separate key, so a prefix reuses state only when its
      // images are the same pixels at the same positions. A boundary at or before image k's first row
      // keeps the identity of the images before it (see PrefixInputIdentity).
      crypto::Sha256Hasher running;
      const auto feed = [&](const void* p, std::size_t n) {
        running.Update({static_cast<const std::uint8_t*>(p), n});
      };
      feed(vision_identity_.data(), vision_identity_.size());
      for (const auto& e : images) {
        const auto before = running.Digest();
        context->cache_prefixes.push_back(
            {e->first, e == images.front()
                           ? std::vector<std::uint8_t>{}
                           : std::vector<std::uint8_t>(before.begin(), before.end())});
        const std::uint64_t pos[2] = {e->first, e->count};
        feed(pos, sizeof pos);
        feed(e->digest.data(), e->digest.size());
      }
      const auto full = running.Finish();
      context->cache_identity.assign(full.begin(), full.end());
      context->images = std::move(images);
    }
    return g::TextPreparedPrompt{std::move(*tokens), std::move(context), prefix};
  }
  /// Counts without GPU work: the images are decoded for their row counts, never encoded. (The base class
  /// counts through its own PreparePrompt, which refuses images.)
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(const g::ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt) return std::nullopt;
    return prompt->tokens.size();
  }
  void SetPromptContext(g::TextRunnerState& state,
                        std::shared_ptr<const g::TextPromptContext> context) const override {
    const auto* c = dynamic_cast<const Inkling2PromptContext*>(context.get());
    auto& st = Require(state);
    st.prompt = c != nullptr && !c->images.empty() ? std::static_pointer_cast<const Inkling2PromptContext>(context)
                                                   : nullptr;
    st.reasoning_off = c != nullptr && c->reasoning_off;
    st.call_required = c != nullptr && c->call_required;
    st.answer_only = c != nullptr && c->answer_only;
    st.answer_done = false;
    st.reasoning_budget_tokens = c != nullptr ? c->reasoning_budget_tokens : std::nullopt;
    st.reasoning_tokens_used = 0;
    st.reasoning_budget_done = false;
    st.reasoning_last_partial_utf8 = false;
    st.history_tokens.clear();
    st.suffix_head.fill(-1);
    st.suffix_prev.clear();
    st.suffix_cool_rem = 0;
    st.tracked_constraint = nullptr;
    st.shadow_cstate.clear();
    st.shadow_cstate_pos = 0;
    st.ewma_acc = 1.65;
    st.ewma_trials = 3.0;
    st.ar_probe_rem = 0;
    st.ar_probe_interval = 8;
    st.ar_probe_next = false;
    st.consec_reject = 0;
    st.cool_rem = 0;
    st.call_names = c != nullptr ? c->call_names : decltype(st.call_names){};
    st.call_prefix.clear();
  }
  [[nodiscard]] g::InitialOutputState InitialOutputState(const g::ChatRequest& r) const override {
    // reasoning off without tools: the prompt opened the text block (see gufo_adapter
    // ToRenderOptions). With tools the model may still open a thinking block: let the parser see.
    const bool tools = !r.tools.empty() && r.tool_choice != g::ChatRequest::ToolChoice::kNone;
    if (!ga::ReasoningOff(r)) return g::InitialOutputState::kAuto;
    if (!tools) return g::InitialOutputState::kContent;
    // A required call: the grammar must let the model write its own header and function name before
    // the call, or it forces a call header that has no such tokens (a different frontier than the
    // re-render of the call). Only a reasoning phase leaves that room; the phase ends at the call.
    return ga::CallRequired(r) ? g::InitialOutputState::kReasoning : g::InitialOutputState::kAuto;
  }
  [[nodiscard]] std::string Decode(std::span<const g::TextRunnerToken> tokens) const override {
    return tok_->Decode(std::span<const ::inkling2::text::TokenId>(tokens.data(), tokens.size()));
  }

  // ---- state ----
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t) const override {
    return MakeResources(ledger, std::nullopt);
  }
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources> CreateComponentCacheResourcesForSessions(
      cache::ResourceLedger& ledger, std::size_t, std::size_t sessions) const override {
    return MakeResources(ledger, gufo::hip::PlanComponentTransfers(sessions));
  }
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources> MakeResources(
      cache::ResourceLedger& ledger, std::optional<gufo::hip::ComponentTransferPlan> transfers) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return g::HostSnapshotCeilingBytes(); };
    hooks.warn = [](std::string_view m) { std::fprintf(stderr, "[inkling2 cache] %.*s\n", int(m.size()), m.data()); };
    hooks.info = [](std::string_view m) { std::fprintf(stderr, "[inkling2 cache] %.*s\n", int(m.size()), m.data()); };
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<Inkling2CacheAdapter>(engine_, identity_, durable_, engine_->ubatch()), ledger,
        std::move(hooks));
  }
  [[nodiscard]] std::unique_ptr<g::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<Inkling2State>(static_cast<Inkling2Slot&>(slot), adapter);
  }
  void ReconcileComponentState(g::TextRunnerState& state, std::size_t position) const override {
    // The adapter's Validate set the frontier; the runner only checks it agrees with the cache.
    auto& st = Require(state);
    if (st.session().position() != position)
      throw std::logic_error("Inkling 2 Mini restored position does not match the cache frontier");
    st.tracked_constraint = nullptr;
    st.shadow_cstate.clear();
    st.shadow_cstate_pos = 0;
  }
  [[nodiscard]] bool HasDecodeFrontier(const g::TextRunnerState& state) const override {
    return !Require(state).session().logits().empty();
  }

  // ---- execution ----
  [[nodiscard]] g::TextPrefillStep Prefill(g::TextRunnerState& state,
                                           std::span<const g::TextRunnerToken> prompt,
                                           std::size_t offset,
                                           std::size_t max_input_tokens) const override {
    auto& st = Require(state);
    if (offset != st.session().position())
      throw std::logic_error("Inkling 2 Mini prefill offset does not match the session position");
    if (offset >= prompt.size()) throw std::logic_error("Inkling 2 Mini prefill has no input");
    const std::size_t consumed = std::min<std::size_t>(
        {prompt.size() - offset, std::max<std::size_t>(max_input_tokens, 1), kMaxStepTokens});
    const auto ids = ToIds(prompt.subspan(offset, consumed));
    // Layered prefill: the host asks for `groups` groups of visits with a decode round between.
    PrefillYield yield{st.prefill_yield_groups(), [&st] { st.YieldPrefill(); }};
    // Image rows inside this chunk replace the placeholders' embeddings (encoded on first use).
    std::vector<InputRows> rows;
    if (st.prompt) {
      for (const auto& e : st.prompt->images) {
        const std::size_t lo = std::max(e->first, offset), hi = std::min(e->first + e->count, offset + consumed);
        if (lo >= hi) continue;
        EnsureRows(*e);
        rows.push_back({lo - offset, hi - lo, e->rows + (lo - e->first) * kVisionDim});
      }
    }
    st.session().SetPrefillTargetEnd(prompt.size());
    engine_->Forward(st.session(), ids, {}, yield.groups >= 2 ? &yield : nullptr, rows);
    if (offset + consumed == prompt.size()) st.session().SetPrefillTargetEnd(0);
    // The prompt may end inside the assistant's block (reasoning off: header + text token).
    st.block = Block::kIdle;
    const auto done = offset + consumed;
    if (done == prompt.size()) {
      st.tracked_constraint = nullptr;
      st.shadow_cstate.clear();
      st.shadow_cstate_pos = 0;
      const std::size_t keep = std::min<std::size_t>(prompt.size(), Inkling2State::kMaxHistoryKeep);
      st.history_tokens.resize(keep);
      const std::size_t start = prompt.size() - keep;
      for (std::size_t i = 0; i < keep; ++i)
        st.history_tokens[i] = static_cast<std::int32_t>(prompt[start + i]);
      st.RebuildSuffixIndex();
      if (done >= 1 && prompt[done - 1] == t_header_) st.block = Block::kAfterHeader;
      if (done >= 2 && prompt[done - 2] == t_header_ && prompt[done - 1] == t_text_)
        st.block = Block::kText;
    }
    return {.consumed_tokens = consumed, .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] bool ShouldForceEndThinking(const Inkling2State& st) const noexcept {
    return st.reasoning_budget_tokens.has_value() && !st.reasoning_budget_done &&
           st.block == Block::kThinking &&
           st.reasoning_tokens_used >= *st.reasoning_budget_tokens &&
           !st.reasoning_last_partial_utf8;
  }
  [[nodiscard]] std::optional<std::size_t> RemainingThinkingBudget(const Inkling2State& st) const noexcept {
    if (!st.reasoning_budget_tokens.has_value() || st.reasoning_budget_done || st.block != Block::kThinking)
      return std::nullopt;
    return (*st.reasoning_budget_tokens > st.reasoning_tokens_used)
               ? (*st.reasoning_budget_tokens - st.reasoning_tokens_used)
               : 0;
  }

  [[nodiscard]] g::TextDecodeSelection SelectFromLogits(
      const Inkling2State& st, std::span<const float> raw, bool stop_at_eos,
      sampling::SamplerState& sampler) const {
    if (raw.empty()) throw std::runtime_error("Inkling 2 Mini token selection has no logits");
    if (ShouldForceEndThinking(st)) {
      const g::TextRunnerToken token = t_end_message_;
      return {.stop = false,
              .token = token,
              .piece = Piece(st.block, token),
              .logprobs = sampling::CollectLogprobs(raw, token, sampler.config().logprobs)};
    }
    // Reasoning off: the template's effort level 0 does not stop the model from opening a thinking
    // block, so the thinking token cannot follow a header. With a call required the block is the call:
    // after the header one declared function name (the tokens the template writes for it), then the
    // invoke token. That keeps the generated tokens the ones the next turn's re-render writes, which a
    // grammar that can name the function only once could not (see docs/dev/M4-reasoning.md). Everything
    // else is the model's own choice.
    std::vector<float> masked;
    if ((st.reasoning_off || st.reasoning_budget_done) && st.block == Block::kAfterHeader) {
      masked.assign(raw.begin(), raw.end());
      if (t_thinking_ < masked.size()) masked[t_thinking_] = -std::numeric_limits<float>::infinity();
    }
    if (st.call_required && (st.block == Block::kAfterHeader || st.block == Block::kTool)) {
      std::vector<g::TextRunnerToken> allowed;
      const auto& prefix = st.call_prefix;
      if (prefix.empty() && t_invoke_ < raw.size()) allowed.push_back(t_invoke_);  // a call without the first name
      for (const auto& name : st.call_names) {
        if (name.size() < prefix.size() || !std::equal(prefix.begin(), prefix.end(), name.begin())) continue;
        allowed.push_back(name.size() == prefix.size() ? t_invoke_ : name[prefix.size()]);
      }
      if (!allowed.empty()) {
        masked.assign(raw.size(), -std::numeric_limits<float>::infinity());
        for (const auto t : allowed)
          if (t < raw.size()) masked[t] = raw[t];
      }
    }
    const std::span<const float> logits = masked.empty() ? raw : std::span<const float>(masked);
    const auto token = static_cast<g::TextRunnerToken>(sampler.Sample(logits));
    const bool stop = stop_at_eos && tok_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : Piece(st.block, token),
            .logprobs = sampling::CollectLogprobs(raw, token, sampler.config().logprobs)};  // the model's own distribution
  }
  void EnsureConstraintSynced(Inkling2State& st, const sampling::SamplerState& sampler) const {
    const auto* tc = sampler.config().constraint.get();
    const std::size_t cur_pos = st.session().position();
    if (tc != st.tracked_constraint || (tc != nullptr && st.shadow_cstate_pos != cur_pos)) {
      st.tracked_constraint = tc;
      if (tc != nullptr) {
        st.shadow_cstate = tc->grammar->Start();
        st.shadow_cstate_pos = cur_pos;
      } else {
        st.shadow_cstate.clear();
        st.shadow_cstate_pos = 0;
      }
    }
  }

  struct MaskSmallAllowed {
    int count = 0;
    std::array<std::int32_t, 4> ids{};
  };

  struct MaskCacheEntry {
    std::weak_ptr<const std::vector<std::uint8_t>> owner;
    MaskSmallAllowed val;
  };

  MaskSmallAllowed QueryMaskSmallAllowed(const std::shared_ptr<const std::vector<std::uint8_t>>& mptr) const {
    if (!mptr) return {};
    const auto* key = mptr.get();
    {
      std::lock_guard<std::mutex> lk(mask_cache_mutex_);
      auto it = mask_small_cache_.find(key);
      if (it != mask_small_cache_.end() && it->second.owner.lock() == mptr) {
        return it->second.val;
      }
    }
    const auto& mask = *mptr;
    MaskSmallAllowed res{};
    const std::size_t n = mask.size();
    for (std::size_t i = 0; i < n; ++i) {
      if (mask[i] != 0) {
        if (res.count < 4) res.ids[static_cast<std::size_t>(res.count)] = static_cast<std::int32_t>(i);
        ++res.count;
        if (res.count > 4) break;
      }
    }
    {
      std::lock_guard<std::mutex> lk(mask_cache_mutex_);
      if (mask_small_cache_.size() > 256) mask_small_cache_.clear();
      mask_small_cache_[key] = MaskCacheEntry{mptr, res};
    }
    return res;
  }

  static bool TryBuildExactCompactDist(
      const fast::CompactSampleSummary& sr,
      const sampling::SamplingConfig& scfg,
      const std::vector<std::uint8_t>* opt_mask,
      std::vector<sampling::Probability>& out_probs) {
    out_probs.clear();
    if (!(scfg.temperature > 0.0F) || scfg.penalties_enabled() || !std::isfinite(sr.max_logit)) {
      return false;
    }
    const double temp = static_cast<double>(scfg.temperature);
    const std::size_t min_keep = std::max<std::size_t>(scfg.min_keep, 1);

    if (opt_mask == nullptr) {
      int exact_len = 0;
      while (exact_len < fast::CompactSampleSummary::kTopK &&
             sr.cand_id[exact_len] >= 0 &&
             sr.cand_val[exact_len] > sr.unseen_max) {
        ++exact_len;
      }
      if (exact_len == 0) return false;

      if (scfg.top_k > 0) {
        const std::size_t req_k = std::max<std::size_t>(static_cast<std::size_t>(scfg.top_k), min_keep);
        if (static_cast<std::size_t>(exact_len) < req_k) return false;
        const double max_v = static_cast<double>(sr.cand_val[0]);
        double sum_k = 0.0;
        out_probs.resize(req_k);
        for (std::size_t i = 0; i < req_k; ++i) {
          const double w = std::exp((static_cast<double>(sr.cand_val[i]) - max_v) / temp);
          out_probs[i] = {static_cast<sampling::TokenId>(sr.cand_id[i]), w};
          sum_k += w;
        }
        std::size_t keep = req_k;
        if (scfg.top_p < 1.0F && keep > 1) {
          const double target_cum = static_cast<double>(scfg.top_p) * sum_k;
          double cum = 0.0;
          keep = min_keep;
          for (std::size_t i = 0; i < req_k; ++i) {
            cum += out_probs[i].value;
            if (cum >= target_cum) {
              keep = std::max(min_keep, i + 1);
              break;
            }
            keep = req_k;
          }
        }
        if (scfg.min_p > 0.0F && keep > 1) {
          const double thr_l = max_v + temp * std::log(static_cast<double>(scfg.min_p));
          std::size_t mp = 0;
          while (mp < keep && static_cast<double>(sr.cand_val[mp]) >= thr_l) ++mp;
          keep = std::min(keep, std::max(mp, min_keep));
        }
        out_probs.resize(keep);
        double kept_sum = 0.0;
        for (const auto& e : out_probs) kept_sum += e.value;
        if (!(kept_sum > 0.0)) return false;
        const double inv = 1.0 / kept_sum;
        for (auto& e : out_probs) e.value *= inv;
        return true;
      }

      if (scfg.top_p < 1.0F) {
        if (!(sr.total_exp_sum > 0.0) || !std::isfinite(sr.total_exp_sum)) return false;
        const double max_v = static_cast<double>(sr.max_logit);
        const double target_cum = static_cast<double>(scfg.top_p) * sr.total_exp_sum;
        double cum = 0.0;
        std::size_t keep = 0;
        bool reached = false;
        out_probs.reserve(64);
        for (int i = 0; i < exact_len; ++i) {
          const double w = std::exp((static_cast<double>(sr.cand_val[i]) - max_v) / temp);
          out_probs.push_back({static_cast<sampling::TokenId>(sr.cand_id[i]), w});
          cum += w;
          if (!reached && cum >= target_cum && static_cast<std::size_t>(i + 1) >= min_keep) {
            keep = static_cast<std::size_t>(i + 1);
            reached = true;
            break;
          }
        }
        if (!reached) {
          out_probs.clear();
          return false;
        }
        if (scfg.min_p > 0.0F && keep > 1) {
          const double thr_l = static_cast<double>(sr.cand_val[0]) + temp * std::log(static_cast<double>(scfg.min_p));
          std::size_t mp = 0;
          while (mp < keep && static_cast<double>(sr.cand_val[mp]) >= thr_l) ++mp;
          keep = std::min(keep, std::max(mp, min_keep));
        }
        out_probs.resize(keep);
        double kept_sum = 0.0;
        for (const auto& e : out_probs) kept_sum += e.value;
        if (!(kept_sum > 0.0)) return false;
        const double inv = 1.0 / kept_sum;
        for (auto& e : out_probs) e.value *= inv;
        return true;
      }

      if (scfg.min_p > 0.0F) {
        const double thr_l = static_cast<double>(sr.cand_val[0]) + temp * std::log(static_cast<double>(scfg.min_p));
        if (thr_l <= static_cast<double>(sr.unseen_max) || static_cast<std::size_t>(exact_len) < min_keep) {
          return false;
        }
        const double max_v = static_cast<double>(sr.cand_val[0]);
        std::size_t keep = 0;
        while (keep < static_cast<std::size_t>(exact_len) &&
               static_cast<double>(sr.cand_val[keep]) >= thr_l) {
          ++keep;
        }
        keep = std::max(keep, min_keep);
        out_probs.resize(keep);
        double kept_sum = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
          const double w = std::exp((static_cast<double>(sr.cand_val[i]) - max_v) / temp);
          out_probs[i] = {static_cast<sampling::TokenId>(sr.cand_id[i]), w};
          kept_sum += w;
        }
        if (!(kept_sum > 0.0)) return false;
        const double inv = 1.0 / kept_sum;
        for (auto& e : out_probs) e.value *= inv;
        return true;
      }

      return false;
    }

    // Masked case (`opt_mask != nullptr`): Sandwich Certificate!
    if (!(sr.total_exp_sum > 0.0) || !std::isfinite(sr.total_exp_sum)) return false;
    const double global_max = static_cast<double>(sr.max_logit);
    double all_256_sum = 0.0;
    struct LegalCand {
      sampling::TokenId id;
      float val;
      double w_global;
      bool in_exact_prefix;
    };
    std::vector<LegalCand> legal;
    legal.reserve(64);
    std::size_t exact_legal_len = 0;
    for (int i = 0; i < fast::CompactSampleSummary::kTopK; ++i) {
      const int cid = sr.cand_id[i];
      if (cid < 0) break;
      const double wg = std::exp((static_cast<double>(sr.cand_val[i]) - global_max) / temp);
      all_256_sum += wg;
      if (static_cast<std::size_t>(cid) < opt_mask->size() && (*opt_mask)[static_cast<std::size_t>(cid)] != 0) {
        const bool in_ex = (sr.cand_val[i] > sr.unseen_max);
        if (in_ex && legal.size() == exact_legal_len) ++exact_legal_len;
        legal.push_back({static_cast<sampling::TokenId>(cid), sr.cand_val[i], wg, in_ex});
      }
    }
    if (exact_legal_len < min_keep) return false;
    const double max_unseen_sum = std::max(0.0, sr.total_exp_sum - all_256_sum);

    if (scfg.top_k > 0) {
      const std::size_t req_k = std::max<std::size_t>(static_cast<std::size_t>(scfg.top_k), min_keep);
      if (exact_legal_len < req_k) return false;
      double sum_k = 0.0;
      for (std::size_t i = 0; i < req_k; ++i) sum_k += legal[i].w_global;
      std::size_t keep = req_k;
      if (scfg.top_p < 1.0F && keep > 1) {
        const double target_cum = static_cast<double>(scfg.top_p) * sum_k;
        double cum = 0.0;
        for (std::size_t i = 0; i < req_k; ++i) {
          cum += legal[i].w_global;
          if (cum >= target_cum) { keep = std::max(min_keep, i + 1); break; }
        }
      }
      if (scfg.min_p > 0.0F && keep > 1) {
        const double thr_l = static_cast<double>(legal[0].val) + temp * std::log(static_cast<double>(scfg.min_p));
        std::size_t mp = 0;
        while (mp < keep && static_cast<double>(legal[mp].val) >= thr_l) ++mp;
        keep = std::min(keep, std::max(mp, min_keep));
      }
      out_probs.resize(keep);
      double kept_sum = 0.0;
      for (std::size_t i = 0; i < keep; ++i) {
        out_probs[i] = {legal[i].id, legal[i].w_global};
        kept_sum += legal[i].w_global;
      }
      const double inv = 1.0 / kept_sum;
      for (auto& e : out_probs) e.value *= inv;
      return true;
    }

    if (scfg.top_p < 1.0F) {
      double s_min = 0.0;
      for (const auto& lc : legal) s_min += lc.w_global;
      const double s_max = s_min + max_unseen_sum;
      const double t_lo = static_cast<double>(scfg.top_p) * s_min;
      const double t_hi = static_cast<double>(scfg.top_p) * s_max;
      std::size_t keep_lo = 0, keep_hi = 0;
      double cum = 0.0;
      for (std::size_t i = 0; i < exact_legal_len; ++i) {
        cum += legal[i].w_global;
        if (keep_lo == 0 && cum >= t_lo && (i + 1) >= min_keep) keep_lo = i + 1;
        if (keep_hi == 0 && cum >= t_hi && (i + 1) >= min_keep) { keep_hi = i + 1; break; }
      }
      if (keep_lo == 0 || keep_hi == 0 || keep_lo != keep_hi) return false;
      std::size_t keep = keep_lo;
      if (scfg.min_p > 0.0F && keep > 1) {
        const double thr_l = static_cast<double>(legal[0].val) + temp * std::log(static_cast<double>(scfg.min_p));
        std::size_t mp = 0;
        while (mp < keep && static_cast<double>(legal[mp].val) >= thr_l) ++mp;
        keep = std::min(keep, std::max(mp, min_keep));
      }
      out_probs.resize(keep);
      double kept_sum = 0.0;
      for (std::size_t i = 0; i < keep; ++i) {
        out_probs[i] = {legal[i].id, legal[i].w_global};
        kept_sum += legal[i].w_global;
      }
      const double inv = 1.0 / kept_sum;
      for (auto& e : out_probs) e.value *= inv;
      return true;
    }

    return false;
  }

  sampling::TokenId SampleSlotTargetExact(
      int slot_idx,
      const fast::CompactSampleSummary& sr,
      const Inkling2State& st,
      sampling::SamplerState& tentative) const {
    const auto& scfg = tentative.config();
    const bool special_mask =
        ((st.reasoning_off || st.reasoning_budget_done) && st.block == Block::kAfterHeader) ||
        (st.call_required && (st.block == Block::kAfterHeader || st.block == Block::kTool));
    if (!special_mask && !scfg.penalties_enabled() && !tentative.ForcedToken().has_value()) {
      std::shared_ptr<const std::vector<std::uint8_t>> cmask_ptr;
      const std::vector<std::uint8_t>* opt_mask = nullptr;
      if (tentative.NeedsConstraintMask()) {
        if (st.tracked_constraint != nullptr) {
          cmask_ptr = st.tracked_constraint->Allowed(st.shadow_cstate);
          opt_mask = cmask_ptr.get();
        } else {
          std::vector<float> full_row;
          engine_->FetchVerifiedLogitRow(slot_idx, full_row);
          return static_cast<sampling::TokenId>(
              SelectFromLogits(st, full_row, false, tentative).token);
        }
      }
      std::vector<sampling::Probability> probs;
      if (TryBuildExactCompactDist(sr, scfg, opt_mask, probs) && !probs.empty()) {
        if (probs.size() == 1) return probs.front().token;
        double u = tentative.Uniform();
        for (const auto& e : probs) {
          u -= e.value;
          if (u < 0.0) return e.token;
        }
        return probs.back().token;
      }
      if (opt_mask == nullptr && scfg.top_k == 0 && scfg.top_p >= 1.0F && scfg.min_p <= 0.0F &&
          sr.total_exp_sum > 0.0 && std::isfinite(sr.total_exp_sum)) {
        const double temp = static_cast<double>(scfg.temperature);
        const double max_v = static_cast<double>(sr.max_logit);
        const double inv_sum = 1.0 / sr.total_exp_sum;
        double u = tentative.Uniform();
        for (int i = 0; i < fast::CompactSampleSummary::kTopK; ++i) {
          if (sr.cand_id[i] < 0 || !(sr.cand_val[i] > sr.unseen_max)) break;
          const double p_i = std::exp((static_cast<double>(sr.cand_val[i]) - max_v) / temp) * inv_sum;
          u -= p_i;
          if (u < 0.0) return static_cast<sampling::TokenId>(sr.cand_id[i]);
        }
        std::vector<float> full_row;
        engine_->FetchVerifiedLogitRow(slot_idx, full_row);
        int n_pref = 0;
        while (n_pref < fast::CompactSampleSummary::kTopK &&
               sr.cand_id[n_pref] >= 0 && sr.cand_val[n_pref] > sr.unseen_max) {
          ++n_pref;
        }
        for (std::size_t v = 0; v < full_row.size(); ++v) {
          bool skip = false;
          for (int i = 0; i < n_pref; ++i) {
            if (static_cast<std::size_t>(sr.cand_id[i]) == v) { skip = true; break; }
          }
          if (skip || !std::isfinite(full_row[v])) continue;
          const double p_v = std::exp((static_cast<double>(full_row[v]) - max_v) / temp) * inv_sum;
          u -= p_v;
          if (u < 0.0) return static_cast<sampling::TokenId>(v);
        }
        return static_cast<sampling::TokenId>(full_row.size() - 1);
      }
    }
    std::vector<float> full_row;
    engine_->FetchVerifiedLogitRow(slot_idx, full_row);
    return static_cast<sampling::TokenId>(SelectFromLogits(st, full_row, false, tentative).token);
  }

  std::pair<bool, sampling::TokenId> RejectSampleSlotExact(
      int slot_idx,
      const fast::CompactSampleSummary& sr,
      const dflash2_proposal& prop,
      const Inkling2State& st,
      sampling::SamplerState& tentative) const {
    const auto p_tok = static_cast<sampling::TokenId>(prop.token);
    int non_zero_q = 0;
    for (float qp : prop.probabilities) if (qp > 0.0F) ++non_zero_q;
    if (prop.probability >= 0.999999F && non_zero_q <= 1) {
      const sampling::TokenId drawn = SampleSlotTargetExact(slot_idx, sr, st, tentative);
      return {drawn == p_tok, drawn};
    }

    const auto& scfg = tentative.config();
    const bool special_mask =
        ((st.reasoning_off || st.reasoning_budget_done) && st.block == Block::kAfterHeader) ||
        (st.call_required && (st.block == Block::kAfterHeader || st.block == Block::kTool));

    if (!special_mask && !scfg.penalties_enabled() && !tentative.ForcedToken().has_value()) {
      std::shared_ptr<const std::vector<std::uint8_t>> cmask_ptr;
      const std::vector<std::uint8_t>* opt_mask = nullptr;
      if (tentative.NeedsConstraintMask() && st.tracked_constraint != nullptr) {
        cmask_ptr = st.tracked_constraint->Allowed(st.shadow_cstate);
        opt_mask = cmask_ptr.get();
      }
      if (!tentative.NeedsConstraintMask() || opt_mask != nullptr) {
        std::vector<sampling::Probability> probs;
        if (TryBuildExactCompactDist(sr, scfg, opt_mask, probs) && !probs.empty()) {
          double target_p = 0.0;
          for (const auto& e : probs) {
            if (e.token == p_tok) { target_p = e.value; break; }
          }
          const bool ok = (prop.probability > 0.0F) &&
                          (tentative.Uniform() * static_cast<double>(prop.probability) < target_p);
          if (ok) return {true, p_tok};

          std::uint32_t uniq_ids[dflash2::k_top_k];
          double uniq_q[dflash2::k_top_k];
          int n_uniq = 0;
          for (std::size_t c = 0; c < dflash2::k_top_k; ++c) {
            const std::uint32_t cid = prop.ids[c];
            const double cq = static_cast<double>(prop.probabilities[c]);
            if (cq <= 0.0) continue;
            int fnd = -1;
            for (int u = 0; u < n_uniq; ++u) if (uniq_ids[u] == cid) { fnd = u; break; }
            if (fnd >= 0) uniq_q[fnd] += cq;
            else { uniq_ids[n_uniq] = cid; uniq_q[n_uniq] = cq; ++n_uniq; }
          }
          double res_sum = 0.0;
          for (auto& e : probs) {
            double qv = 0.0;
            for (int u = 0; u < n_uniq; ++u) if (uniq_ids[u] == e.token) { qv = uniq_q[u]; break; }
            e.value = std::max(0.0, e.value - qv);
            res_sum += e.value;
          }
          if (!(res_sum > 1e-15)) {
            return {false, probs.front().token};
          }
          double r_draw = tentative.Uniform() * res_sum;
          for (const auto& e : probs) {
            if (e.value <= 0.0) continue;
            r_draw -= e.value;
            if (r_draw < 0.0) return {false, e.token};
          }
          return {false, probs.back().token};
        }

        if (opt_mask == nullptr && scfg.top_k == 0 && scfg.top_p >= 1.0F && scfg.min_p <= 0.0F &&
            sr.total_exp_sum > 0.0 && std::isfinite(sr.total_exp_sum)) {
          int found_idx = -1;
          for (int i = 0; i < fast::CompactSampleSummary::kTopK; ++i) {
            if (sr.cand_id[i] == static_cast<int>(p_tok)) { found_idx = i; break; }
          }
          if (found_idx >= 0) {
            const double temp = static_cast<double>(scfg.temperature);
            const double max_v = static_cast<double>(sr.max_logit);
            const double target_p =
                std::exp((static_cast<double>(sr.cand_val[found_idx]) - max_v) / temp) / sr.total_exp_sum;
            if (prop.probability > 0.0F &&
                tentative.Uniform() * static_cast<double>(prop.probability) < target_p) {
              return {true, p_tok};
            }
          }
        }
      }
    }

    std::vector<float> full_row;
    engine_->FetchVerifiedLogitRow(slot_idx, full_row);
    const auto target_dist = tentative.Distribution(full_row);
    const bool ok = (prop.probability > 0.0F) &&
                    (tentative.Uniform() * static_cast<double>(prop.probability) < target_dist.probability(p_tok));
    const sampling::TokenId chosen =
        ok ? p_tok : target_dist.SampleResidual(prop.ids, prop.probabilities, tentative.mutable_rng_state());
    return {ok, chosen};
  }

  static bool TryFastIndexedSuffix(
      const Inkling2State& st,
      std::int32_t sel0_id,
      int max_out,
      std::size_t V,
      int min_gram,
      int min_matches,
      std::vector<std::int32_t>& out_ids,
      const sampling::TokenConstraint* tc = nullptr,
      sampling::JsonConstraint::State cstate = {}) {
    out_ids.clear();
    const auto& h = st.history_tokens;
    const int n = static_cast<int>(h.size());
    if (max_out < 2 || n < min_gram + 2 || static_cast<int>(st.suffix_prev.size()) != n) return false;

    const std::int32_t prev1 = h[static_cast<std::size_t>(n - 1)];
    const std::size_t bucket = Inkling2State::Hash2Gram(prev1, sel0_id);

    int best_gram = 0;
    std::vector<int> best_positions;
    best_positions.reserve(16);

    int hops = 0;
    struct Hit { int next_pos; int match_gram; };
    std::vector<Hit> hits;
    hits.reserve(32);
    for (int pos = st.suffix_head[bucket]; pos >= min_gram - 1 && hops < 96;
         pos = st.suffix_prev[static_cast<std::size_t>(pos)], ++hops) {
      if (pos + 1 >= n) continue;
      if (h[static_cast<std::size_t>(pos)] != sel0_id ||
          h[static_cast<std::size_t>(pos - 1)] != prev1) {
        continue;
      }
      int g = 2;
      const int max_g = std::min({12, pos + 1, n});
      while (g < max_g &&
             h[static_cast<std::size_t>(pos - g)] == h[static_cast<std::size_t>(n - g)]) {
        ++g;
      }
      if (g >= min_gram) {
        hits.push_back({pos + 1, g});
        if (g > best_gram) best_gram = g;
      }
    }
    if (hits.empty()) return false;

    for (int target_g = best_gram; target_g >= min_gram; --target_g) {
      best_positions.clear();
      for (const auto& ht : hits) {
        if (ht.match_gram >= target_g) best_positions.push_back(ht.next_pos);
      }
      const int req_m = (tc != nullptr || n >= 512)
                            ? ((target_g >= 6) ? 1 : min_matches)
                            : ((target_g >= 10) ? 1 : 999);
      if (static_cast<int>(best_positions.size()) >= req_m) break;
      best_positions.clear();
    }
    if (best_positions.empty()) return false;

    for (int k = 0; k < max_out; ++k) {
      std::int32_t agreed = -1;
      for (const int mp : best_positions) {
        if (mp + k >= n) { agreed = -1; break; }
        const std::int32_t t = h[static_cast<std::size_t>(mp + k)];
        if (t < 0 || static_cast<std::size_t>(t) >= V) { agreed = -1; break; }
        if (agreed < 0) agreed = t;
        else if (agreed != t) { agreed = -2; break; }
      }
      if (agreed < 0) break;
      if (tc != nullptr) {
        if (!tc->vocabulary->Allows(*tc->grammar, cstate, static_cast<sampling::TokenId>(agreed))) {
          break;
        }
        cstate = tc->vocabulary->Accept(*tc->grammar, cstate, static_cast<sampling::TokenId>(agreed));
      }
      out_ids.push_back(agreed);
    }
    if (static_cast<int>(out_ids.size()) < 2) {
      out_ids.clear();
      return false;
    }
    return true;
  }

  [[nodiscard]] g::TextDecodeSelection SelectNext(
      g::TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    EnsureConstraintSynced(st, sampler);
    if (st.session().position() >= max_context_ || st.answer_done) return {.stop = true, .piece = {}};
    return SelectFromLogits(st, st.session().logits(), state.stop_at_eos(), sampler);
  }
  [[nodiscard]] g::TextDecodeStep DecodeStep(
      g::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (max_tokens == 0) return {};
    auto& st = Require(state);
    const std::size_t pos0 = st.session().position();
    if (pos0 >= max_context_ || st.answer_done) return {.selections = {}, .stop = true};
    if (!engine_->has_speculative() || !st.session().speculative_ready() || pos0 == 0 || max_tokens <= 1 ||
        pos0 + 2 > max_context_) {
      return g::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }

    EnsureConstraintSynced(st, sampler);
    const bool has_constraint = sampler.NeedsConstraintMask() && st.tracked_constraint != nullptr;
    const bool greedy_unconstrained =
        gpu_argmax_ && !sampler.config().logprobs.has_value() &&
        sampler.config().temperature == 0.0F && !sampler.config().penalties_enabled() &&
        !sampler.ForcedToken().has_value() && !sampler.NeedsConstraintMask() &&
        st.block != Block::kAfterHeader && st.block != Block::kTool;
    const bool greedy_fast =
        greedy_unconstrained ||
        (constrained_spec_ && gpu_argmax_ && !sampler.config().logprobs.has_value() &&
         sampler.config().temperature == 0.0F && !sampler.config().penalties_enabled() &&
         !sampler.ForcedToken().has_value() && has_constraint &&
         st.block != Block::kAfterHeader && st.block != Block::kTool);
    sampling::SamplerState tentative = sampler;
    g::TextDecodeSelection sel0;
    const auto ds0 = tentative.SaveDrawState();
    if (ShouldForceEndThinking(st)) {
      if (ds0.pending.has_value()) tentative.RestoreDrawState({ds0.rng, std::nullopt});
      const g::TextRunnerToken tok = t_end_message_;
      sel0 = {.stop = false,
              .token = tok,
              .piece = Piece(st.block, tok),
              .logprobs = sampling::CollectLogprobs(st.session().logits(), tok, sampler.config().logprobs)};
      Advance(state, sel0.token);
      sampler.CopyDrawStateFrom(tentative);
      g::TextDecodeStep single;
      single.selections.push_back(std::move(sel0));
      return single;
    }
    if (ds0.pending.has_value() && !sampler.config().logprobs.has_value() &&
        st.block != Block::kAfterHeader && st.block != Block::kTool) {
      const auto tok = static_cast<g::TextRunnerToken>(*ds0.pending);
      tentative.RestoreDrawState({ds0.rng, std::nullopt});
      const bool stop = state.stop_at_eos() && tok_->IsStop(tok);
      sel0 = {.stop = stop,
              .token = tok,
              .piece = stop ? std::string{} : Piece(st.block, tok),
              .logprobs = std::nullopt};
    } else if (greedy_fast && !ds0.pending.has_value() &&
               st.session().last_argmax_pos() == pos0 && st.session().last_argmax() >= 0 &&
               (greedy_unconstrained
                    ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(st.session().last_argmax()))
                    : st.tracked_constraint->vocabulary->Allows(
                          *st.tracked_constraint->grammar, st.shadow_cstate,
                          static_cast<sampling::TokenId>(st.session().last_argmax())))) {
      const auto tok = static_cast<g::TextRunnerToken>(st.session().last_argmax());
      const bool stop = state.stop_at_eos() && tok_->IsStop(tok);
      sel0 = {.stop = stop,
              .token = tok,
              .piece = stop ? std::string{} : Piece(st.block, tok),
              .logprobs = std::nullopt};
    } else {
      sel0 = SelectFromLogits(st, st.session().logits(), state.stop_at_eos(), tentative);
    }
    if (sel0.stop) {
      sampler.CopyDrawStateFrom(tentative);
      return {.selections = {}, .stop = true, .terminal_logprobs = std::move(sel0.logprobs)};
    }
    if (st.answer_only && st.block == Block::kText && sel0.token == t_end_message_) {
      Advance(state, sel0.token);
      sampler.CopyDrawStateFrom(tentative);
      g::TextDecodeStep single;
      single.selections.push_back(std::move(sel0));
      return single;
    }

    const std::size_t base_max_draft =
        (engine_->has_dflash2() && !user_set_max_draft_)
            ? static_cast<std::size_t>(Engine::kMaxVerify - 1)
            : static_cast<std::size_t>(max_draft_tokens_);
    int max_d_cap = static_cast<int>(std::min<std::size_t>(
        {base_max_draft, Engine::kMaxVerify - 1, max_tokens - 1, max_context_ - pos0 - 1}));
    if (const auto rem_think = RemainingThinkingBudget(st)) {
      max_d_cap = std::min<int>(max_d_cap, static_cast<int>(*rem_think > 0 ? *rem_think - 1 : 0));
    }
    if (max_d_cap <= 0) {
      Advance(state, sel0.token);
      sampler.CopyDrawStateFrom(tentative);
      g::TextDecodeStep single;
      single.selections.push_back(std::move(sel0));
      return single;
    }

    const std::size_t V = engine_->config().n_vocab_text;
    const g::TextRunnerToken tok0 = sel0.token;
    std::vector<std::int32_t> draft_ids;
    bool used_lookup = false;

    if (st.suffix_cool_rem > 0) --st.suffix_cool_rem;
    const auto* active_tc = (constrained_spec_ && st.tracked_constraint != nullptr) ? st.tracked_constraint : nullptr;
    sampling::JsonConstraint::State cstate_after_tok0 =
        (active_tc != nullptr)
            ? active_tc->vocabulary->Accept(*active_tc->grammar, st.shadow_cstate, static_cast<sampling::TokenId>(tok0))
            : sampling::JsonConstraint::State{};

    const bool can_sampled_fast =
        !greedy_fast && dflash2_rejection_ && sampler.config().temperature > 0.0F &&
        !tentative.ForcedToken().has_value() && !sampler.config().logprobs.has_value() &&
        (!tentative.NeedsConstraintMask() || (constrained_spec_ && st.tracked_constraint != nullptr)) &&
        st.block != Block::kAfterHeader && st.block != Block::kTool;

    // 1. Zero-Draft 32K Indexed Unambiguous Suffix Fast-Path (Greedy AND Sampled, 100% 0-ULP via TreeVerify!)
    if ((suffix_v2_ || suffix_fast_) && (greedy_fast || (can_sampled_fast && compact_sample_)) &&
        st.suffix_cool_rem == 0 && max_d_cap >= 3 && force_m_ == 0 &&
        TryFastIndexedSuffix(st, static_cast<std::int32_t>(tok0),
                             std::min(max_d_cap, 9), V, 6, 1, draft_ids,
                             active_tc, cstate_after_tok0) &&
        draft_ids.size() >= 3) {
      used_lookup = true;
      const int n_draft = static_cast<int>(draft_ids.size());
      std::vector<std::int32_t> verify_tokens;
      std::vector<int> linear_parents;
      verify_tokens.reserve(1 + static_cast<std::size_t>(n_draft));
      linear_parents.reserve(1 + static_cast<std::size_t>(n_draft));
      verify_tokens.push_back(static_cast<std::int32_t>(tok0));
      linear_parents.push_back(-1);
      for (int i = 0; i < n_draft; ++i) {
        verify_tokens.push_back(draft_ids[static_cast<std::size_t>(i)]);
        linear_parents.push_back(i);
      }

      g::TextDecodeStep step;
      step.selections.push_back(std::move(sel0));
      CommitToken(st, tok0);
      tentative.Accept(static_cast<sampling::TokenId>(tok0));
      std::size_t accepted = 1;
      std::size_t acc_d = 0;
      std::vector<int> win_nodes;
      win_nodes.reserve(verify_tokens.size());
      win_nodes.push_back(0);

      if (greedy_fast) {
        std::vector<std::int32_t> argmax_ids;
        engine_->VerifyTreeGreedy(st.session(), verify_tokens, linear_parents, argmax_ids);
        bool can_next = true;
        for (int j = 0; j < n_draft; ++j) {
          if (st.answer_done || ShouldForceEndThinking(st) ||
              step.selections.size() >= max_tokens || pos0 + accepted >= max_context_ ||
              st.block == Block::kAfterHeader || st.block == Block::kTool) {
            can_next = false;
            break;
          }
          auto dt = static_cast<g::TextRunnerToken>(argmax_ids[static_cast<std::size_t>(j)]);
          const bool ok_gram =
              greedy_unconstrained
                  ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))
                  : st.tracked_constraint->vocabulary->Allows(
                        *st.tracked_constraint->grammar, st.shadow_cstate,
                        static_cast<sampling::TokenId>(dt));
          if (!ok_gram) {
            std::vector<float> single_row;
            engine_->FetchVerifiedLogitRow(j, single_row);
            auto csel = SelectFromLogits(st, single_row, state.stop_at_eos(), tentative);
            if (csel.stop) {
              step.stop = true;
              can_next = false;
              break;
            }
            if (csel.token == static_cast<g::TextRunnerToken>(draft_ids[static_cast<std::size_t>(j)])) {
              dt = csel.token;
            } else {
              tentative.DeferSample(static_cast<sampling::TokenId>(csel.token));
              can_next = false;
              break;
            }
          } else if (state.stop_at_eos() && tok_->IsStop(dt)) {
            step.stop = true;
            can_next = false;
            break;
          }
          if (dt == static_cast<g::TextRunnerToken>(draft_ids[static_cast<std::size_t>(j)])) {
            g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
            step.selections.push_back(std::move(sel));
            CommitToken(st, dt);
            tentative.Accept(static_cast<sampling::TokenId>(dt));
            win_nodes.push_back(j + 1);
            ++accepted;
            ++acc_d;
          } else {
            tentative.DeferSample(static_cast<sampling::TokenId>(dt));
            can_next = false;
            break;
          }
        }
        const std::int32_t raw_next =
            (accepted - 1 < argmax_ids.size()) ? argmax_ids[accepted - 1] : -1;
        const bool next_gram_ok =
            raw_next >= 0 &&
            (greedy_unconstrained
                 ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next))
                 : st.tracked_constraint->vocabulary->Allows(
                       *st.tracked_constraint->grammar, st.shadow_cstate,
                       static_cast<sampling::TokenId>(raw_next)));
        const std::int32_t next_arg =
            (can_next && next_gram_ok && !st.answer_done && !ShouldForceEndThinking(st) &&
             st.block != Block::kAfterHeader && st.block != Block::kTool)
                ? raw_next
                : -1;
        engine_->CommitTreeVerifiedFromDevice(st.session(), pos0, win_nodes, next_arg);
      } else {
        std::vector<fast::CompactSampleSummary> c_rows;
        engine_->VerifyTreeSampled(st.session(), verify_tokens, linear_parents,
                                   static_cast<double>(tentative.config().temperature), c_rows);
        bool stopped_or_rejected = false;
        for (int j = 0; j < n_draft; ++j) {
          if (st.answer_done || ShouldForceEndThinking(st) ||
              step.selections.size() >= max_tokens || pos0 + accepted >= max_context_ ||
              st.block == Block::kAfterHeader || st.block == Block::kTool) {
            stopped_or_rejected = true;
            break;
          }
          const sampling::TokenId drawn = SampleSlotTargetExact(j, c_rows[static_cast<std::size_t>(j)], st, tentative);
          const auto dt = static_cast<g::TextRunnerToken>(drawn);
          if (state.stop_at_eos() && tok_->IsStop(dt)) {
            step.stop = true;
            stopped_or_rejected = true;
            break;
          }
          if (dt == static_cast<g::TextRunnerToken>(draft_ids[static_cast<std::size_t>(j)])) {
            g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
            step.selections.push_back(std::move(sel));
            CommitToken(st, dt);
            tentative.Accept(drawn);
            win_nodes.push_back(j + 1);
            ++accepted;
            ++acc_d;
          } else {
            tentative.DeferSample(drawn);
            stopped_or_rejected = true;
            break;
          }
        }
        if (!stopped_or_rejected && acc_d == static_cast<std::size_t>(n_draft) &&
            !st.answer_done && !ShouldForceEndThinking(st) &&
            step.selections.size() < max_tokens && pos0 + accepted < max_context_ &&
            st.block != Block::kAfterHeader && st.block != Block::kTool) {
          const sampling::TokenId bonus =
              SampleSlotTargetExact(n_draft, c_rows[static_cast<std::size_t>(n_draft)], st, tentative);
          tentative.DeferSample(bonus);
        }
        engine_->CommitTreeVerifiedFromDevice(st.session(), pos0, win_nodes, -1);
      }

      sampler.CopyDrawStateFrom(tentative);
      if (acc_d >= 2) {
        st.consec_reject = 0;
        st.cool_rem = 0;
      } else {
        st.suffix_cool_rem = 8;
      }
      step.lookup_tokens = static_cast<std::size_t>(n_draft);
      step.lookup_accepted_tokens = acc_d;
      return step;
    }

    // 1b. Native DFlash2 V5 Speculative Path
    if (engine_->has_dflash2()) {
      const int max_depth_cap = std::min<int>(max_d_cap, Dflash2Engine::k_max_draft);
      auto t_d0 = std::chrono::steady_clock::now();
      auto t_d1 = t_d0;
      std::chrono::steady_clock::time_point t_v1;
      g::TextDecodeStep step;
      std::size_t acc_d = 0;

      const double cur_ewma_p = std::clamp(st.ewma_acc / std::max(st.ewma_trials, 1e-6), 0.05, 0.98);
      const bool use_sampled_tree_mode =
          can_sampled_fast && compact_sample_ && sampled_tree_ && dflash2_tree_ &&
          !sampler.config().penalties_enabled() &&
          (cur_ewma_p >= sampled_tree_thr_ || sampler.config().temperature <= 0.55F ||
           has_constraint);

      if (can_sampled_fast && !use_sampled_tree_mode) {
        const bool is_s_probe = (force_m_ == 0 && dflash2_sample_adapt_ && st.ar_probe_rem == 0 && st.ar_probe_next);
        if (force_m_ == 0 && dflash2_sample_adapt_ && st.ar_probe_rem > 0) {
          --st.ar_probe_rem;
          Advance(state, tok0);
          sampler.CopyDrawStateFrom(tentative);
          g::TextDecodeStep single;
          single.selections.push_back(std::move(sel0));
          return single;
        }
        if (is_s_probe) st.ar_probe_next = false;

        const int draft_req = is_s_probe ? std::min(max_depth_cap, 3)
                                         : std::min(max_depth_cap, Dflash2Engine::k_max_draft);
        std::vector<float> u_draws(static_cast<std::size_t>(draft_req));
        for (int i = 0; i < draft_req; ++i) {
          u_draws[static_cast<std::size_t>(i)] = static_cast<float>(tentative.Uniform());
        }
        std::vector<dflash2_proposal> proposals;
        t_d0 = std::chrono::steady_clock::now();
        const float d_top_p = draft_top_p_ ? sampler.config().top_p : 1.0F;
        const float d_min_p = draft_top_p_ ? sampler.config().min_p : 0.0F;
        const float d_pm_thr = draft_top_p_ ? point_mass_thr_ : 0.0F;
        engine_->DraftDflash2Sampled(st.session(), static_cast<std::int32_t>(tok0), draft_req,
                                     sampler.config().temperature, u_draws, proposals,
                                     d_top_p, d_min_p, d_pm_thr);
        t_d1 = std::chrono::steady_clock::now();
        const double d_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();

        static constexpr double kTSampVerifyMs[9] = {
            0.0, 21.85, 27.90, 31.60, 36.90, 42.70, 49.30, 55.40, 62.80};
        int eff_draft = static_cast<int>(proposals.size());
        if (dflash2_sample_adapt_ && force_m_ == 0 && eff_draft > 0) {
          double best_tps = 1.0 / (d_ms + kTSampVerifyMs[1]);
          int best_k = 0;
          double surv = 1.0;
          double etok = 1.0;
          const int cap_k = std::min<int>(eff_draft, 7);
          for (int k = 1; k <= cap_k; ++k) {
            const double q_k = std::clamp(static_cast<double>(proposals[static_cast<std::size_t>(k - 1)].probability), 0.0, 1.0);
            const double p_step = std::min(1.0, 0.65 * q_k + 0.35 * cur_ewma_p);
            surv *= p_step;
            etok += surv;
            const double tps_k = etok / (d_ms + kTSampVerifyMs[1 + k]);
            if (tps_k > best_tps) {
              best_tps = tps_k;
              best_k = k;
            }
          }
          if (is_s_probe && best_k == 0 && eff_draft >= 2) best_k = 2;
          eff_draft = best_k;
        } else if (force_m_ >= 2) {
          eff_draft = std::min<int>(eff_draft, force_m_ - 1);
        }

        if (eff_draft == 0) {
          Advance(state, tok0);
          if (tree_cool_ > 0 && ++st.consec_reject >= 2) {
            st.ar_probe_interval = (cur_ewma_p < 0.22) ? 24 : std::max(tree_cool_, 6);
            st.ar_probe_rem = st.ar_probe_interval - 1;
            st.ar_probe_next = true;
          }
          sampler.CopyDrawStateFrom(tentative);
          g::TextDecodeStep single;
          single.selections.push_back(std::move(sel0));
          return single;
        }

        std::vector<std::int32_t> verify_tokens;
        verify_tokens.reserve(1 + static_cast<std::size_t>(eff_draft));
        verify_tokens.push_back(static_cast<std::int32_t>(tok0));
        for (int i = 0; i < eff_draft; ++i) {
          const auto ptok = proposals[static_cast<std::size_t>(i)].token;
          if (ptok < 0 || static_cast<std::size_t>(ptok) >= V)
            throw std::runtime_error("inkling2: dflash2 produced invalid sampled token id");
          verify_tokens.push_back(ptok);
        }

        step.selections.push_back(std::move(sel0));
        CommitToken(st, tok0);
        tentative.Accept(static_cast<sampling::TokenId>(tok0));
        std::size_t accepted = 1;

        if (compact_sample_ && !sampler.config().penalties_enabled()) {
          std::vector<fast::CompactSampleSummary> c_rows;
          engine_->VerifySeqSampled(st.session(), verify_tokens,
                                    static_cast<double>(sampler.config().temperature), c_rows);
          t_v1 = std::chrono::steady_clock::now();
          bool stopped_or_rejected = false;
          for (int j = 0; j < eff_draft; ++j) {
            if (st.answer_done || ShouldForceEndThinking(st) ||
                step.selections.size() >= max_tokens || pos0 + accepted >= max_context_ ||
                st.block == Block::kAfterHeader || st.block == Block::kTool) {
              stopped_or_rejected = true;
              break;
            }
            const auto [ok, chosen_id] = RejectSampleSlotExact(
                j, c_rows[static_cast<std::size_t>(j)], proposals[static_cast<std::size_t>(j)], st, tentative);
            const auto dt = static_cast<g::TextRunnerToken>(chosen_id);
            if (state.stop_at_eos() && tok_->IsStop(dt)) {
              step.stop = true;
              stopped_or_rejected = true;
              break;
            }
            if (ok) {
              g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
              step.selections.push_back(std::move(sel));
              CommitToken(st, dt);
              tentative.Accept(chosen_id);
              ++accepted;
              ++acc_d;
            } else {
              tentative.DeferSample(chosen_id);
              stopped_or_rejected = true;
              break;
            }
          }
          if (!stopped_or_rejected && acc_d == static_cast<std::size_t>(eff_draft) &&
              !st.answer_done && !ShouldForceEndThinking(st) &&
              step.selections.size() < max_tokens && pos0 + accepted < max_context_ &&
              st.block != Block::kAfterHeader && st.block != Block::kTool) {
            const sampling::TokenId bonus = SampleSlotTargetExact(
                eff_draft, c_rows[static_cast<std::size_t>(eff_draft)], st, tentative);
            tentative.DeferSample(bonus);
          }
          engine_->CommitVerifiedFromDevice(st.session(), pos0, accepted, verify_tokens.size(), -1);
        } else {
          std::vector<float> all_logits;
          engine_->VerifyBlock(st.session(), verify_tokens, all_logits);
          t_v1 = std::chrono::steady_clock::now();
          for (int j = 0; j < eff_draft; ++j) {
            if (st.answer_done || ShouldForceEndThinking(st) ||
                step.selections.size() >= max_tokens || pos0 + accepted >= max_context_ ||
                st.block == Block::kAfterHeader || st.block == Block::kTool) break;
            const std::span<const float> row(all_logits.data() + static_cast<std::size_t>(j) * V, V);
            const auto& prop = proposals[static_cast<std::size_t>(j)];
            const auto p_tok = static_cast<sampling::TokenId>(prop.token);
            const auto target_dist = tentative.Distribution(row);
            const bool ok = (prop.probability > 0.0f) &&
                            (tentative.Uniform() * static_cast<double>(prop.probability) < target_dist.probability(p_tok));
            const sampling::TokenId chosen_id =
                ok ? p_tok
                   : target_dist.SampleResidual(prop.ids, prop.probabilities, tentative.mutable_rng_state());
            const auto dt = static_cast<g::TextRunnerToken>(chosen_id);
            if (state.stop_at_eos() && tok_->IsStop(dt)) {
              step.stop = true;
              break;
            }
            if (ok) {
              g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
              step.selections.push_back(std::move(sel));
              CommitToken(st, dt);
              tentative.Accept(chosen_id);
              ++accepted;
              ++acc_d;
            } else {
              tentative.DeferSample(chosen_id);
              break;
            }
          }
          engine_->CommitVerified(st.session(), pos0, accepted, verify_tokens.size(),
                                  all_logits.data() + (accepted - 1) * V);
        }
        sampler.CopyDrawStateFrom(tentative);

        const double trials =
            static_cast<double>(std::min<std::size_t>(acc_d + 1, static_cast<std::size_t>(eff_draft)));
        st.ewma_acc = ewma_gamma_ * st.ewma_acc + static_cast<double>(acc_d);
        st.ewma_trials = ewma_gamma_ * st.ewma_trials + trials;
        const double ewma_rate = st.ewma_acc / std::max(st.ewma_trials, 1e-6);
        if (dflash2_sample_adapt_ && tree_cool_ > 0 && force_m_ == 0) {
          if (is_s_probe) {
            if (acc_d == 0 || ewma_rate < dflash2_cool_thr_) {
              st.ar_probe_interval = std::min(48, st.ar_probe_interval * 2);
              st.ar_probe_rem = st.ar_probe_interval;
              st.ar_probe_next = true;
            } else {
              st.ar_probe_interval = std::max(tree_cool_, 4);
              st.consec_reject = 0;
            }
          } else if (ewma_rate < dflash2_cool_thr_ && acc_d == 0) {
            st.ar_probe_interval = (ewma_rate < 0.22) ? 20 : std::max(tree_cool_, 6);
            st.ar_probe_rem = st.ar_probe_interval - 1;
            st.ar_probe_next = true;
          } else if (acc_d > 0) {
            st.consec_reject = 0;
            st.ar_probe_interval = std::max(tree_cool_, 4);
          }
        }
        step.draft_rounds = 1;
        step.draft_tokens = static_cast<std::size_t>(eff_draft);
        step.draft_accepted_tokens = acc_d;
      } else if ((greedy_fast && dflash2_tree_) || use_sampled_tree_mode) {
        const bool is_tree_probe = (force_m_ == 0 && st.ar_probe_rem == 0 && st.ar_probe_next);
        if (force_m_ == 0 && st.ar_probe_rem > 0) {
          --st.ar_probe_rem;
          const auto t_a0 = std::chrono::steady_clock::now();
          Advance(state, tok0);
          const auto t_a1 = std::chrono::steady_clock::now();
          if (profile_costs_) RecordCostSample(0, 0.0, std::chrono::duration<double, std::milli>(t_a1 - t_a0).count());
          sampler.CopyDrawStateFrom(tentative);
          g::TextDecodeStep single;
          single.selections.push_back(std::move(sel0));
          return single;
        }

        std::vector<std::int32_t> forced_gram_chain;
        if (active_tc != nullptr && force_m_ == 0) {
          auto scan_cs = cstate_after_tok0;
          const int max_forced = std::min(max_depth_cap, 8);
          for (int step_f = 0; step_f < max_forced; ++step_f) {
            const auto mptr = active_tc->Allowed(scan_cs);
            const auto small = QueryMaskSmallAllowed(mptr);
            if (small.count == 1 && small.ids[0] >= 0 && static_cast<std::size_t>(small.ids[0]) < V &&
                !tok_->IsStop(static_cast<g::TextRunnerToken>(small.ids[0]))) {
              forced_gram_chain.push_back(small.ids[0]);
              scan_cs = active_tc->vocabulary->Accept(*active_tc->grammar, scan_cs,
                                                      static_cast<sampling::TokenId>(small.ids[0]));
            } else {
              break;
            }
          }
        }

        std::vector<std::int32_t> tree_toks;
        std::vector<int> tree_parents;
        double d_ms = 0.0;
        int best_M = 1;

        if (forced_gram_chain.size() >= 2) {
          if (is_tree_probe) st.ar_probe_next = false;
          best_M = 1 + static_cast<int>(forced_gram_chain.size());
          tree_toks.resize(static_cast<std::size_t>(best_M));
          tree_parents.resize(static_cast<std::size_t>(best_M));
          tree_toks[0] = static_cast<std::int32_t>(tok0);
          tree_parents[0] = -1;
          for (int k = 1; k < best_M; ++k) {
            tree_toks[static_cast<std::size_t>(k)] = forced_gram_chain[static_cast<std::size_t>(k - 1)];
            tree_parents[static_cast<std::size_t>(k)] = k - 1;
          }
        } else {
          const int beam_steps =
              is_tree_probe ? std::min(max_depth_cap, 4) : std::min(max_depth_cap, dflash2_beam_steps_);
          std::vector<dflash2::dflash2_beam_node> beam_pool;
          t_d0 = std::chrono::steady_clock::now();
          engine_->DraftDflash2Tree(st.session(), static_cast<std::int32_t>(tok0), beam_steps, beam_pool);
          t_d1 = std::chrono::steady_clock::now();
          d_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();

          const int pool_n = static_cast<int>(beam_pool.size());
          std::vector<int> node_depth(static_cast<std::size_t>(pool_n), 0);
          std::vector<std::uint8_t> node_legal(static_cast<std::size_t>(pool_n), 1);
          std::vector<sampling::JsonConstraint::State> pool_cstates;
          if (active_tc != nullptr) {
            pool_cstates.resize(static_cast<std::size_t>(pool_n));
            pool_cstates[0] = cstate_after_tok0;
          }

          std::vector<int> ord;
          ord.reserve(static_cast<std::size_t>(std::max(0, pool_n - 1)));
          for (int u = 1; u < pool_n; ++u) {
            const int par = beam_pool[static_cast<std::size_t>(u)].parent;
            if (par < 0 || par >= u || !node_legal[static_cast<std::size_t>(par)]) {
              node_legal[static_cast<std::size_t>(u)] = 0;
              continue;
            }
            node_depth[static_cast<std::size_t>(u)] = node_depth[static_cast<std::size_t>(par)] + 1;
            const auto utok = beam_pool[static_cast<std::size_t>(u)].tok;
            if (utok < 0 || static_cast<std::size_t>(utok) >= V ||
                node_depth[static_cast<std::size_t>(u)] > max_depth_cap) {
              node_legal[static_cast<std::size_t>(u)] = 0;
              continue;
            }
            if (active_tc != nullptr) {
              if (!active_tc->vocabulary->Allows(*active_tc->grammar,
                                                 pool_cstates[static_cast<std::size_t>(par)],
                                                 static_cast<sampling::TokenId>(utok))) {
                node_legal[static_cast<std::size_t>(u)] = 0;
                continue;
              }
              pool_cstates[static_cast<std::size_t>(u)] = active_tc->vocabulary->Accept(
                  *active_tc->grammar, pool_cstates[static_cast<std::size_t>(par)],
                  static_cast<sampling::TokenId>(utok));
            }
            ord.push_back(u);
          }
          std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (beam_pool[static_cast<std::size_t>(a)].cum_lp != beam_pool[static_cast<std::size_t>(b)].cum_lp)
              return beam_pool[static_cast<std::size_t>(a)].cum_lp > beam_pool[static_cast<std::size_t>(b)].cum_lp;
            return a < b;
          });

          constexpr double kTArMs = 21.80;
          const double t_draft_est_ms = 3.85;
          static constexpr double kTTreeVerifyMs[13] = {
              0.0, 21.80, 27.77, 31.31, 36.62, 42.42, 49.07, 55.10, 62.60, 68.00, 73.70, 78.00, 82.00};

          const int max_M = std::min<int>({dflash2_max_m_, static_cast<int>(Engine::kMaxVerify),
                                           1 + static_cast<int>(ord.size())});
          if (force_m_ >= 2 && force_m_ <= max_M) {
            best_M = force_m_;
          } else if (is_tree_probe && max_M >= 3) {
            best_M = 3;
          } else if (max_M >= 2) {
            double best_tps = 1.0 / (t_draft_est_ms + kTArMs);
            double etok = 1.0;
            const double pscale = use_sampled_tree_mode ? (dflash2_pscale_ * 0.94) : dflash2_pscale_;
            for (int m = 2; m <= max_M; ++m) {
              const int u = ord[static_cast<std::size_t>(m - 2)];
              const double p_u = std::min(
                  1.0, pscale * std::exp(dflash2_alpha_ * static_cast<double>(beam_pool[static_cast<std::size_t>(u)].cum_lp)));
              etok += p_u;
              const double tps_m = etok / (t_draft_est_ms + kTTreeVerifyMs[m]);
              if (tps_m > best_tps) {
                best_tps = tps_m;
                best_M = m;
              }
            }
          }

          if (best_M == 1 && active_tc != nullptr && max_depth_cap >= 1) {
            const auto mptr = active_tc->Allowed(cstate_after_tok0);
            const auto small = QueryMaskSmallAllowed(mptr);
            if (small.count >= 1 && small.count <= 3) {
              if (is_tree_probe) st.ar_probe_next = false;
              best_M = 1 + small.count;
              tree_toks.resize(static_cast<std::size_t>(best_M));
              tree_parents.resize(static_cast<std::size_t>(best_M));
              tree_toks[0] = static_cast<std::int32_t>(tok0);
              tree_parents[0] = -1;
              for (int k = 0; k < small.count; ++k) {
                tree_toks[static_cast<std::size_t>(1 + k)] = small.ids[static_cast<std::size_t>(k)];
                tree_parents[static_cast<std::size_t>(1 + k)] = 0;
              }
            }
          }

          if (best_M == 1) {
            const auto t_a0 = std::chrono::steady_clock::now();
            Advance(state, tok0);
            const auto t_a1 = std::chrono::steady_clock::now();
            if (profile_costs_) RecordCostSample(1, d_ms, std::chrono::duration<double, std::milli>(t_a1 - t_a0).count());
            if (tree_cool_ > 0) {
              if (is_tree_probe) {
                st.ar_probe_interval = std::min(48, st.ar_probe_interval * 2);
                st.ar_probe_rem = st.ar_probe_interval;
                st.ar_probe_next = true;
              } else if (++st.consec_reject >= 2) {
                st.ar_probe_interval = (cur_ewma_p < 0.22) ? 20 : std::max(tree_cool_, 4);
                st.ar_probe_rem = st.ar_probe_interval - 1;
                st.ar_probe_next = true;
              }
            }
            sampler.CopyDrawStateFrom(tentative);
            g::TextDecodeStep single;
            single.selections.push_back(std::move(sel0));
            return single;
          }

          if (tree_toks.empty()) {
            if (is_tree_probe) st.ar_probe_next = false;
            std::vector<int> chosen;
            chosen.reserve(static_cast<std::size_t>(best_M));
            chosen.push_back(0);
            for (int k = 0; k < best_M - 1; ++k) chosen.push_back(ord[static_cast<std::size_t>(k)]);
            std::sort(chosen.begin(), chosen.end());
            int pool_to_local[64];
            std::fill(std::begin(pool_to_local), std::end(pool_to_local), -1);
            tree_toks.resize(static_cast<std::size_t>(best_M));
            tree_parents.resize(static_cast<std::size_t>(best_M));
            for (int m = 0; m < best_M; ++m) {
              const int u = chosen[static_cast<std::size_t>(m)];
              pool_to_local[u] = m;
              if (m == 0) {
                tree_toks[0] = static_cast<std::int32_t>(tok0);
                tree_parents[0] = -1;
              } else {
                const int pu = beam_pool[static_cast<std::size_t>(u)].parent;
                const int pl = (pu >= 0 && pu < 64) ? pool_to_local[pu] : -1;
                if (pl < 0 || pl >= m)
                  throw std::runtime_error("inkling2: dflash2 beam tree prefix-closure invariant violated");
                tree_toks[static_cast<std::size_t>(m)] = beam_pool[static_cast<std::size_t>(u)].tok;
                tree_parents[static_cast<std::size_t>(m)] = pl;
              }
            }
          }

          if ((suffix_v2_ || graft_4gram_) && st.history_tokens.size() >= 512 && force_m_ == 0 && best_M >= 2 && best_M + 2 <= dflash2_max_m_) {
            std::vector<std::int32_t> g_ids;
            const int g_max = std::min({3, dflash2_max_m_ - best_M, max_depth_cap});
            if (g_max >= 2 &&
                TryFastIndexedSuffix(st, static_cast<std::int32_t>(tok0), g_max, V, 5, 1, g_ids,
                                     active_tc, cstate_after_tok0) &&
                g_ids.size() >= 2) {
              bool dup_root = false;
              for (int m = 1; m < best_M; ++m) {
                if (tree_parents[static_cast<std::size_t>(m)] == 0 &&
                    tree_toks[static_cast<std::size_t>(m)] == g_ids[0]) {
                  dup_root = true;
                  break;
                }
              }
              if (!dup_root) {
                int par = 0;
                for (const auto gid : g_ids) {
                  const int new_idx = static_cast<int>(tree_toks.size());
                  tree_toks.push_back(gid);
                  tree_parents.push_back(par);
                  par = new_idx;
                }
                best_M = static_cast<int>(tree_toks.size());
              }
            }
          }
        }

        bool is_linear = true;
        for (int m = 1; m < best_M; ++m) {
          if (tree_parents[static_cast<std::size_t>(m)] != m - 1) {
            is_linear = false;
            break;
          }
        }

        step.selections.push_back(std::move(sel0));
        CommitToken(st, tok0);
        tentative.Accept(static_cast<sampling::TokenId>(tok0));
        std::size_t accepted = 1;

        if (use_sampled_tree_mode) {
          std::vector<fast::CompactSampleSummary> c_rows;
          if (false && is_linear && force_m_ == 0) {
            engine_->VerifySeqSampled(st.session(), tree_toks,
                                      static_cast<double>(sampler.config().temperature), c_rows);
            t_v1 = std::chrono::steady_clock::now();
            bool stopped_or_rejected = false;
            for (int j = 0; j < best_M - 1; ++j) {
              if (st.answer_done || ShouldForceEndThinking(st) ||
                  step.selections.size() >= max_tokens || pos0 + accepted >= max_context_ ||
                  st.block == Block::kAfterHeader || st.block == Block::kTool) {
                stopped_or_rejected = true;
                break;
              }
              const sampling::TokenId drawn =
                  SampleSlotTargetExact(j, c_rows[static_cast<std::size_t>(j)], st, tentative);
              const auto dt = static_cast<g::TextRunnerToken>(drawn);
              if (state.stop_at_eos() && tok_->IsStop(dt)) {
                step.stop = true;
                stopped_or_rejected = true;
                break;
              }
              if (dt == static_cast<g::TextRunnerToken>(tree_toks[static_cast<std::size_t>(j + 1)])) {
                g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
                step.selections.push_back(std::move(sel));
                CommitToken(st, dt);
                tentative.Accept(drawn);
                ++accepted;
                ++acc_d;
              } else {
                tentative.DeferSample(drawn);
                stopped_or_rejected = true;
                break;
              }
            }
            if (!stopped_or_rejected && acc_d == static_cast<std::size_t>(best_M - 1) &&
                !st.answer_done && !ShouldForceEndThinking(st) &&
                step.selections.size() < max_tokens && pos0 + accepted < max_context_ &&
                st.block != Block::kAfterHeader && st.block != Block::kTool) {
              const sampling::TokenId bonus = SampleSlotTargetExact(
                  best_M - 1, c_rows[static_cast<std::size_t>(best_M - 1)], st, tentative);
              tentative.DeferSample(bonus);
            }
            engine_->CommitVerifiedFromDevice(st.session(), pos0, accepted, tree_toks.size(), -1);
          } else {
            engine_->VerifyTreeSampled(st.session(), tree_toks, tree_parents,
                                       static_cast<double>(sampler.config().temperature), c_rows);
            t_v1 = std::chrono::steady_clock::now();
            std::vector<int> win_nodes;
            win_nodes.reserve(static_cast<std::size_t>(best_M));
            win_nodes.push_back(0);
            int cur = 0;
            bool stopped_or_rejected = false;
            while (!st.answer_done && !ShouldForceEndThinking(st) &&
                   step.selections.size() < max_tokens && pos0 + accepted < max_context_ &&
                   st.block != Block::kAfterHeader && st.block != Block::kTool) {
              const sampling::TokenId drawn =
                  SampleSlotTargetExact(cur, c_rows[static_cast<std::size_t>(cur)], st, tentative);
              const auto dt = static_cast<g::TextRunnerToken>(drawn);
              if (state.stop_at_eos() && tok_->IsStop(dt)) {
                step.stop = true;
                stopped_or_rejected = true;
                break;
              }
              int match_child = -1;
              for (int m = cur + 1; m < best_M; ++m) {
                if (tree_parents[static_cast<std::size_t>(m)] == cur &&
                    static_cast<g::TextRunnerToken>(tree_toks[static_cast<std::size_t>(m)]) == dt) {
                  match_child = m;
                  break;
                }
              }
              if (match_child < 0) {
                tentative.DeferSample(drawn);
                stopped_or_rejected = true;
                break;
              }
              g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
              step.selections.push_back(std::move(sel));
              CommitToken(st, dt);
              tentative.Accept(drawn);
              win_nodes.push_back(match_child);
              cur = match_child;
              ++accepted;
              ++acc_d;
            }
            if (!stopped_or_rejected && !st.answer_done && !ShouldForceEndThinking(st) &&
                step.selections.size() < max_tokens && pos0 + accepted < max_context_ &&
                st.block != Block::kAfterHeader && st.block != Block::kTool) {
              const sampling::TokenId bonus =
                  SampleSlotTargetExact(cur, c_rows[static_cast<std::size_t>(cur)], st, tentative);
              tentative.DeferSample(bonus);
            }
            engine_->CommitTreeVerifiedFromDevice(st.session(), pos0, win_nodes, -1);
          }
        } else {
          std::vector<std::int32_t> argmax_ids;
          if (false && is_linear && force_m_ == 0) {
            engine_->VerifyBlockGreedy(st.session(), tree_toks, argmax_ids);
            t_v1 = std::chrono::steady_clock::now();
            bool can_next = true;
            for (int j = 0; j < best_M - 1; ++j) {
              if (st.answer_done || ShouldForceEndThinking(st) ||
                  step.selections.size() >= max_tokens || pos0 + accepted >= max_context_ ||
                  st.block == Block::kAfterHeader || st.block == Block::kTool) {
                can_next = false;
                break;
              }
              auto dt = static_cast<g::TextRunnerToken>(argmax_ids[static_cast<std::size_t>(j)]);
              const bool ok_gram =
                  greedy_unconstrained
                      ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))
                      : st.tracked_constraint->vocabulary->Allows(
                            *st.tracked_constraint->grammar, st.shadow_cstate,
                            static_cast<sampling::TokenId>(dt));
              if (!ok_gram) {
                std::vector<float> single_row;
                engine_->FetchVerifiedLogitRow(j, single_row);
                auto csel = SelectFromLogits(st, single_row, state.stop_at_eos(), tentative);
                if (csel.stop) {
                  step.stop = true;
                  can_next = false;
                  break;
                }
                if (csel.token == static_cast<g::TextRunnerToken>(tree_toks[static_cast<std::size_t>(j + 1)])) {
                  dt = csel.token;
                } else {
                  tentative.DeferSample(static_cast<sampling::TokenId>(csel.token));
                  can_next = false;
                  break;
                }
              } else if (state.stop_at_eos() && tok_->IsStop(dt)) {
                step.stop = true;
                can_next = false;
                break;
              }
              if (dt == static_cast<g::TextRunnerToken>(tree_toks[static_cast<std::size_t>(j + 1)])) {
                g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
                step.selections.push_back(std::move(sel));
                CommitToken(st, dt);
                tentative.Accept(static_cast<sampling::TokenId>(dt));
                ++accepted;
                ++acc_d;
              } else {
                tentative.DeferSample(static_cast<sampling::TokenId>(dt));
                can_next = false;
                break;
              }
            }
            const std::int32_t raw_next =
                (accepted - 1 < argmax_ids.size()) ? argmax_ids[accepted - 1] : -1;
            const bool next_gram_ok =
                raw_next >= 0 &&
                (greedy_unconstrained
                     ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next))
                     : st.tracked_constraint->vocabulary->Allows(
                           *st.tracked_constraint->grammar, st.shadow_cstate,
                           static_cast<sampling::TokenId>(raw_next)));
            const std::int32_t next_arg =
                (can_next && next_gram_ok && !st.answer_done && !ShouldForceEndThinking(st) &&
                 st.block != Block::kAfterHeader && st.block != Block::kTool)
                    ? raw_next
                    : -1;
            engine_->CommitVerifiedFromDevice(st.session(), pos0, accepted, tree_toks.size(), next_arg);
          } else {
            engine_->VerifyTreeGreedy(st.session(), tree_toks, tree_parents, argmax_ids);
            t_v1 = std::chrono::steady_clock::now();
            std::vector<int> win_nodes;
            win_nodes.reserve(static_cast<std::size_t>(best_M));
            win_nodes.push_back(0);
            int cur = 0;
            bool can_next = true;
            while (!st.answer_done && !ShouldForceEndThinking(st) &&
                   step.selections.size() < max_tokens && pos0 + accepted < max_context_ &&
                   st.block != Block::kAfterHeader && st.block != Block::kTool) {
              bool has_child = false;
              for (int m = cur + 1; m < best_M; ++m) {
                if (tree_parents[static_cast<std::size_t>(m)] == cur) { has_child = true; break; }
              }
              auto dt = static_cast<g::TextRunnerToken>(argmax_ids[static_cast<std::size_t>(cur)]);
              const bool ok_gram =
                  greedy_unconstrained
                      ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))
                      : st.tracked_constraint->vocabulary->Allows(
                            *st.tracked_constraint->grammar, st.shadow_cstate,
                            static_cast<sampling::TokenId>(dt));
              if (!ok_gram) {
                if (!has_child) { can_next = false; break; }
                std::vector<float> single_row;
                engine_->FetchVerifiedLogitRow(cur, single_row);
                auto csel = SelectFromLogits(st, single_row, state.stop_at_eos(), tentative);
                if (csel.stop) {
                  step.stop = true;
                  can_next = false;
                  break;
                }
                dt = csel.token;
              } else if (state.stop_at_eos() && tok_->IsStop(dt)) {
                step.stop = true;
                can_next = false;
                break;
              }
              int match_child = -1;
              for (int m = cur + 1; m < best_M; ++m) {
                if (tree_parents[static_cast<std::size_t>(m)] == cur &&
                    static_cast<g::TextRunnerToken>(tree_toks[static_cast<std::size_t>(m)]) == dt) {
                  match_child = m;
                  break;
                }
              }
              if (match_child < 0) {
                tentative.DeferSample(static_cast<sampling::TokenId>(dt));
                can_next = false;
                break;
              }
              g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
              step.selections.push_back(std::move(sel));
              CommitToken(st, dt);
              tentative.Accept(static_cast<sampling::TokenId>(dt));
              win_nodes.push_back(match_child);
              cur = match_child;
              ++accepted;
              ++acc_d;
            }
            const int win_last = win_nodes.back();
            const std::int32_t raw_next =
                (static_cast<std::size_t>(win_last) < argmax_ids.size())
                    ? argmax_ids[static_cast<std::size_t>(win_last)]
                    : -1;
            const bool next_gram_ok =
                raw_next >= 0 &&
                (greedy_unconstrained
                     ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next))
                     : st.tracked_constraint->vocabulary->Allows(
                           *st.tracked_constraint->grammar, st.shadow_cstate,
                           static_cast<sampling::TokenId>(raw_next)));
            const std::int32_t next_arg =
                (can_next && next_gram_ok && !st.answer_done && !ShouldForceEndThinking(st) &&
                 st.block != Block::kAfterHeader && st.block != Block::kTool)
                    ? raw_next
                    : -1;
            engine_->CommitTreeVerifiedFromDevice(st.session(), pos0, win_nodes, next_arg);
          }
        }
        sampler.CopyDrawStateFrom(tentative);

        const double v_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
        if (profile_costs_) RecordCostSample(best_M, d_ms, v_ms);
        const double trials =
            static_cast<double>(std::min<std::size_t>(acc_d + 1, static_cast<std::size_t>(best_M - 1)));
        st.ewma_acc = ewma_gamma_ * st.ewma_acc + static_cast<double>(acc_d);
        st.ewma_trials = ewma_gamma_ * st.ewma_trials + trials;
        const double ewma_rate = st.ewma_acc / std::max(st.ewma_trials, 1e-6);
        const bool low_ewma = (ewma_rate < dflash2_cool_thr_);
        if (tree_cool_ > 0 && force_m_ == 0) {
          if (is_tree_probe) {
            if (acc_d == 0 || low_ewma) {
              st.ar_probe_interval = std::min(48, st.ar_probe_interval * 2);
              st.ar_probe_rem = st.ar_probe_interval;
              st.ar_probe_next = true;
            } else {
              st.ar_probe_interval = std::max(tree_cool_, 4);
              st.consec_reject = 0;
            }
          } else if (low_ewma && acc_d <= 1) {
            st.ar_probe_interval = (ewma_rate < 0.22) ? 20 : std::max(tree_cool_, 4);
            st.ar_probe_rem = st.ar_probe_interval - 1;
            st.ar_probe_next = true;
          } else if (acc_d > 0) {
            st.consec_reject = 0;
            st.ar_probe_interval = std::max(tree_cool_, 4);
          }
        }
        step.draft_rounds = 1;
        step.draft_tokens = static_cast<std::size_t>(best_M - 1);
        step.draft_accepted_tokens = acc_d;
      } else {
        // Fallback linear chain (e.g. logprobs enabled or INKLING2_DFLASH2_TREE=0)
        if (lookup_enabled_ &&
            TryLookupDraft(st, static_cast<std::int32_t>(tok0), 6, max_depth_cap, V, draft_ids)) {
          used_lookup = true;
        } else {
          t_d0 = std::chrono::steady_clock::now();
          engine_->DraftDflash2Greedy(st.session(), static_cast<std::int32_t>(tok0), max_depth_cap, draft_ids);
          t_d1 = std::chrono::steady_clock::now();
        }
        const int n_draft = static_cast<int>(draft_ids.size());
        std::vector<std::int32_t> verify_tokens;
        verify_tokens.reserve(1 + static_cast<std::size_t>(n_draft));
        verify_tokens.push_back(static_cast<std::int32_t>(tok0));
        for (int i = 0; i < n_draft; ++i) {
          if (draft_ids[static_cast<std::size_t>(i)] < 0 ||
              static_cast<std::size_t>(draft_ids[static_cast<std::size_t>(i)]) >= V)
            throw std::runtime_error("inkling2: dflash2 produced invalid token id");
          verify_tokens.push_back(draft_ids[static_cast<std::size_t>(i)]);
        }

        if (greedy_fast) {
          std::vector<std::int32_t> argmax_ids;
          engine_->VerifyBlockGreedy(st.session(), verify_tokens, argmax_ids);
          t_v1 = std::chrono::steady_clock::now();

          step.selections.push_back(std::move(sel0));
          CommitToken(st, tok0);
          tentative.Accept(static_cast<sampling::TokenId>(tok0));
          std::size_t accepted = 1;
          bool can_next = true;

          for (int j = 0; j < n_draft; ++j) {
            if (st.answer_done || ShouldForceEndThinking(st) || step.selections.size() >= max_tokens || pos0 + accepted >= max_context_) break;
            if (st.block == Block::kAfterHeader || st.block == Block::kTool) { can_next = false; break; }
            const auto dt = static_cast<g::TextRunnerToken>(argmax_ids[static_cast<std::size_t>(j)]);
            if (!tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))) { can_next = false; break; }
            const bool stop = state.stop_at_eos() && tok_->IsStop(dt);
            if (stop) {
              step.stop = true;
              can_next = false;
              break;
            }
            if (dt == static_cast<g::TextRunnerToken>(draft_ids[static_cast<std::size_t>(j)])) {
              g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
              step.selections.push_back(std::move(sel));
              CommitToken(st, dt);
              tentative.Accept(static_cast<sampling::TokenId>(dt));
              ++accepted;
              ++acc_d;
            } else {
              tentative.DeferSample(static_cast<sampling::TokenId>(dt));
              break;
            }
          }
          const std::int32_t raw_next =
              (accepted - 1 < argmax_ids.size()) ? argmax_ids[accepted - 1] : -1;
          const std::int32_t next_arg =
              (can_next && raw_next >= 0 && st.block != Block::kAfterHeader && st.block != Block::kTool &&
               tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next)))
                  ? raw_next
                  : -1;
          engine_->CommitVerifiedFromDevice(st.session(), pos0, accepted, verify_tokens.size(), next_arg);
          sampler.CopyDrawStateFrom(tentative);
        } else {
          std::vector<float> all_logits;
          engine_->VerifyBlock(st.session(), verify_tokens, all_logits);
          t_v1 = std::chrono::steady_clock::now();

          step.selections.push_back(std::move(sel0));
          CommitToken(st, tok0);
          tentative.Accept(static_cast<sampling::TokenId>(tok0));
          std::size_t accepted = 1;

          for (int j = 0; j < n_draft; ++j) {
            if (st.answer_done || ShouldForceEndThinking(st) || step.selections.size() >= max_tokens || pos0 + accepted >= max_context_) break;
            const std::span<const float> row(all_logits.data() + static_cast<std::size_t>(j) * V, V);
            auto sel = SelectFromLogits(st, row, state.stop_at_eos(), tentative);
            if (sel.stop) {
              step.stop = true;
              step.terminal_logprobs = std::move(sel.logprobs);
              break;
            }
            if (sel.token == static_cast<g::TextRunnerToken>(draft_ids[static_cast<std::size_t>(j)])) {
              const g::TextRunnerToken dt = sel.token;
              step.selections.push_back(std::move(sel));
              CommitToken(st, dt);
              tentative.Accept(static_cast<sampling::TokenId>(dt));
              ++accepted;
              ++acc_d;
            } else {
              tentative.DeferSample(static_cast<sampling::TokenId>(sel.token));
              break;
            }
          }
          engine_->CommitVerified(st.session(), pos0, accepted, verify_tokens.size(),
                                  all_logits.data() + (accepted - 1) * V);
          sampler.CopyDrawStateFrom(tentative);
        }

        if (used_lookup) {
          step.lookup_tokens = static_cast<std::size_t>(n_draft);
          step.lookup_accepted_tokens = acc_d;
        } else {
          step.draft_rounds = 1;
          step.draft_tokens = static_cast<std::size_t>(n_draft);
          step.draft_accepted_tokens = acc_d;
        }
      }

      if (!used_lookup && dspark_profile_) {
        const double d_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
        const double v_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
        const std::uint64_t r = prof_rounds_.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::uint64_t d_tot =
            prof_drafted_.fetch_add(step.draft_tokens, std::memory_order_relaxed) + step.draft_tokens;
        const std::uint64_t a_tot =
            prof_accepted_.fetch_add(step.draft_accepted_tokens, std::memory_order_relaxed) +
            step.draft_accepted_tokens;
        std::lock_guard<std::mutex> plk(prof_mutex_);
        prof_draft_ms_ += d_ms;
        prof_verify_ms_ += v_ms;
        if (step.stop || (r % 32 == 0)) {
          const double rate =
              d_tot ? (100.0 * static_cast<double>(a_tot) / static_cast<double>(d_tot)) : 0.0;
          const double mean_len = 1.0 + static_cast<double>(a_tot) / static_cast<double>(r);
          std::fprintf(
              stderr,
              "inkling2 dflash2 profile: rounds=%llu drafted=%llu accepted=%llu acc=%.1f%% mean_len=%.2f avg_draft_ms=%.3f avg_verify_ms=%.3f\n",
              static_cast<unsigned long long>(r), static_cast<unsigned long long>(d_tot),
              static_cast<unsigned long long>(a_tot), rate, mean_len, prof_draft_ms_ / r,
              prof_verify_ms_ / r);
        }
      }
      return step;
    }
    // 2. Greedy DSpark Beam Tree + Probability-Priced Dynamic Tree + Cooling
    if (greedy_fast && dspark_tree_) {
      const bool is_tree_probe = (force_m_ == 0 && st.ar_probe_rem == 0 && st.ar_probe_next);
      if (force_m_ == 0 && st.ar_probe_rem > 0) {
        --st.ar_probe_rem;
        const auto t_a0 = std::chrono::steady_clock::now();
        Advance(state, tok0);
        const auto t_a1 = std::chrono::steady_clock::now();
        if (profile_costs_) RecordCostSample(0, 0.0, std::chrono::duration<double, std::milli>(t_a1 - t_a0).count());
        sampler.CopyDrawStateFrom(tentative);
        g::TextDecodeStep single;
        single.selections.push_back(std::move(sel0));
        return single;
      }

      const int beam_steps = is_tree_probe ? std::min(max_d_cap, 3) : std::min(max_d_cap, beam_steps_);
      std::vector<dspark::BeamNode> beam_pool;
      const auto t_d0 = std::chrono::steady_clock::now();
      engine_->DraftTree(st.session(), static_cast<std::int32_t>(tok0), beam_steps, beam_pool);
      const auto t_d1 = std::chrono::steady_clock::now();
      const double d_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();

      const int pool_n = static_cast<int>(beam_pool.size());
      const int max_M = std::min({1 + max_d_cap, tree_max_m_, pool_n});
      std::vector<int> ord;
      ord.reserve(static_cast<std::size_t>(std::max(0, pool_n - 1)));
      for (int u = 1; u < pool_n; ++u) {
        if (beam_pool[u].tok >= 0 && static_cast<std::size_t>(beam_pool[u].tok) < V)
          ord.push_back(u);
      }
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (beam_pool[a].cum_lp != beam_pool[b].cum_lp)
          return beam_pool[a].cum_lp > beam_pool[b].cum_lp;
        return a < b;
      });

      constexpr double kTArMs = 21.80;
      const double t_draft_tree_ms = 2.65 + 0.165 * beam_steps;
      static constexpr double kTTreeVerifyMs[13] = {
          0.0, 21.80, 27.77, 31.31, 36.62, 42.42, 49.07, 55.10, 65.08, 68.00, 73.70, 78.00, 82.00};

      int best_M = 1;
      const int hi_M = std::min<int>(max_M, 1 + static_cast<int>(ord.size()));
      if (force_m_ >= 2 && force_m_ <= hi_M) {
        best_M = force_m_;
      } else if (is_tree_probe && hi_M >= 3) {
        best_M = 3;
      } else if (hi_M >= 2) {
        double best_tps = 1.0 / (t_draft_tree_ms + kTArMs);
        double etok = 1.0;
        for (int m = 2; m <= hi_M; ++m) {
          const int u = ord[static_cast<std::size_t>(m - 2)];
          const double p_u = std::min(1.0, tree_pscale_ * std::exp(tree_alpha_ * static_cast<double>(beam_pool[u].cum_lp)));
          etok += p_u;
          const double tps_m = etok / (t_draft_tree_ms + kTTreeVerifyMs[m]);
          if (tps_m > best_tps) {
            best_tps = tps_m;
            best_M = m;
          }
        }
      }

      if (best_M == 1) {
        const auto t_a0 = std::chrono::steady_clock::now();
        Advance(state, tok0);
        const auto t_a1 = std::chrono::steady_clock::now();
        if (profile_costs_) RecordCostSample(1, d_ms, std::chrono::duration<double, std::milli>(t_a1 - t_a0).count());
        if (tree_cool_ > 0) {
          if (is_tree_probe) {
            st.ar_probe_interval = std::min(16, st.ar_probe_interval * 2);
            st.ar_probe_rem = st.ar_probe_interval;
            st.ar_probe_next = true;
          } else if (++st.consec_reject >= 2) {
            st.ar_probe_interval = std::max(tree_cool_, 4);
            st.ar_probe_rem = st.ar_probe_interval - 1;
            st.ar_probe_next = true;
          }
        }
        sampler.CopyDrawStateFrom(tentative);
        g::TextDecodeStep single;
        single.selections.push_back(std::move(sel0));
        return single;
      }
      if (is_tree_probe) st.ar_probe_next = false;

      std::vector<int> chosen;
      chosen.reserve(static_cast<std::size_t>(best_M));
      chosen.push_back(0);
      for (int k = 0; k < best_M - 1; ++k) chosen.push_back(ord[static_cast<std::size_t>(k)]);
      std::sort(chosen.begin(), chosen.end());
      int pool_to_local[64];
      std::fill(std::begin(pool_to_local), std::end(pool_to_local), -1);
      std::vector<std::int32_t> tree_toks(static_cast<std::size_t>(best_M));
      std::vector<int> tree_parents(static_cast<std::size_t>(best_M));
      for (int m = 0; m < best_M; ++m) {
        const int u = chosen[static_cast<std::size_t>(m)];
        pool_to_local[u] = m;
        if (m == 0) {
          tree_toks[0] = static_cast<std::int32_t>(tok0);
          tree_parents[0] = -1;
        } else {
          const int pu = beam_pool[u].parent;
          const int pl = (pu >= 0 && pu < 64) ? pool_to_local[pu] : -1;
          if (pl < 0 || pl >= m)
            throw std::runtime_error("inkling2: beam tree prefix-closure invariant violated");
          tree_toks[static_cast<std::size_t>(m)] = beam_pool[u].tok;
          tree_parents[static_cast<std::size_t>(m)] = pl;
        }
      }

      // Optional 4-gram branch grafting under root 0 when space permits
      if (graft_4gram_ && force_m_ == 0 && best_M >= 2 && best_M + 2 <= max_M) {
        std::vector<std::int32_t> g_ids;
        const int g_max = std::min(3, max_M - best_M);
        if (TryUnambiguousSuffix(st, static_cast<std::int32_t>(tok0), g_max, V, 4, 4, g_ids) &&
            g_ids.size() >= 2) {
          bool dup_root = false;
          for (int m = 1; m < best_M; ++m) {
            if (tree_parents[static_cast<std::size_t>(m)] == 0 &&
                tree_toks[static_cast<std::size_t>(m)] == g_ids[0]) {
              dup_root = true;
              break;
            }
          }
          if (!dup_root) {
            int par = 0;
            for (const auto gid : g_ids) {
              const int new_idx = static_cast<int>(tree_toks.size());
              tree_toks.push_back(gid);
              tree_parents.push_back(par);
              par = new_idx;
            }
            best_M = static_cast<int>(tree_toks.size());
          }
        }
      }

      bool is_linear = true;
      for (int m = 1; m < best_M; ++m) {
        if (tree_parents[static_cast<std::size_t>(m)] != m - 1) {
          is_linear = false;
          break;
        }
      }

      g::TextDecodeStep step;
      step.selections.push_back(std::move(sel0));
      CommitToken(st, tok0);
      tentative.Accept(static_cast<sampling::TokenId>(tok0));
      std::size_t accepted = 1;
      std::size_t acc_d = 0;
      std::vector<std::int32_t> argmax_ids;
      std::chrono::steady_clock::time_point t_v1;

      if (is_linear && force_m_ == 0) {
        engine_->VerifyBlockGreedy(st.session(), tree_toks, argmax_ids);
        t_v1 = std::chrono::steady_clock::now();
        bool can_next = true;
        for (int j = 0; j < best_M - 1; ++j) {
          if (st.answer_done || ShouldForceEndThinking(st) || step.selections.size() >= max_tokens || pos0 + accepted >= max_context_) break;
          if (st.block == Block::kAfterHeader || st.block == Block::kTool) { can_next = false; break; }
          const auto dt = static_cast<g::TextRunnerToken>(argmax_ids[static_cast<std::size_t>(j)]);
          if (!tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))) { can_next = false; break; }
          if (state.stop_at_eos() && tok_->IsStop(dt)) {
            step.stop = true;
            can_next = false;
            break;
          }
          if (dt == static_cast<g::TextRunnerToken>(tree_toks[static_cast<std::size_t>(j + 1)])) {
            g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
            step.selections.push_back(std::move(sel));
            CommitToken(st, dt);
            tentative.Accept(static_cast<sampling::TokenId>(dt));
            ++accepted;
            ++acc_d;
          } else {
            tentative.DeferSample(static_cast<sampling::TokenId>(dt));
            break;
          }
        }
        const std::int32_t raw_next =
            (accepted - 1 < argmax_ids.size()) ? argmax_ids[accepted - 1] : -1;
        const std::int32_t next_arg =
            (can_next && raw_next >= 0 && st.block != Block::kAfterHeader && st.block != Block::kTool &&
             tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next)))
                ? raw_next
                : -1;
        engine_->CommitVerifiedFromDevice(st.session(), pos0, accepted, tree_toks.size(), next_arg);
      } else {
        engine_->VerifyTreeGreedy(st.session(), tree_toks, tree_parents, argmax_ids);
        t_v1 = std::chrono::steady_clock::now();
        std::vector<int> win_nodes;
        win_nodes.reserve(static_cast<std::size_t>(best_M));
        win_nodes.push_back(0);
        int cur = 0;
        bool can_next = true;
        while (!st.answer_done && !ShouldForceEndThinking(st) && step.selections.size() < max_tokens &&
               pos0 + accepted < max_context_ &&
               st.block != Block::kAfterHeader && st.block != Block::kTool) {
          const auto dt = static_cast<g::TextRunnerToken>(argmax_ids[static_cast<std::size_t>(cur)]);
          if (!tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))) { can_next = false; break; }
          if (state.stop_at_eos() && tok_->IsStop(dt)) {
            step.stop = true;
            can_next = false;
            break;
          }
          int match_child = -1;
          for (int m = cur + 1; m < best_M; ++m) {
            if (tree_parents[static_cast<std::size_t>(m)] == cur &&
                static_cast<g::TextRunnerToken>(tree_toks[static_cast<std::size_t>(m)]) == dt) {
              match_child = m;
              break;
            }
          }
          if (match_child < 0) {
            tentative.DeferSample(static_cast<sampling::TokenId>(dt));
            break;
          }
          g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
          step.selections.push_back(std::move(sel));
          CommitToken(st, dt);
          tentative.Accept(static_cast<sampling::TokenId>(dt));
          win_nodes.push_back(match_child);
          cur = match_child;
          ++accepted;
          ++acc_d;
        }
        const int win_last = win_nodes.back();
        const std::int32_t raw_next =
            (static_cast<std::size_t>(win_last) < argmax_ids.size()) ? argmax_ids[static_cast<std::size_t>(win_last)] : -1;
        const std::int32_t next_arg =
            (can_next && raw_next >= 0 && st.block != Block::kAfterHeader && st.block != Block::kTool &&
             tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next)))
                ? raw_next
                : -1;
        engine_->CommitTreeVerifiedFromDevice(st.session(), pos0, win_nodes, next_arg);
      }
      sampler.CopyDrawStateFrom(tentative);
      const double v_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
      if (profile_costs_) RecordCostSample(best_M, d_ms, v_ms);
      const double trials =
          static_cast<double>(std::min<std::size_t>(acc_d + 1, static_cast<std::size_t>(best_M - 1)));
      st.ewma_acc = ewma_gamma_ * st.ewma_acc + static_cast<double>(acc_d);
      st.ewma_trials = ewma_gamma_ * st.ewma_trials + trials;
      const double ewma_rate = st.ewma_acc / std::max(st.ewma_trials, 1e-6);
      const bool low_ewma = (ewma_rate < tree_cool_thr_);
      if (tree_cool_ > 0 && force_m_ == 0) {
        if (is_tree_probe) {
          if (acc_d == 0 || low_ewma) {
            st.ar_probe_interval = std::min(32, st.ar_probe_interval * 2);
            st.ar_probe_rem = st.ar_probe_interval;
            st.ar_probe_next = true;
          } else {
            st.ar_probe_interval = std::max(tree_cool_, 4);
            st.consec_reject = 0;
          }
        } else if (low_ewma && acc_d <= 1) {
          st.ar_probe_interval = std::max(tree_cool_, 4);
          st.ar_probe_rem = st.ar_probe_interval - 1;
          st.ar_probe_next = true;
        } else if (acc_d > 0) {
          st.consec_reject = 0;
          st.ar_probe_interval = std::max(tree_cool_, 4);
        }
      }
      step.draft_rounds = 1;
      step.draft_tokens = static_cast<std::size_t>(best_M - 1);
      step.draft_accepted_tokens = acc_d;
      if (dspark_profile_) {
        const std::uint64_t r = prof_rounds_.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::uint64_t d_tot =
            prof_drafted_.fetch_add(step.draft_tokens, std::memory_order_relaxed) + step.draft_tokens;
        const std::uint64_t a_tot =
            prof_accepted_.fetch_add(step.draft_accepted_tokens, std::memory_order_relaxed) +
            step.draft_accepted_tokens;
        std::lock_guard<std::mutex> plk(prof_mutex_);
        prof_draft_ms_ += d_ms;
        prof_verify_ms_ += v_ms;
        if (step.stop || (r % 32 == 0)) {
          const double rate =
              d_tot ? (100.0 * static_cast<double>(a_tot) / static_cast<double>(d_tot)) : 0.0;
          std::fprintf(stderr,
                       "inkling2 dspark-tree profile: rounds=%llu drafted=%llu accepted=%llu acc=%.1f%% avg_draft_ms=%.3f avg_verify_ms=%.3f\n",
                       static_cast<unsigned long long>(r), static_cast<unsigned long long>(d_tot),
                       static_cast<unsigned long long>(a_tot), rate, prof_draft_ms_ / r,
                       prof_verify_ms_ / r);
        }
      }
      return step;
    }

    // 3. Legacy / non-greedy DSpark chain path (temperature > 0 or logprobs > 0)
    std::vector<std::int32_t> legacy_draft_ids;
    bool is_probe = false;
    int chosen_d = max_d_cap;
    bool want_ar = false;
    bool need_set_ar_window = false;
    if (dspark_adapt_) {
      if (st.ar_probe_rem > 0) {
        want_ar = true;
      } else if (st.ar_probe_next) {
        chosen_d = std::min(2, max_d_cap);
        is_probe = true;
      } else {
        chosen_d = ChooseDsparkDepth(st, max_d_cap);
        if (chosen_d == 0) {
          want_ar = true;
          need_set_ar_window = true;
        }
      }
    }

    auto t_d0 = std::chrono::steady_clock::now();
    auto t_d1 = t_d0;
    const int lk_min_gram = want_ar ? 4 : 6;
    const int lk_max_out = want_ar ? std::min(max_d_cap, 3) : max_d_cap;
    if (lookup_enabled_ &&
        TryLookupDraft(st, static_cast<std::int32_t>(sel0.token), lk_min_gram, lk_max_out, V,
                       draft_ids)) {
      used_lookup = true;
    } else if (want_ar) {
      if (need_set_ar_window) {
        st.ar_probe_rem = st.ar_probe_interval - 1;
        st.ar_probe_next = true;
      } else {
        --st.ar_probe_rem;
      }
      Advance(state, sel0.token);
      sampler.CopyDrawStateFrom(tentative);
      g::TextDecodeStep single;
      single.selections.push_back(std::move(sel0));
      return single;
    } else {
      if (is_probe) st.ar_probe_next = false;
      t_d0 = std::chrono::steady_clock::now();
      engine_->DraftTokens(st.session(), static_cast<std::int32_t>(sel0.token), chosen_d, draft_ids);
      t_d1 = std::chrono::steady_clock::now();
    }

    const int n_draft = static_cast<int>(draft_ids.size());
    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(1 + static_cast<std::size_t>(n_draft));
    verify_tokens.push_back(static_cast<std::int32_t>(sel0.token));
    for (int i = 0; i < n_draft; ++i) {
      if (draft_ids[i] < 0 || static_cast<std::size_t>(draft_ids[i]) >= V)
        throw std::runtime_error("inkling2: speculative engine produced invalid token id");
      verify_tokens.push_back(draft_ids[i]);
    }

    g::TextDecodeStep step;
    std::chrono::steady_clock::time_point t_v1;
    std::size_t acc_d = 0;

    if (greedy_fast) {
      std::vector<std::int32_t> argmax_ids;
      engine_->VerifyBlockGreedy(st.session(), verify_tokens, argmax_ids);
      t_v1 = std::chrono::steady_clock::now();

      step.selections.push_back(std::move(sel0));
      CommitToken(st, tok0);
      tentative.Accept(static_cast<sampling::TokenId>(tok0));
      std::size_t accepted = 1;
      bool can_next = true;

      for (int j = 0; j < n_draft; ++j) {
        if (st.answer_done || ShouldForceEndThinking(st) || step.selections.size() >= max_tokens || pos0 + accepted >= max_context_) break;
        if (st.block == Block::kAfterHeader || st.block == Block::kTool) { can_next = false; break; }
        const auto dt = static_cast<g::TextRunnerToken>(argmax_ids[static_cast<std::size_t>(j)]);
        if (!tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))) { can_next = false; break; }
        const bool stop = state.stop_at_eos() && tok_->IsStop(dt);
        if (stop) {
          step.stop = true;
          can_next = false;
          break;
        }
        if (dt == static_cast<g::TextRunnerToken>(draft_ids[j])) {
          g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
          step.selections.push_back(std::move(sel));
          CommitToken(st, dt);
          tentative.Accept(static_cast<sampling::TokenId>(dt));
          ++accepted;
          ++acc_d;
        } else {
          tentative.DeferSample(static_cast<sampling::TokenId>(dt));
          break;
        }
      }
      const std::int32_t raw_next =
          (accepted - 1 < argmax_ids.size()) ? argmax_ids[accepted - 1] : -1;
      const std::int32_t next_arg =
          (can_next && raw_next >= 0 && st.block != Block::kAfterHeader && st.block != Block::kTool &&
           tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next)))
              ? raw_next
              : -1;
      engine_->CommitVerifiedFromDevice(st.session(), pos0, accepted, verify_tokens.size(), next_arg);
      sampler.CopyDrawStateFrom(tentative);
    } else {
      std::vector<float> all_logits;
      engine_->VerifyBlock(st.session(), verify_tokens, all_logits);
      t_v1 = std::chrono::steady_clock::now();

      step.selections.push_back(std::move(sel0));
      CommitToken(st, tok0);
      tentative.Accept(static_cast<sampling::TokenId>(tok0));
      std::size_t accepted = 1;

      for (int j = 0; j < n_draft; ++j) {
        if (st.answer_done || ShouldForceEndThinking(st) || step.selections.size() >= max_tokens || pos0 + accepted >= max_context_) break;
        const std::span<const float> row(all_logits.data() + static_cast<std::size_t>(j) * V, V);
        auto sel = SelectFromLogits(st, row, state.stop_at_eos(), tentative);
        if (sel.stop) {
          step.stop = true;
          step.terminal_logprobs = std::move(sel.logprobs);
          break;
        }
        if (sel.token == static_cast<g::TextRunnerToken>(draft_ids[j])) {
          const g::TextRunnerToken dt = sel.token;
          step.selections.push_back(std::move(sel));
          CommitToken(st, dt);
          tentative.Accept(static_cast<sampling::TokenId>(dt));
          ++accepted;
          ++acc_d;
        } else {
          tentative.DeferSample(static_cast<sampling::TokenId>(sel.token));
          break;
        }
      }
      engine_->CommitVerified(st.session(), pos0, accepted, verify_tokens.size(),
                              all_logits.data() + (accepted - 1) * V);
      sampler.CopyDrawStateFrom(tentative);
    }

    if (used_lookup) {
      step.lookup_tokens = static_cast<std::size_t>(n_draft);
      step.lookup_accepted_tokens = acc_d;
    } else {
      step.draft_rounds = 1;
      step.draft_tokens = static_cast<std::size_t>(n_draft);
      step.draft_accepted_tokens = acc_d;
      if (dspark_adapt_) {
        const double trials =
            static_cast<double>(std::min<std::size_t>(acc_d + 1, static_cast<std::size_t>(n_draft)));
        st.ewma_acc = ewma_gamma_ * st.ewma_acc + static_cast<double>(acc_d);
        st.ewma_trials = ewma_gamma_ * st.ewma_trials + trials;
        if (is_probe) {
          if (acc_d == 0 || ChooseDsparkDepth(st, max_d_cap) == 0) {
            st.ar_probe_interval = std::min(32, st.ar_probe_interval * 2);
            st.ar_probe_rem = st.ar_probe_interval;
            st.ar_probe_next = true;
          } else {
            st.ar_probe_interval = 8;
          }
        }
      }
      if (dspark_profile_) {
        const double d_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
        const double v_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
        const std::uint64_t r = prof_rounds_.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::uint64_t d_tot =
            prof_drafted_.fetch_add(step.draft_tokens, std::memory_order_relaxed) + step.draft_tokens;
        const std::uint64_t a_tot =
            prof_accepted_.fetch_add(step.draft_accepted_tokens, std::memory_order_relaxed) +
            step.draft_accepted_tokens;
        std::lock_guard<std::mutex> plk(prof_mutex_);
        prof_draft_ms_ += d_ms;
        prof_verify_ms_ += v_ms;
        if (step.stop || (r % 32 == 0)) {
          const double rate =
              d_tot ? (100.0 * static_cast<double>(a_tot) / static_cast<double>(d_tot)) : 0.0;
          std::fprintf(stderr,
                       "inkling2 dspark profile: rounds=%llu drafted=%llu accepted=%llu acc=%.1f%% avg_draft_ms=%.3f avg_verify_ms=%.3f\n",
                       static_cast<unsigned long long>(r), static_cast<unsigned long long>(d_tot),
                       static_cast<unsigned long long>(a_tot), rate, prof_draft_ms_ / r,
                       prof_verify_ms_ / r);
        }
      }
    }
    return step;
  }
  void Advance(g::TextRunnerState& state, g::TextRunnerToken token) const override {
    auto& st = Require(state);
    const std::int32_t id = static_cast<std::int32_t>(token);
    engine_->Forward(st.session(), std::span<const std::int32_t>(&id, 1));
    CommitToken(st, token);
  }
  void CommitToken(Inkling2State& st, g::TextRunnerToken token) const {
    if (st.block == Block::kThinking) {
      if (token == t_end_message_) {
        st.reasoning_budget_done = true;
        st.reasoning_last_partial_utf8 = false;
      } else {
        ++st.reasoning_tokens_used;
        st.reasoning_last_partial_utf8 =
            (token < partial_utf8_.size()) ? partial_utf8_[token] : false;
      }
    }
    st.PushHistoryToken(static_cast<std::int32_t>(token));
    if (st.tracked_constraint != nullptr) {
      st.shadow_cstate = st.tracked_constraint->vocabulary->Accept(
          *st.tracked_constraint->grammar, st.shadow_cstate, static_cast<sampling::TokenId>(token));
      ++st.shadow_cstate_pos;
    }
    if (st.answer_only && st.block == Block::kText && token == t_end_message_) st.answer_done = true;
    if (token == t_header_) st.call_prefix.clear();
    else if ((st.block == Block::kAfterHeader || st.block == Block::kTool) && token != t_invoke_)
      st.call_prefix.push_back(token);
    st.block = NextBlock(st.block, token);
  }
  /// One token for each of several sessions in a single weight pass (Engine::DecodeBatch).
  void AdvanceBatch(std::span<const g::TextRunnerAdvance> advances) const override {
    if (advances.size() < 2 || advances.size() > Engine::kMaxDecodeBatch) {
      g::TextModelRunner::AdvanceBatch(advances);
      return;
    }
    std::vector<Inkling2State*> states;
    std::vector<Session*> sessions;
    std::vector<std::int32_t> ids;
    for (const auto& a : advances) {
      states.push_back(&Require(a.state.get()));
      sessions.push_back(&states.back()->session());
      ids.push_back(static_cast<std::int32_t>(a.token));
    }
    try {
      engine_->DecodeBatch(sessions, ids);
    } catch (...) {
      // A failed step leaves the sessions unchanged or half-advanced: report it to every lane.
      for (const auto& a : advances) {
        if (a.failure != nullptr) *a.failure = std::current_exception();
        else throw;
      }
      return;
    }
    for (std::size_t i = 0; i < advances.size(); ++i) CommitToken(*states[i], advances[i].token);
  }

  /// Joint-Roofline batched speculative decoding across 2..4 concurrent sessions (VerifyForest / DecodeN).
  [[nodiscard]] std::vector<g::TextDecodeStep> DecodeBatch(
      std::span<const g::TextRunnerDecode> decodes) const override {
    const std::size_t n_lanes = decodes.size();
    if (n_lanes < 2 || n_lanes > Engine::kMaxDecodeBatch ||
        !engine_->has_dflash2() || !engine_->batch_capable() || !dflash2_batch_) {
      return g::TextModelRunner::DecodeBatch(decodes);
    }

    enum class BatchLaneMode { kInactive, kSingle, kGreedyTree, kSampledTree, kSampledChain };
    struct BatchLane {
      Inkling2State* st = nullptr;
      std::size_t max_tokens = 0;
      std::size_t pos0 = 0;
      std::optional<sampling::SamplerState> tentative;
      BatchLaneMode mode = BatchLaneMode::kInactive;
      bool greedy_unconstrained = false;
      bool has_constraint = false;
      bool greedy_fast = false;
      bool is_probe = false;
      bool force_end_think = false;
      bool tree_skipped = false;
      bool used_lookup = false;
      bool used_forced_gram = false;
      g::TextDecodeSelection sel0{};
      double ewma_p = 0.5;
      int cap = 0;
      int chosen_draft = 0;
      int slot_base = 0;
      std::vector<std::int32_t> prebuilt_chain;
      std::vector<std::int32_t> small_branch;
      std::vector<dflash2::dflash2_beam_node> beam_pool;
      std::vector<int> ord;
      std::vector<dflash2_proposal> proposals;
      std::vector<double> cand_probs;
      std::vector<std::int32_t> tokens;
      std::vector<int> parents;
      std::vector<int> win_nodes;
    };

    std::vector<g::TextDecodeStep> steps(n_lanes);
    std::vector<BatchLane> lanes(n_lanes);
    std::size_t active_count = 0;

    // Phase 1: per-lane sel0 selection & speculative/budget eligibility
    for (std::size_t i = 0; i < n_lanes; ++i) {
      auto& st = Require(decodes[i].state.get());
      auto& lane = lanes[i];
      lane.st = &st;
      lane.max_tokens = decodes[i].max_tokens;
      lane.pos0 = st.session().position();
      if (lane.max_tokens == 0 || lane.pos0 >= max_context_ || st.answer_done) {
        steps[i].stop = true;
        steps[i].execution_plan = {.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1};
        continue;
      }

      auto& orig_sampler = decodes[i].sampler.get();
      EnsureConstraintSynced(st, orig_sampler);
      lane.tentative.emplace(orig_sampler);
      auto& tentative = *lane.tentative;
      const bool has_constraint = orig_sampler.NeedsConstraintMask() && st.tracked_constraint != nullptr;
      const bool greedy_unconstrained =
          gpu_argmax_ && !orig_sampler.config().logprobs.has_value() &&
          orig_sampler.config().temperature == 0.0F && !orig_sampler.config().penalties_enabled() &&
          !orig_sampler.ForcedToken().has_value() && !orig_sampler.NeedsConstraintMask() &&
          st.block != Block::kAfterHeader && st.block != Block::kTool;
      const bool greedy_fast =
          greedy_unconstrained ||
          (constrained_spec_ && gpu_argmax_ && !orig_sampler.config().logprobs.has_value() &&
           orig_sampler.config().temperature == 0.0F && !orig_sampler.config().penalties_enabled() &&
           !orig_sampler.ForcedToken().has_value() && has_constraint &&
           st.block != Block::kAfterHeader && st.block != Block::kTool);
      lane.greedy_unconstrained = greedy_unconstrained;
      lane.has_constraint = has_constraint;
      lane.greedy_fast = greedy_fast;
      lane.ewma_p = std::clamp(st.ewma_acc / std::max(st.ewma_trials, 1e-6), 0.05, 0.95);

      const auto ds0 = tentative.SaveDrawState();
      if (ShouldForceEndThinking(st)) {
        if (ds0.pending.has_value()) tentative.RestoreDrawState({ds0.rng, std::nullopt});
        const g::TextRunnerToken tok = t_end_message_;
        lane.sel0 = {.stop = false,
                     .token = tok,
                     .piece = Piece(st.block, tok),
                     .logprobs = sampling::CollectLogprobs(
                         st.session().logits(), tok, orig_sampler.config().logprobs)};
        lane.force_end_think = true;
      } else if (ds0.pending.has_value() && !orig_sampler.config().logprobs.has_value() &&
                 st.block != Block::kAfterHeader && st.block != Block::kTool) {
        const auto tok = static_cast<g::TextRunnerToken>(*ds0.pending);
        tentative.RestoreDrawState({ds0.rng, std::nullopt});
        const bool stop = st.stop_at_eos() && tok_->IsStop(tok);
        lane.sel0 = {.stop = stop,
                     .token = tok,
                     .piece = stop ? std::string{} : Piece(st.block, tok),
                     .logprobs = std::nullopt};
      } else if (greedy_fast && !ds0.pending.has_value() &&
                 st.session().last_argmax_pos() == lane.pos0 && st.session().last_argmax() >= 0 &&
                 (greedy_unconstrained
                      ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(st.session().last_argmax()))
                      : st.tracked_constraint->vocabulary->Allows(
                            *st.tracked_constraint->grammar, st.shadow_cstate,
                            static_cast<sampling::TokenId>(st.session().last_argmax())))) {
        const auto tok = static_cast<g::TextRunnerToken>(st.session().last_argmax());
        const bool stop = st.stop_at_eos() && tok_->IsStop(tok);
        lane.sel0 = {.stop = stop,
                     .token = tok,
                     .piece = stop ? std::string{} : Piece(st.block, tok),
                     .logprobs = std::nullopt};
      } else {
        lane.sel0 = SelectFromLogits(st, st.session().logits(), st.stop_at_eos(), tentative);
      }

      if (lane.sel0.stop) {
        orig_sampler.CopyDrawStateFrom(tentative);
        steps[i].stop = true;
        steps[i].terminal_logprobs = std::move(lane.sel0.logprobs);
        steps[i].execution_plan = {.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1};
        continue;
      }

      ++active_count;
      const bool answer_only_end =
          (st.answer_only && st.block == Block::kText && lane.sel0.token == t_end_message_);
      const auto rem_think = RemainingThinkingBudget(st);
      const bool think_exhausted = (rem_think.has_value() && *rem_think <= 1);
      const bool can_spec =
          !lane.force_end_think && !think_exhausted &&
          st.session().dflash2_ready() && lane.pos0 > 0 && !answer_only_end &&
          lane.max_tokens >= 2 && (max_context_ - lane.pos0) >= 2;
      const bool can_rejection =
          can_spec && !greedy_fast && dflash2_rejection_ &&
          tentative.config().temperature > 0.0F && !tentative.ForcedToken().has_value() &&
          (!tentative.NeedsConstraintMask() || (constrained_spec_ && st.tracked_constraint != nullptr)) &&
          !tentative.config().logprobs.has_value() &&
          st.block != Block::kAfterHeader && st.block != Block::kTool;
      const bool use_batch_sampled_tree =
          can_rejection && compact_sample_ && sampled_tree_ && dflash2_tree_ &&
          !tentative.config().penalties_enabled() &&
          (tentative.config().temperature <= 0.35F ||
           (!has_constraint && (tentative.config().temperature <= 0.55F || lane.ewma_p >= sampled_tree_thr_)));

      if (can_spec && greedy_fast && dflash2_tree_) {
        lane.is_probe = (force_m_ == 0 && st.ar_probe_rem == 0 && st.ar_probe_next);
        lane.mode = BatchLaneMode::kGreedyTree;
        lane.cap = static_cast<int>(std::min<std::size_t>(
            {static_cast<std::size_t>(dflash2_max_m_), Engine::kMaxVerify, lane.max_tokens,
             max_context_ - lane.pos0, static_cast<std::size_t>(1 + 9)}));
      } else if (use_batch_sampled_tree) {
        lane.is_probe = (force_m_ == 0 && st.ar_probe_rem == 0 && st.ar_probe_next);
        lane.mode = BatchLaneMode::kSampledTree;
        lane.cap = static_cast<int>(std::min<std::size_t>(
            {static_cast<std::size_t>(dflash2_max_m_), Engine::kMaxVerify, lane.max_tokens,
             max_context_ - lane.pos0, static_cast<std::size_t>(1 + 9)}));
      } else if (can_rejection) {
        lane.is_probe =
            (force_m_ == 0 && dflash2_sample_adapt_ && st.ar_probe_rem == 0 && st.ar_probe_next);
        lane.mode = BatchLaneMode::kSampledChain;
        lane.cap = static_cast<int>(std::min<std::size_t>(
            {static_cast<std::size_t>(1 + dflash2_sample_steps_), Engine::kMaxVerify,
             lane.max_tokens, max_context_ - lane.pos0,
             static_cast<std::size_t>(1 + 9)}));
      } else {
        lane.mode = BatchLaneMode::kSingle;
        lane.cap = 1;
      }

      if (rem_think.has_value() && lane.mode != BatchLaneMode::kSingle) {
        lane.cap = std::min<int>(lane.cap, static_cast<int>(std::max<std::size_t>(1, *rem_think)));
      }
    }

    if (active_count == 0) return steps;

    // Phase 2A: Zero-Draft Forced-Grammar / 32K Suffix Fast-Paths + Pre-Draft EWMA Gate + DFlash2 Draft
    const std::size_t V = engine_->config().n_vocab_text;
    const double min_ewma_g = (active_count == 2) ? 0.36 : (active_count == 3) ? 0.46 : 0.54;
    const double min_ewma_s = (active_count == 2) ? 0.40 : (active_count == 3) ? 0.50 : 0.58;
    double draft_ms_total = 0.0;

    for (std::size_t i = 0; i < n_lanes; ++i) {
      auto& lane = lanes[i];
      if (lane.mode == BatchLaneMode::kInactive || lane.mode == BatchLaneMode::kSingle) continue;
      auto& st = *lane.st;
      if (st.suffix_cool_rem > 0) --st.suffix_cool_rem;

      const int max_zero_draft = std::min<int>({lane.cap - 1, (active_count == 2 ? 8 : 6)});
      const int lane_max_d = std::min<int>(
          {lane.cap - 1, (active_count == 2 ? 7 : 5), Dflash2Engine::k_max_draft});
      if (lane_max_d <= 0 && max_zero_draft <= 0) {
        lane.mode = BatchLaneMode::kSingle;
        lane.cap = 1;
        continue;
      }

      const g::TextRunnerToken tok0 = lane.sel0.token;
      const auto* active_tc = (constrained_spec_ && lane.has_constraint) ? st.tracked_constraint : nullptr;
      sampling::JsonConstraint::State cstate_after_tok0 =
          (active_tc != nullptr)
              ? active_tc->vocabulary->Accept(*active_tc->grammar, st.shadow_cstate,
                                              static_cast<sampling::TokenId>(tok0))
              : sampling::JsonConstraint::State{};

      // 2A-1: Zero-Draft Deterministic Forced-Token Grammar Fast-Forward (0 ms draft, 100% legal)
      if (active_tc != nullptr && force_m_ == 0 && max_zero_draft >= 1 &&
          (lane.mode == BatchLaneMode::kGreedyTree || lane.mode == BatchLaneMode::kSampledTree)) {
        auto scan_cs = cstate_after_tok0;
        for (int step_f = 0; step_f < max_zero_draft; ++step_f) {
          const auto mptr = active_tc->Allowed(scan_cs);
          const auto small = QueryMaskSmallAllowed(mptr);
          if (small.count == 1 && small.ids[0] >= 0 && static_cast<std::size_t>(small.ids[0]) < V &&
              !tok_->IsStop(static_cast<g::TextRunnerToken>(small.ids[0]))) {
            lane.prebuilt_chain.push_back(small.ids[0]);
            scan_cs = active_tc->vocabulary->Accept(*active_tc->grammar, scan_cs,
                                                    static_cast<sampling::TokenId>(small.ids[0]));
          } else {
            break;
          }
        }
        if (!lane.prebuilt_chain.empty()) {
          lane.used_forced_gram = true;
          lane.cand_probs.assign(lane.prebuilt_chain.size(), 1.0);
          continue;
        }
      }

      // 2A-2: Zero-Draft 32K Indexed Unambiguous Suffix Fast-Path (0 ms draft!)
      const int batch_suf_cap = std::min(max_zero_draft, 5);
      const int batch_suf_min_gram = (active_tc != nullptr) ? 6 : 16;
      const int batch_suf_min_len = (active_tc != nullptr) ? 3 : 4;
      const bool can_lane_suffix =
          (suffix_v2_ || suffix_fast_) && st.suffix_cool_rem == 0 && batch_suf_cap >= batch_suf_min_len &&
          force_m_ == 0 &&
          (lane.mode == BatchLaneMode::kGreedyTree || lane.mode == BatchLaneMode::kSampledTree);
      if (can_lane_suffix) {
        std::vector<std::int32_t> suf_ids;
        if (TryFastIndexedSuffix(st, static_cast<std::int32_t>(tok0), batch_suf_cap, V,
                                 batch_suf_min_gram, 1, suf_ids, active_tc, cstate_after_tok0) &&
            static_cast<int>(suf_ids.size()) >= batch_suf_min_len) {
          if (lane.mode == BatchLaneMode::kSampledChain) lane.mode = BatchLaneMode::kSampledTree;
          lane.prebuilt_chain = std::move(suf_ids);
          lane.used_lookup = true;
          lane.cand_probs.reserve(lane.prebuilt_chain.size());
          double surv = 1.0;
          for (std::size_t k = 0; k < lane.prebuilt_chain.size(); ++k) {
            surv *= 0.80;
            lane.cand_probs.push_back(surv);
          }
          continue;
        }
      }

      if (lane_max_d <= 0) {
        lane.mode = BatchLaneMode::kSingle;
        lane.cap = 1;
        continue;
      }

      // 2A-3: Cooldown & Pre-Draft EWMA Gate before spending GPU DraftDflash2 ms
      if (force_m_ == 0 && st.ar_probe_rem > 0 &&
          (lane.mode == BatchLaneMode::kGreedyTree || lane.mode == BatchLaneMode::kSampledTree ||
           dflash2_sample_adapt_)) {
        --st.ar_probe_rem;
        lane.mode = BatchLaneMode::kSingle;
        lane.cap = 1;
        continue;
      }
      if (force_m_ == 0 && !lane.is_probe) {
        const double eff_min_g = (active_tc != nullptr) ? (min_ewma_g * 0.72) : min_ewma_g;
        const bool is_tree_m =
            (lane.mode == BatchLaneMode::kGreedyTree || lane.mode == BatchLaneMode::kSampledTree);
        if ((is_tree_m && lane.ewma_p < eff_min_g) ||
            (lane.mode == BatchLaneMode::kSampledChain && lane.ewma_p < min_ewma_s)) {
          lane.mode = BatchLaneMode::kSingle;
          lane.cap = 1;
          st.ar_probe_interval = std::clamp(st.ar_probe_interval, 6, 16);
          st.ar_probe_rem = st.ar_probe_interval - 1;
          st.ar_probe_next = true;
          continue;
        }
      }

      const auto t_d0 = std::chrono::steady_clock::now();
      if (lane.mode == BatchLaneMode::kGreedyTree || lane.mode == BatchLaneMode::kSampledTree) {
        const int beam_steps =
            lane.is_probe ? std::min(lane_max_d, 3) : std::min(lane_max_d, dflash2_beam_steps_);
        engine_->DraftDflash2Tree(st.session(), static_cast<std::int32_t>(tok0), beam_steps, lane.beam_pool);
        const int pool_n = static_cast<int>(lane.beam_pool.size());
        std::vector<int> node_depth(static_cast<std::size_t>(pool_n), 0);
        std::vector<std::uint8_t> node_legal(static_cast<std::size_t>(pool_n), 1);
        std::vector<sampling::JsonConstraint::State> pool_cstates;
        if (active_tc != nullptr) {
          pool_cstates.resize(static_cast<std::size_t>(pool_n));
          if (pool_n > 0) pool_cstates[0] = cstate_after_tok0;
        }
        lane.ord.reserve(static_cast<std::size_t>(std::max(0, pool_n - 1)));
        for (int u = 1; u < pool_n; ++u) {
          const int par = lane.beam_pool[static_cast<std::size_t>(u)].parent;
          if (par < 0 || par >= u || !node_legal[static_cast<std::size_t>(par)]) {
            node_legal[static_cast<std::size_t>(u)] = 0;
            continue;
          }
          node_depth[static_cast<std::size_t>(u)] = node_depth[static_cast<std::size_t>(par)] + 1;
          const std::int32_t utok = lane.beam_pool[static_cast<std::size_t>(u)].tok;
          if (utok < 0 || static_cast<std::size_t>(utok) >= V || node_depth[static_cast<std::size_t>(u)] > lane_max_d) {
            node_legal[static_cast<std::size_t>(u)] = 0;
            continue;
          }
          if (active_tc != nullptr) {
            if (!active_tc->vocabulary->Allows(*active_tc->grammar, pool_cstates[static_cast<std::size_t>(par)],
                                               static_cast<sampling::TokenId>(utok))) {
              node_legal[static_cast<std::size_t>(u)] = 0;
              continue;
            }
            pool_cstates[static_cast<std::size_t>(u)] = active_tc->vocabulary->Accept(
                *active_tc->grammar, pool_cstates[static_cast<std::size_t>(par)],
                static_cast<sampling::TokenId>(utok));
          }
          lane.ord.push_back(u);
        }
        std::sort(lane.ord.begin(), lane.ord.end(), [&](int a, int b) {
          if (lane.beam_pool[static_cast<std::size_t>(a)].cum_lp !=
              lane.beam_pool[static_cast<std::size_t>(b)].cum_lp)
            return lane.beam_pool[static_cast<std::size_t>(a)].cum_lp >
                   lane.beam_pool[static_cast<std::size_t>(b)].cum_lp;
          return a < b;
        });
        const double pscale =
            (lane.mode == BatchLaneMode::kSampledTree) ? (dflash2_pscale_ * 0.94) : dflash2_pscale_;
        const int max_cand = std::min<int>(lane_max_d, static_cast<int>(lane.ord.size()));
        lane.cand_probs.reserve(static_cast<std::size_t>(max_cand));
        for (int r = 0; r < max_cand; ++r) {
          const int u = lane.ord[static_cast<std::size_t>(r)];
          const double p_u = std::min(
              1.0, pscale *
                       std::exp(dflash2_alpha_ *
                                static_cast<double>(lane.beam_pool[static_cast<std::size_t>(u)].cum_lp)));
          lane.cand_probs.push_back(p_u);
        }
        if (lane.cand_probs.empty() && active_tc != nullptr && lane_max_d >= 1) {
          const auto mptr = active_tc->Allowed(cstate_after_tok0);
          const auto small = QueryMaskSmallAllowed(mptr);
          if (small.count >= 1 && small.count <= 3) {
            const int take = std::min(small.count, lane_max_d);
            for (int k = 0; k < take; ++k) {
              lane.small_branch.push_back(small.ids[static_cast<std::size_t>(k)]);
              lane.cand_probs.push_back(1.0 / static_cast<double>(small.count));
            }
          }
        }
      } else if (lane.mode == BatchLaneMode::kSampledChain) {
        const int draft_req =
            lane.is_probe ? std::min(lane_max_d, 3) : std::min(lane_max_d, dflash2_sample_steps_);
        std::vector<float> uniforms(static_cast<std::size_t>(draft_req));
        for (int j = 0; j < draft_req; ++j)
          uniforms[static_cast<std::size_t>(j)] = static_cast<float>(lane.tentative->Uniform());
        const float d_top_p = draft_top_p_ ? lane.tentative->config().top_p : 1.0F;
        const float d_min_p = draft_top_p_ ? lane.tentative->config().min_p : 0.0F;
        const float d_pm_thr = draft_top_p_ ? point_mass_thr_ : 0.0F;
        engine_->DraftDflash2Sampled(st.session(), static_cast<std::int32_t>(tok0), draft_req,
                                     lane.tentative->config().temperature, uniforms, lane.proposals,
                                     d_top_p, d_min_p, d_pm_thr);
        double surv = 1.0;
        const int n_prop = static_cast<int>(lane.proposals.size());
        lane.cand_probs.reserve(static_cast<std::size_t>(n_prop));
        for (int k = 0; k < n_prop; ++k) {
          const double q_k = std::clamp(static_cast<double>(lane.proposals[static_cast<std::size_t>(k)].probability), 0.0, 1.0);
          const double p_step = std::min(1.0, 0.65 * q_k + 0.35 * lane.ewma_p);
          surv *= p_step;
          lane.cand_probs.push_back(surv);
        }
      }
      const auto t_d1 = std::chrono::steady_clock::now();
      draft_ms_total += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
    }

    // Phase 2B: Global Joint Roofline Knapsack against Batched AR baseline
    static constexpr double kTBatchArMs[5] = {0.0, 21.80, 30.80, 35.70, 42.00};
    static constexpr double kTTreeVerifyMs[13] = {
        0.0, 21.80, 27.77, 31.31, 36.62, 42.42, 49.07, 55.10, 62.60, 68.00, 73.70, 78.00, 82.00};

    std::vector<int> chosen_k(n_lanes, 0);
    std::vector<int> best_chosen_k(n_lanes, 0);
    int cur_samp_drafts = 0;
    double cur_etok = static_cast<double>(active_count);
    double best_tps = static_cast<double>(active_count) / (draft_ms_total + kTBatchArMs[active_count]);

    for (int step_m = static_cast<int>(active_count) + 1;
         step_m <= static_cast<int>(Engine::kMaxVerify); ++step_m) {
      int best_lane = -1;
      double best_p = -1.0;
      for (std::size_t i = 0; i < n_lanes; ++i) {
        const auto& lane = lanes[i];
        if (lane.mode == BatchLaneMode::kInactive) continue;
        if (chosen_k[i] < static_cast<int>(lane.cand_probs.size()) &&
            1 + chosen_k[i] < lane.cap) {
          const double p_cand = lane.cand_probs[static_cast<std::size_t>(chosen_k[i])];
          if (p_cand > best_p) {
            best_p = p_cand;
            best_lane = static_cast<int>(i);
          }
        }
      }
      if (best_lane < 0) break;
      chosen_k[static_cast<std::size_t>(best_lane)] += 1;
      cur_etok += best_p;
      const auto bm = lanes[static_cast<std::size_t>(best_lane)].mode;
      if (bm == BatchLaneMode::kSampledChain || bm == BatchLaneMode::kSampledTree) {
        ++cur_samp_drafts;
      }
      const double samp_oh =
          (cur_samp_drafts > 0) ? (compact_sample_ ? (0.12 + 0.05 * static_cast<double>(cur_samp_drafts))
                                                   : (1.5 + 0.45 * static_cast<double>(cur_samp_drafts)))
                                : 0.0;
      const double tps_m = cur_etok / (draft_ms_total + kTTreeVerifyMs[step_m] + samp_oh);
      if (tps_m > best_tps) {
        best_tps = tps_m;
        best_chosen_k = chosen_k;
      }
    }

    if (force_m_ >= 2) {
      std::fill(best_chosen_k.begin(), best_chosen_k.end(), 0);
      int budget_left = static_cast<int>(Engine::kMaxVerify) - static_cast<int>(active_count);
      const int target_d = force_m_ - 1;
      for (int r = 0; r < target_d && budget_left > 0; ++r) {
        for (std::size_t i = 0; i < n_lanes && budget_left > 0; ++i) {
          if (lanes[i].mode != BatchLaneMode::kInactive &&
              best_chosen_k[i] < static_cast<int>(lanes[i].cand_probs.size()) &&
              1 + best_chosen_k[i] < lanes[i].cap) {
            ++best_chosen_k[i];
            --budget_left;
          }
        }
      }
    }

    int total_draft_nodes = 0;
    for (std::size_t i = 0; i < n_lanes; ++i) total_draft_nodes += best_chosen_k[i];

    // If a probe lane wanted to probe and nothing else got nodes, grant 2 probe drafts if within kMaxVerify
    if (total_draft_nodes == 0 && force_m_ == 0) {
      for (std::size_t i = 0; i < n_lanes; ++i) {
        if (lanes[i].is_probe && static_cast<int>(lanes[i].cand_probs.size()) >= 2 &&
            active_count + 2 <= Engine::kMaxVerify && lanes[i].cap >= 3) {
          best_chosen_k[i] = 2;
          total_draft_nodes = 2;
          break;
        }
      }
    }

    const g::TextExecutionPlan batch_plan =
        (active_count >= 2)
            ? g::TextExecutionPlan{.kind = g::TextExecutionPlanKind::kBatched, .physical_width = active_count}
            : g::TextExecutionPlan{.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1};

    // Fast Batched AR pass-through via DecodeN (keeps ALL DFlash2 contexts hot!)
    if (total_draft_nodes == 0) {
      std::vector<Session*> active_sessions;
      std::vector<std::int32_t> active_tokens;
      std::vector<std::size_t> active_indices;
      active_sessions.reserve(active_count);
      active_tokens.reserve(active_count);
      active_indices.reserve(active_count);
      for (std::size_t i = 0; i < n_lanes; ++i) {
        if (lanes[i].mode == BatchLaneMode::kInactive) continue;
        active_sessions.push_back(&lanes[i].st->session());
        active_tokens.push_back(static_cast<std::int32_t>(lanes[i].sel0.token));
        active_indices.push_back(i);
      }
      try {
        engine_->DecodeBatch(active_sessions, active_tokens);
      } catch (...) {
        const auto failure = std::current_exception();
        for (const std::size_t idx : active_indices) steps[idx].failure = failure;
        return steps;
      }
      for (const std::size_t idx : active_indices) {
        auto& lane = lanes[idx];
        auto& st = *lane.st;
        if (!lane.cand_probs.empty() && !lane.used_forced_gram && !lane.used_lookup &&
            force_m_ == 0 && tree_cool_ > 0) {
          if (lane.is_probe) {
            st.ar_probe_interval = std::min(16, st.ar_probe_interval * 2);
            st.ar_probe_rem = st.ar_probe_interval;
            st.ar_probe_next = true;
          } else if (++st.consec_reject >= 2) {
            st.ar_probe_interval = std::max(tree_cool_, 4);
            st.ar_probe_rem = st.ar_probe_interval - 1;
            st.ar_probe_next = true;
          }
        }
        const g::TextRunnerToken tok0 = lane.sel0.token;
        steps[idx].execution_plan = batch_plan;
        steps[idx].selections.push_back(std::move(lane.sel0));
        CommitToken(st, tok0);
        decodes[idx].sampler.get().CopyDrawStateFrom(*lane.tentative);
      }
      return steps;
    }

    // Build per-lane tree/chain up to best_chosen_k[i]
    for (std::size_t i = 0; i < n_lanes; ++i) {
      auto& lane = lanes[i];
      if (lane.mode == BatchLaneMode::kInactive) continue;
      const g::TextRunnerToken tok0 = lane.sel0.token;
      lane.chosen_draft = best_chosen_k[i];
      if (lane.chosen_draft == 0) {
        if (!lane.cand_probs.empty() && !lane.used_forced_gram && !lane.used_lookup) lane.tree_skipped = true;
        lane.tokens = {static_cast<std::int32_t>(tok0)};
        lane.parents = {-1};
        continue;
      }
      if (lane.is_probe && lane.prebuilt_chain.empty()) lane.st->ar_probe_next = false;

      if (lane.mode == BatchLaneMode::kGreedyTree || lane.mode == BatchLaneMode::kSampledTree) {
        const int best_m = 1 + lane.chosen_draft;
        lane.tokens.resize(static_cast<std::size_t>(best_m));
        lane.parents.resize(static_cast<std::size_t>(best_m));
        lane.tokens[0] = static_cast<std::int32_t>(tok0);
        lane.parents[0] = -1;
        if (!lane.prebuilt_chain.empty()) {
          for (int k = 1; k < best_m; ++k) {
            lane.tokens[static_cast<std::size_t>(k)] = lane.prebuilt_chain[static_cast<std::size_t>(k - 1)];
            lane.parents[static_cast<std::size_t>(k)] = k - 1;
          }
        } else if (!lane.small_branch.empty()) {
          for (int k = 1; k < best_m; ++k) {
            lane.tokens[static_cast<std::size_t>(k)] = lane.small_branch[static_cast<std::size_t>(k - 1)];
            lane.parents[static_cast<std::size_t>(k)] = 0;
          }
        } else {
          std::vector<int> chosen;
          chosen.reserve(static_cast<std::size_t>(best_m));
          chosen.push_back(0);
          for (int k = 0; k < lane.chosen_draft; ++k) chosen.push_back(lane.ord[static_cast<std::size_t>(k)]);
          std::sort(chosen.begin(), chosen.end());
          int pool_to_local[64];
          std::fill(std::begin(pool_to_local), std::end(pool_to_local), -1);
          for (int m = 0; m < best_m; ++m) {
            const int u = chosen[static_cast<std::size_t>(m)];
            pool_to_local[u] = m;
            if (m > 0) {
              const int pu = lane.beam_pool[static_cast<std::size_t>(u)].parent;
              const int pl = (pu >= 0 && pu < 64) ? pool_to_local[pu] : -1;
              if (pl < 0 || pl >= m)
                throw std::runtime_error("inkling2: batch dflash2 tree prefix-closure invariant violated");
              lane.tokens[static_cast<std::size_t>(m)] = lane.beam_pool[static_cast<std::size_t>(u)].tok;
              lane.parents[static_cast<std::size_t>(m)] = pl;
            }
          }
        }
      } else if (lane.mode == BatchLaneMode::kSampledChain) {
        const int eff_draft = lane.chosen_draft;
        lane.proposals.resize(static_cast<std::size_t>(eff_draft));
        lane.tokens.reserve(1 + static_cast<std::size_t>(eff_draft));
        lane.parents.reserve(1 + static_cast<std::size_t>(eff_draft));
        lane.tokens.push_back(static_cast<std::int32_t>(tok0));
        lane.parents.push_back(-1);
        for (int j = 0; j < eff_draft; ++j) {
          const auto pt = lane.proposals[static_cast<std::size_t>(j)].token;
          if (pt < 0 || static_cast<std::size_t>(pt) >= V)
            throw std::runtime_error("inkling2: dflash2 batch sampled invalid token id");
          lane.tokens.push_back(pt);
          lane.parents.push_back(j);
        }
      }
    }

    // Phase 3: Single VerifyForest forward pass across all active lanes
    std::vector<Engine::ForestSlice> slices;
    std::vector<std::size_t> active_indices;
    std::vector<double> row_temps;
    bool use_forest_compact = false;
    bool need_host_logits = false;
    slices.reserve(active_count);
    active_indices.reserve(active_count);
    int global_offset = 0;
    for (std::size_t i = 0; i < n_lanes; ++i) {
      auto& lane = lanes[i];
      if (lane.mode == BatchLaneMode::kInactive) continue;
      lane.slot_base = global_offset;
      const int k_b = static_cast<int>(lane.tokens.size());
      global_offset += k_b;
      slices.push_back({.session = &lane.st->session(), .tokens = lane.tokens, .parents = lane.parents});
      active_indices.push_back(i);
      const bool lane_sampled =
          ((lane.mode == BatchLaneMode::kSampledChain || lane.mode == BatchLaneMode::kSampledTree) && k_b >= 2);
      const double lt = lane_sampled ? static_cast<double>(lane.tentative->config().temperature) : 0.0;
      for (int l = 0; l < k_b; ++l) row_temps.push_back(lt);
      if (lane_sampled) {
        if (compact_sample_ && !lane.tentative->config().penalties_enabled()) {
          use_forest_compact = true;
        } else {
          need_host_logits = true;
        }
      }
    }

    std::vector<std::int32_t> argmax_ids;
    std::vector<float> all_logits;
    std::vector<fast::CompactSampleSummary> compact_rows;
    try {
      engine_->VerifyForest(slices, need_host_logits, argmax_ids,
                            need_host_logits ? &all_logits : nullptr,
                            use_forest_compact ? std::span<const double>(row_temps) : std::span<const double>{},
                            use_forest_compact ? &compact_rows : nullptr);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const std::size_t idx : active_indices) steps[idx].failure = failure;
      return steps;
    }

    // Phase 4: Per-lane accept/reject, adaptive cooling, and commit packing
    std::vector<Engine::ForestCommit> commits;
    commits.reserve(active_count);

    for (const std::size_t idx : active_indices) {
      auto& lane = lanes[idx];
      auto& st = *lane.st;
      auto& tentative = *lane.tentative;
      auto& step = steps[idx];
      step.execution_plan = batch_plan;

      const g::TextRunnerToken tok0 = lane.sel0.token;
      step.selections.push_back(std::move(lane.sel0));
      CommitToken(st, tok0);
      tentative.Accept(static_cast<sampling::TokenId>(tok0));
      lane.win_nodes.clear();
      lane.win_nodes.push_back(lane.slot_base);
      std::size_t accepted = 1;
      std::size_t acc_d = 0;
      std::int32_t next_arg = -1;

      if (lane.mode == BatchLaneMode::kGreedyTree && lane.tokens.size() >= 2) {
        int cur_l = 0;
        bool can_next = true;
        const int best_m = static_cast<int>(lane.tokens.size());
        while (!st.answer_done && !ShouldForceEndThinking(st) &&
               step.selections.size() < lane.max_tokens &&
               lane.pos0 + accepted < max_context_ &&
               st.block != Block::kAfterHeader && st.block != Block::kTool) {
          bool has_child = false;
          for (int m = cur_l + 1; m < best_m; ++m) {
            if (lane.parents[static_cast<std::size_t>(m)] == cur_l) { has_child = true; break; }
          }
          auto dt = static_cast<g::TextRunnerToken>(
              argmax_ids[static_cast<std::size_t>(lane.slot_base + cur_l)]);
          const bool ok_gram =
              lane.greedy_unconstrained
                  ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(dt))
                  : st.tracked_constraint->vocabulary->Allows(
                        *st.tracked_constraint->grammar, st.shadow_cstate,
                        static_cast<sampling::TokenId>(dt));
          if (!ok_gram) {
            if (!has_child) { can_next = false; break; }
            std::vector<float> single_row;
            engine_->FetchVerifiedLogitRow(lane.slot_base + cur_l, single_row);
            auto csel = SelectFromLogits(st, single_row, st.stop_at_eos(), tentative);
            if (csel.stop) {
              step.stop = true;
              can_next = false;
              break;
            }
            dt = csel.token;
          } else if (st.stop_at_eos() && tok_->IsStop(dt)) {
            step.stop = true;
            can_next = false;
            break;
          }
          int match_child = -1;
          for (int m = cur_l + 1; m < best_m; ++m) {
            if (lane.parents[static_cast<std::size_t>(m)] == cur_l &&
                static_cast<g::TextRunnerToken>(lane.tokens[static_cast<std::size_t>(m)]) == dt) {
              match_child = m;
              break;
            }
          }
          if (match_child < 0) {
            tentative.DeferSample(static_cast<sampling::TokenId>(dt));
            can_next = false;
            break;
          }
          g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
          step.selections.push_back(std::move(sel));
          CommitToken(st, dt);
          tentative.Accept(static_cast<sampling::TokenId>(dt));
          lane.win_nodes.push_back(lane.slot_base + match_child);
          cur_l = match_child;
          ++accepted;
          ++acc_d;
        }
        const int win_last = lane.win_nodes.back();
        const std::int32_t raw_next =
            (static_cast<std::size_t>(win_last) < argmax_ids.size()) ? argmax_ids[static_cast<std::size_t>(win_last)] : -1;
        const bool next_gram_ok =
            raw_next >= 0 &&
            (lane.greedy_unconstrained
                 ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next))
                 : st.tracked_constraint->vocabulary->Allows(
                       *st.tracked_constraint->grammar, st.shadow_cstate,
                       static_cast<sampling::TokenId>(raw_next)));
        next_arg =
            (can_next && next_gram_ok && !st.answer_done && !ShouldForceEndThinking(st) &&
             st.block != Block::kAfterHeader && st.block != Block::kTool)
                ? raw_next
                : -1;

        if (lane.used_lookup) {
          if (acc_d >= 2) { st.consec_reject = 0; st.cool_rem = 0; }
          else { st.suffix_cool_rem = 8; }
          step.lookup_tokens = static_cast<std::size_t>(best_m - 1);
          step.lookup_accepted_tokens = acc_d;
        } else {
          if (!lane.used_forced_gram) {
            const double trials =
                static_cast<double>(std::min<std::size_t>(acc_d + 1, static_cast<std::size_t>(best_m - 1)));
            st.ewma_acc = ewma_gamma_ * st.ewma_acc + static_cast<double>(acc_d);
            st.ewma_trials = ewma_gamma_ * st.ewma_trials + trials;
            const double ewma_rate = st.ewma_acc / std::max(st.ewma_trials, 1e-6);
            const bool low_ewma = (ewma_rate < dflash2_cool_thr_);
            if (tree_cool_ > 0 && force_m_ == 0) {
              if (lane.is_probe) {
                if (acc_d == 0 || low_ewma) {
                  st.ar_probe_interval = std::min(32, st.ar_probe_interval * 2);
                  st.ar_probe_rem = st.ar_probe_interval;
                  st.ar_probe_next = true;
                } else {
                  st.ar_probe_interval = std::max(tree_cool_, 4);
                  st.consec_reject = 0;
                }
              } else if (low_ewma && acc_d <= 1) {
                st.ar_probe_interval = std::max(tree_cool_, 4);
                st.ar_probe_rem = st.ar_probe_interval - 1;
                st.ar_probe_next = true;
              } else if (acc_d > 0) {
                st.consec_reject = 0;
                st.ar_probe_interval = std::max(tree_cool_, 4);
              }
            }
          }
          step.draft_rounds = 1;
          step.draft_tokens = static_cast<std::size_t>(best_m - 1);
          step.draft_accepted_tokens = acc_d;
        }
      } else if (lane.mode == BatchLaneMode::kSampledTree && lane.tokens.size() >= 2) {
        int cur_l = 0;
        bool stopped_or_rejected = false;
        const int best_m = static_cast<int>(lane.tokens.size());
        while (!st.answer_done && !ShouldForceEndThinking(st) &&
               step.selections.size() < lane.max_tokens &&
               lane.pos0 + accepted < max_context_ &&
               st.block != Block::kAfterHeader && st.block != Block::kTool) {
          const int g_slot = lane.slot_base + cur_l;
          const sampling::TokenId drawn =
              SampleSlotTargetExact(g_slot, compact_rows[static_cast<std::size_t>(g_slot)], st, tentative);
          const auto dt = static_cast<g::TextRunnerToken>(drawn);
          if (st.stop_at_eos() && tok_->IsStop(dt)) {
            step.stop = true;
            stopped_or_rejected = true;
            break;
          }
          int match_child = -1;
          for (int m = cur_l + 1; m < best_m; ++m) {
            if (lane.parents[static_cast<std::size_t>(m)] == cur_l &&
                static_cast<g::TextRunnerToken>(lane.tokens[static_cast<std::size_t>(m)]) == dt) {
              match_child = m;
              break;
            }
          }
          if (match_child < 0) {
            tentative.DeferSample(drawn);
            stopped_or_rejected = true;
            break;
          }
          g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
          step.selections.push_back(std::move(sel));
          CommitToken(st, dt);
          tentative.Accept(drawn);
          lane.win_nodes.push_back(lane.slot_base + match_child);
          cur_l = match_child;
          ++accepted;
          ++acc_d;
        }
        if (!stopped_or_rejected && !st.answer_done && !ShouldForceEndThinking(st) &&
            step.selections.size() < lane.max_tokens && lane.pos0 + accepted < max_context_ &&
            st.block != Block::kAfterHeader && st.block != Block::kTool) {
          const int last_slot = lane.slot_base + cur_l;
          const sampling::TokenId bonus =
              SampleSlotTargetExact(last_slot, compact_rows[static_cast<std::size_t>(last_slot)], st, tentative);
          tentative.DeferSample(bonus);
        }
        if (lane.used_lookup) {
          if (acc_d >= 2) { st.consec_reject = 0; st.cool_rem = 0; }
          else { st.suffix_cool_rem = 8; }
          step.lookup_tokens = static_cast<std::size_t>(best_m - 1);
          step.lookup_accepted_tokens = acc_d;
        } else {
          if (!lane.used_forced_gram) {
            const double trials =
                static_cast<double>(std::min<std::size_t>(acc_d + 1, static_cast<std::size_t>(best_m - 1)));
            st.ewma_acc = ewma_gamma_ * st.ewma_acc + static_cast<double>(acc_d);
            st.ewma_trials = ewma_gamma_ * st.ewma_trials + trials;
          }
          step.draft_rounds = 1;
          step.draft_tokens = static_cast<std::size_t>(best_m - 1);
          step.draft_accepted_tokens = acc_d;
        }
      } else if (lane.mode == BatchLaneMode::kSampledChain && lane.tokens.size() >= 2) {
        const int eff_draft = static_cast<int>(lane.proposals.size());
        const bool lane_use_compact =
            use_forest_compact && !tentative.config().penalties_enabled();
        bool stopped_or_rejected = false;

        for (int j = 0; j < eff_draft; ++j) {
          if (st.answer_done || ShouldForceEndThinking(st) ||
              step.selections.size() >= lane.max_tokens || lane.pos0 + accepted >= max_context_ ||
              st.block == Block::kAfterHeader || st.block == Block::kTool) {
            stopped_or_rejected = true;
            break;
          }
          const int g_slot = lane.slot_base + j;
          const auto& prop = lane.proposals[static_cast<std::size_t>(j)];
          bool ok = false;
          sampling::TokenId chosen_id = static_cast<sampling::TokenId>(prop.token);

          if (lane_use_compact) {
            const auto res = RejectSampleSlotExact(
                g_slot, compact_rows[static_cast<std::size_t>(g_slot)], prop, st, tentative);
            ok = res.first;
            chosen_id = res.second;
          } else {
            const std::span<const float> row(
                all_logits.data() + static_cast<std::size_t>(g_slot) * V, V);
            const auto p_tok = static_cast<sampling::TokenId>(prop.token);
            const auto target_dist = tentative.Distribution(row);
            ok = (prop.probability > 0.0f) &&
                 (tentative.Uniform() * static_cast<double>(prop.probability) < target_dist.probability(p_tok));
            chosen_id =
                ok ? p_tok
                   : target_dist.SampleResidual(prop.ids, prop.probabilities, tentative.mutable_rng_state());
          }

          const auto dt = static_cast<g::TextRunnerToken>(chosen_id);
          const bool stop = st.stop_at_eos() && tok_->IsStop(dt);
          if (stop) {
            step.stop = true;
            stopped_or_rejected = true;
            break;
          }
          if (ok) {
            g::TextDecodeSelection sel{.stop = false, .token = dt, .piece = Piece(st.block, dt), .logprobs = std::nullopt};
            step.selections.push_back(std::move(sel));
            CommitToken(st, dt);
            tentative.Accept(chosen_id);
            lane.win_nodes.push_back(lane.slot_base + j + 1);
            ++accepted;
            ++acc_d;
          } else {
            tentative.DeferSample(chosen_id);
            stopped_or_rejected = true;
            break;
          }
        }

        if (lane_use_compact && !stopped_or_rejected && acc_d == static_cast<std::size_t>(eff_draft) &&
            !st.answer_done && !ShouldForceEndThinking(st) &&
            step.selections.size() < lane.max_tokens && lane.pos0 + accepted < max_context_ &&
            st.block != Block::kAfterHeader && st.block != Block::kTool) {
          const int last_slot = lane.slot_base + eff_draft;
          const sampling::TokenId bonus = SampleSlotTargetExact(
              last_slot, compact_rows[static_cast<std::size_t>(last_slot)], st, tentative);
          tentative.DeferSample(bonus);
        }

        const double trials =
            static_cast<double>(std::min<std::size_t>(acc_d + 1, static_cast<std::size_t>(eff_draft)));
        st.ewma_acc = ewma_gamma_ * st.ewma_acc + static_cast<double>(acc_d);
        st.ewma_trials = ewma_gamma_ * st.ewma_trials + trials;
        const double ewma_rate = st.ewma_acc / std::max(st.ewma_trials, 1e-6);
        if (dflash2_sample_adapt_ && tree_cool_ > 0 && force_m_ == 0) {
          if (lane.is_probe) {
            if (acc_d == 0 || ewma_rate < dflash2_cool_thr_) {
              st.ar_probe_interval = std::min(48, st.ar_probe_interval * 2);
              st.ar_probe_rem = st.ar_probe_interval;
              st.ar_probe_next = true;
            } else {
              st.ar_probe_interval = std::max(tree_cool_, 4);
              st.consec_reject = 0;
            }
          } else if (ewma_rate < dflash2_cool_thr_ && acc_d == 0) {
            st.ar_probe_interval = (ewma_rate < 0.22) ? 20 : std::max(tree_cool_, 4);
            st.ar_probe_rem = st.ar_probe_interval - 1;
            st.ar_probe_next = true;
          } else if (acc_d > 0) {
            st.consec_reject = 0;
            st.ar_probe_interval = std::max(tree_cool_, 4);
          }
        }
        step.draft_rounds = 1;
        step.draft_tokens = static_cast<std::size_t>(eff_draft);
        step.draft_accepted_tokens = acc_d;
      } else {
        if (lane.tree_skipped && tree_cool_ > 0 && force_m_ == 0) {
          if (lane.is_probe) {
            st.ar_probe_interval = std::min(16, st.ar_probe_interval * 2);
            st.ar_probe_rem = st.ar_probe_interval;
            st.ar_probe_next = true;
          } else if (++st.consec_reject >= 2) {
            st.ar_probe_interval = std::max(tree_cool_, 4);
            st.ar_probe_rem = st.ar_probe_interval - 1;
            st.ar_probe_next = true;
          }
        }
        if (lane.greedy_fast && !st.answer_done && !ShouldForceEndThinking(st) &&
            step.selections.size() < lane.max_tokens &&
            st.block != Block::kAfterHeader && st.block != Block::kTool) {
          const std::int32_t raw_next =
              (static_cast<std::size_t>(lane.slot_base) < argmax_ids.size())
                  ? argmax_ids[static_cast<std::size_t>(lane.slot_base)]
                  : -1;
          const bool next_gram_ok =
              raw_next >= 0 &&
              (lane.greedy_unconstrained
                   ? tentative.CanSelectArgmax(static_cast<sampling::TokenId>(raw_next))
                   : st.tracked_constraint->vocabulary->Allows(
                         *st.tracked_constraint->grammar, st.shadow_cstate,
                         static_cast<sampling::TokenId>(raw_next)));
          if (next_gram_ok) next_arg = raw_next;
        }
      }

      const int win_last = lane.win_nodes.back();
      const float* host_ptr =
          need_host_logits ? (all_logits.data() + static_cast<std::size_t>(win_last) * V) : nullptr;
      commits.push_back({.session = &st.session(),
                         .pos0 = lane.pos0,
                         .slot_base = lane.slot_base,
                         .win_nodes = lane.win_nodes,
                         .last_argmax_tok = next_arg,
                         .host_logits = host_ptr});
    }

    // Phase 5: Single batched GPU CommitForest (1 stream sync total), then update host sampler states
    try {
      engine_->CommitForest(commits);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const std::size_t idx : active_indices) steps[idx].failure = failure;
      return steps;
    }

    for (const std::size_t idx : active_indices) {
      decodes[idx].sampler.get().CopyDrawStateFrom(*lanes[idx].tentative);
    }
    return steps;
  }

  [[nodiscard]] std::optional<g::TextDecodeSelection> PreviewFirstToken(
      g::TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  [[nodiscard]] std::size_t CheckpointPosition(const g::TextRunnerState& state) const override {
    return Require(state).session().position();
  }

private:
  static constexpr std::size_t kMaxStepTokens = 4096;
  static constexpr std::size_t kVisionDim = 2304;
  static constexpr int kLowDetailMaxSide = 512;
  static constexpr std::size_t kVisionScratchBytes = std::size_t{1} << 30;

  /// Encodes the image once (the encoder is single-threaded) into the entry's own device rows.
  void EnsureRows(ImageEntry& e) const {
    std::lock_guard<std::mutex> entry_lock(e.mutex);
    if (e.rows != nullptr) return;
    std::lock_guard<std::mutex> lock(vision_mutex_);
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());  // no graph capture while image kernels run
    const auto t0 = std::chrono::steady_clock::now();
    vision::VisionEncoder::Result r;
    std::string why;
    if (vision_stream_ == nullptr && hipStreamCreate(&vision_stream_) != hipSuccess)
      throw std::runtime_error("inkling2: cannot create the vision stream");
    if (!vision_->Encode(e.pixels.rgb.data(), e.pixels.w, e.pixels.h, vision_stream_, &r, &why))
      throw std::runtime_error("inkling2: image encoding failed: " + why);
    if (static_cast<std::size_t>(r.n_tokens) != e.count || r.dim != static_cast<int>(kVisionDim))
      throw std::logic_error("inkling2: image encoder row count does not match the prompt");
    float* dst = nullptr;
    if (hipMalloc(&dst, e.count * kVisionDim * sizeof(float)) != hipSuccess)
      throw std::runtime_error("inkling2: out of device memory for image rows");
    if (hipMemcpyAsync(dst, r.embd, e.count * kVisionDim * sizeof(float), hipMemcpyDeviceToDevice,
                       vision_stream_) != hipSuccess ||
        hipStreamSynchronize(vision_stream_) != hipSuccess) {
      (void)hipFree(dst);
      throw std::runtime_error("inkling2: image rows copy failed");
    }
    e.rows = dst;
    e.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (std::getenv("INKLING2_VISION_LOG") != nullptr)
      std::fprintf(stderr, "inkling2: image %dx%d -> %zu rows encoded in %.1f ms\n", e.pixels.w, e.pixels.h,
                   e.count, e.encode_ms);
  }

  std::shared_ptr<Engine> engine_;
  std::unique_ptr<::inkling2::text::Tokenizer> tok_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  bool durable_;
  std::unique_ptr<vision::VisionEncoder> vision_;
  std::string vision_identity_;
  mutable std::mutex vision_mutex_;
  static bool TryLookupDraft(const Inkling2State& st, std::int32_t sel0_id, int min_gram,
                             int max_out, std::size_t V, std::vector<std::int32_t>& out_ids) {
    const auto& h = st.history_tokens;
    const std::size_t n = h.size();
    const std::size_t mg = static_cast<std::size_t>(min_gram);
    if (min_gram < 2 || max_out < 2 || n < mg + 2) return false;
    const std::size_t lo = (n > 8192) ? (n - 8192) : 0;
    const std::size_t q_off = n - (mg - 1);
    for (std::size_t idx = n - mg - 2;; --idx) {
      if (h[idx + mg - 1] == sel0_id) {
        bool match = true;
        for (std::size_t k = 0; k < mg - 1; ++k) {
          if (h[idx + k] != h[q_off + k]) {
            match = false;
            break;
          }
        }
        if (match) {
          const int cnt = std::min<int>(static_cast<int>(n - (idx + mg)), max_out);
          bool ok = (cnt >= 2);
          out_ids.resize(static_cast<std::size_t>(cnt));
          for (int k = 0; k < cnt && ok; ++k) {
            const std::int32_t id = h[idx + mg + static_cast<std::size_t>(k)];
            if (id < 0 || static_cast<std::size_t>(id) >= V) ok = false;
            out_ids[static_cast<std::size_t>(k)] = id;
          }
          if (ok) return true;
        }
      }
      if (idx == lo) break;
    }
    out_ids.clear();
    return false;
  }

  static int ChooseDsparkDepth(const Inkling2State& st, int max_d_cap) {
    constexpr double kTArMs = 21.505;
    constexpr double kTRoundMs[6] = {0.0, 30.137, 34.976, 40.363, 45.960, 53.198};
    const double p = std::clamp(st.ewma_acc / std::max(st.ewma_trials, 1e-6), 0.0, 0.98);
    const double tps_ar = 1.0 / kTArMs;
    int best_d = 0;
    double best_tps = tps_ar * 1.02;
    const int hi = std::min(max_d_cap, 5);
    double p_pow = 1.0;
    double etok = 1.0;
    for (int d = 1; d <= hi; ++d) {
      p_pow *= p;
      etok += p_pow;
      const double tps_d = etok / kTRoundMs[d];
      if (tps_d > best_tps) {
        best_tps = tps_d;
        best_d = d;
      }
    }
    return best_d;
  }

  static bool TryUnambiguousSuffix(const Inkling2State& st, std::int32_t sel0_id, int max_out,
                                   std::size_t V, int max_gram, int min_gram,
                                   std::vector<std::int32_t>& out_ids, int min_matches = 2) {
    out_ids.clear();
    const auto& h = st.history_tokens;
    const std::size_t n = h.size();
    if (max_out < 2 || n < static_cast<std::size_t>(min_gram) + 2) return false;
    const std::size_t lo = (n > 8192) ? (n - 8192) : 0;
    std::vector<std::size_t> matches;
    for (int g = max_gram; g >= min_gram; --g) {
      if (g <= 5 && n < 64 && max_gram > g) continue;
      const std::size_t gg = static_cast<std::size_t>(g);
      if (n < gg + 2) continue;
      matches.clear();
      const std::size_t q_off = n - (gg - 1);
      for (std::size_t idx = n - gg - 1;; --idx) {
        if (h[idx + gg - 1] == sel0_id && idx + gg < n) {
          bool ok = true;
          for (std::size_t k = 0; k < gg - 1; ++k) {
            if (h[idx + k] != h[q_off + k]) {
              ok = false;
              break;
            }
          }
          if (ok) matches.push_back(idx + gg);
        }
        if (idx == lo) break;
      }
      if (!matches.empty()) {
        if (g < 8 && static_cast<int>(matches.size()) < min_matches) continue;
        break;
      }
    }
    if (matches.empty()) return false;
    for (int k = 0; k < max_out; ++k) {
      std::int32_t agreed = -1;
      for (const std::size_t mp : matches) {
        if (mp + static_cast<std::size_t>(k) >= n) {
          agreed = -1;
          break;
        }
        const std::int32_t t = h[mp + static_cast<std::size_t>(k)];
        if (t < 0 || static_cast<std::size_t>(t) >= V) {
          agreed = -1;
          break;
        }
        if (agreed < 0) agreed = t;
        else if (agreed != t) {
          agreed = -2;
          break;
        }
      }
      if (agreed < 0) break;
      out_ids.push_back(agreed);
    }
    if (static_cast<int>(out_ids.size()) < 2) {
      out_ids.clear();
      return false;
    }
    return true;
  }

  void RecordCostSample(int m, double d_ms, double v_ms) const {
    std::lock_guard<std::mutex> lk(cost_mutex_);
    const int seq = ++cost_seq_;
    if (seq <= 16) return;  // skip graph-capture warmup steps
    if (m >= 1 && d_ms > 0.0) {
      cost_draft_sum_ += d_ms;
      ++cost_draft_cnt_;
    }
    if (m >= 0 && m <= 12) {
      cost_v_sum_[m] += v_ms;
      ++cost_v_cnt_[m];
    }
    if (seq % 64 == 0) {
      const double avg_d = cost_draft_cnt_ ? (cost_draft_sum_ / cost_draft_cnt_) : 0.0;
      std::fprintf(stderr, "inkling2 cost_profile: steps=%d draft_tree_ms=%.3f(%d)", seq, avg_d,
                   cost_draft_cnt_);
      for (int mm = 0; mm <= 12; ++mm) {
        if (cost_v_cnt_[mm] > 0)
          std::fprintf(stderr, " M%d=%.3f(%d)", mm, cost_v_sum_[mm] / cost_v_cnt_[mm], cost_v_cnt_[mm]);
      }
      std::fprintf(stderr, "\n");
    }
  }

  std::uint32_t max_draft_tokens_{5};
  bool user_set_max_draft_{false};
  bool dspark_tree_{true};
  bool suffix_fast_{false};
  int suffix_max_d_{9};
  int tree_max_m_{6};
  double tree_alpha_{1.30};
  int tree_cool_{6};
  int beam_steps_{3};
  double tree_pscale_{0.70};
  int suffix_min_gram_{6};
  double tree_cool_thr_{0.23};
  int suffix_min_matches_{2};
  bool graft_4gram_{false};
  int force_m_{0};
  bool profile_costs_{false};
  mutable std::mutex cost_mutex_;
  mutable int cost_seq_{0};
  mutable double cost_draft_sum_{0.0};
  mutable int cost_draft_cnt_{0};
  mutable double cost_v_sum_[13]{};
  mutable int cost_v_cnt_[13]{};
  bool dspark_adapt_{true};
  bool lookup_enabled_{false};
  bool dspark_profile_{false};
  bool gpu_argmax_{true};
  double ewma_gamma_{0.78};
  bool dflash2_rejection_{true};
  bool dflash2_tree_{true};
  bool dflash2_batch_{true};
  bool dflash2_sample_adapt_{true};
  int dflash2_max_m_{8};
  int dflash2_beam_steps_{7};
  int dflash2_sample_steps_{7};
  double dflash2_alpha_{1.15};
  double dflash2_pscale_{0.85};
  double dflash2_cool_thr_{0.24};
  bool compact_sample_{true};
  bool draft_top_p_{true};
  float point_mass_thr_{0.75F};
  bool sampled_tree_{true};
  double sampled_tree_thr_{0.78};
  bool constrained_spec_{true};
  bool suffix_v2_{true};
  mutable std::mutex mask_cache_mutex_;
  mutable std::unordered_map<const std::vector<std::uint8_t>*, MaskCacheEntry> mask_small_cache_;
  mutable std::atomic<std::uint64_t> prof_rounds_{0};
  mutable std::atomic<std::uint64_t> prof_drafted_{0};
  mutable std::atomic<std::uint64_t> prof_accepted_{0};
  mutable std::mutex prof_mutex_;
  mutable double prof_draft_ms_{0.0};
  mutable double prof_verify_ms_{0.0};
  mutable hipStream_t vision_stream_ = nullptr;
  g::TextRunnerToken t_header_{}, t_text_{}, t_thinking_{}, t_end_message_{}, t_invoke_{};
  std::vector<bool> partial_utf8_;
};

/// The layout of the identity text (schema line, artifact id, tokenizer/template hash, state ABI)
/// follows Gufo's src/models/qwen/continuation_identity.cpp (MIT, v0.35.0, 0260e11).
///
/// Canonical compatibility identity of the cache adapter: everything that changes what a restored
/// checkpoint means. With a known artifact fingerprint (disk cache) it is stable across processes;
/// otherwise it names this process's engine, so a RAM-only cache can never leak across loads.
cache::Identity BuildIdentity(const ext::TextRunnerOptions& options, const Engine& engine,
                              const std::string& fingerprint, std::string* error) {
  const auto& c = engine.config();
  ::inkling2::text::TokenizerData tokenizer;
  std::string why;
  if (!::inkling2::text::ReadTokenizerDataFromGguf(options.model_path, &tokenizer, &why)) {
    if (error) *error = "inkling2: tokenizer metadata: " + why;
    return {};
  }
  crypto::Sha256Hasher hasher;
  const auto feed = [&](std::string_view text) {
    const std::uint64_t n = text.size();
    hasher.Update({reinterpret_cast<const std::uint8_t*>(&n), sizeof n});
    hasher.Update({reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
  };
  feed(tokenizer.model);
  feed(tokenizer.pre);
  for (const auto& t : tokenizer.tokens) feed(t);
  for (const auto t : tokenizer.token_types) feed(std::to_string(t));
  for (const auto& m : tokenizer.merges) feed(m);
  feed(tokenizer.chat_template);
  std::ostringstream id;
  id << "schema=inkling2-component-cache-v1\n";
  if (!fingerprint.empty())
    id << "artifact_id=" << core::kGgufIdentityScheme << ':' << fingerprint << '\n';
  else
    id << "artifact_id=process:" << options.model_path << ':'
       << static_cast<const void*>(&engine) << '\n';
  id << "tokenizer_template_sha256=" << hasher.FinishHex() << '\n'
     << "template_impl=inkling2-cpp-renderer-v1\n"
     << "state_abi=" << kStateAbi << '\n'
     << "kv_dtype=f16\nconv_dtype=f32\nlogits_dtype=f32\nlogits_vocab=" << c.n_vocab_text << '\n'
     << "loop=phys:" << c.n_phys << " visits:" << c.n_visits << " core:" << c.core_start << '-'
     << c.core_end << " passes:" << c.n_passes << " swa_window:" << c.n_swa
     << " ring_rows:" << engine.ring_rows() << " chunk_rows:" << kRowsPerChunk << '\n'
     << "numerics=ubatch:" << engine.ubatch() << " softcap:" << c.logit_softcap
     << " log_scale:" << c.log_scale_floor << '/' << c.log_scale_alpha << " rms_eps:" << c.rms_eps
     << '\n'
     << "adapters=none\n";
  if (engine.has_dflash2())
    id << "speculative=dflash2:" << engine.dflash2()->fingerprint() << '\n';
  else if (engine.has_dspark())
    id << "speculative=dspark:" << engine.dspark()->fingerprint() << '\n';
  else
    id << "speculative=none\n";
  // Debug switches that change the numerics of the computed state: a checkpoint written under one
  // setting must not be restored under another.
  id << "switches=";
  for (const char* name : {"INKLING2_SLOWPREFILL", "INKLING2_SLOWDECODE", "INKLING2_ACT_FAST",
                           "INKLING2_CTL_F32", "INKLING2_DOWN_E", "INKLING2_TUNE",
                           "INKLING2_LOSSY_PREFILL", "INKLING2_SPARSE_ATTN_P", "INKLING2_SPARSE_TOPK",
                           "INKLING2_WMMA_CTL_P", "INKLING2_MOE_TOPK_P", "INKLING2_MOE_TAIL_EXACT",
                           "INKLING2_FAST_ATTN_P"}) {
    const char* v = std::getenv(name);
    if (v != nullptr) id << name << '=' << v << ',';
  }
  id << '\n';
  const auto text = id.str();
  return {text.begin(), text.end()};
}

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateInkling2TextRunner(const ext::TextRunnerOptions& options,
                                                               std::string* error) {
  try {
    std::shared_ptr<const core::GgufReader> reader = options.reader;
    if (!reader) {
      core::GgufOpenOptions open;
      open.allow_unsized_tensors = true;
      std::string why;
      std::shared_ptr<core::GgufReader> opened =
          core::GgufReader::OpenFile(options.model_path, &why, open);
      if (!opened) {
        if (error) *error = "inkling2: cannot open " + options.model_path + ": " + why;
        return nullptr;
      }
      reader = std::move(opened);
    }
    const bool use_dspark = options.speculative.backend == ext::TextSpeculativeBackend::kDSpark;
    const bool use_dflash2 = options.speculative.backend == ext::TextSpeculativeBackend::kDFlash;
    if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled && !use_dspark && !use_dflash2) {
      if (error) *error = "inkling2: only DSpark (--speculative dspark) and DFlash2 (--speculative dflash2) are supported";
      return nullptr;
    }
    if (use_dspark && options.speculative.draft_model_path.empty()) {
      if (error) *error = "inkling2: --speculative dspark requires --dspark-model";
      return nullptr;
    }
    if (use_dflash2 && options.speculative.draft_model_path.empty()) {
      if (error) *error = "inkling2: --speculative dflash2 requires --dflash-model";
      return nullptr;
    }
    const std::uint32_t max_context = options.max_context ? options.max_context : 32768;
    std::string why;
    auto tok = ::inkling2::text::Tokenizer::CreateFromGguf(options.model_path, &why);
    if (!tok) {
      if (error) *error = "inkling2: tokenizer: " + why;
      return nullptr;
    }
    auto engine = Engine::Create(reader, max_context, &why);
    if (!engine) {
      if (error) *error = why;
      return nullptr;
    }
    if (use_dspark && !engine->AttachDspark(options.speculative.draft_model_path, &why)) {
      if (error) *error = why;
      return nullptr;
    }
    if (use_dflash2 && !engine->AttachDflash2(options.speculative.draft_model_path, &why)) {
      if (error) *error = why;
      return nullptr;
    }
    if (max_context > engine->config().n_ctx_train)
      std::fprintf(stderr, "inkling2: warning: context %u exceeds the model's training context %u\n",
                   max_context, engine->config().n_ctx_train);
    // A disk cache needs an identity that survives the process: the hash of the whole artifact
    // (computed once, cached privately by Gufo by inode/size/mtime), as the in-tree runners do.
    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (!options.disk_cache.directory.empty() && fingerprint.empty()) {
      try {
        fingerprint = core::GgufIdentityHex(*reader);
      } catch (const std::exception& e) {
        if (error) *error = std::string("inkling2: disk cache fingerprinting failed: ") + e.what();
        return nullptr;
      }
    }
    const auto identity = BuildIdentity(options, *engine, fingerprint, &why);
    if (identity.empty()) {
      if (error) *error = why;
      return nullptr;
    }
    const bool durable = !fingerprint.empty();
    std::unique_ptr<vision::VisionEncoder> vision;
    std::string vision_identity;
    if (!options.vision_model_path.empty()) {
      vision = std::make_unique<vision::VisionEncoder>();
      if (!vision->Load(options.vision_model_path, &why)) {
        if (error) *error = "inkling2: mmproj " + options.vision_model_path + ": " + why;
        return nullptr;
      }
      vision_identity = "inkling2-vision-v1:" + crypto::Sha256FileHex(options.vision_model_path);
    }
    return std::make_shared<Inkling2Runner>(std::shared_ptr<Engine>(std::move(engine)), std::move(tok),
                                            max_context, identity, durable, std::move(vision),
                                            std::move(vision_identity), options.speculative.max_draft_tokens);
  } catch (const std::exception& e) {
    if (error) *error = std::string("inkling2: ") + e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::inkling2
