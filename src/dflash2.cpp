#include "src/dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <shared_mutex>
#include <stdexcept>

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>

#include "src/engine.hpp"
#include "src/hip/kernels.hpp"

namespace gufo::models::inkling2 {
namespace {

void check_hip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("inkling2 dflash2: ") + what + ": " +
                             hipGetErrorString(err));
  }
}

void* alloc_dev(std::size_t bytes, const char* what) {
  void* ptr = nullptr;
  check_hip(hipMalloc(&ptr, bytes), what);
  return ptr;
}

/// Bounce mapped GGUF bytes through an 8 MiB heap buffer so ROCm SVM never pins the GGUF mmap VMA.
void copy_mapped_to_dev(void* dst_dev, const void* src_mapped, std::size_t total_bytes,
                        const char* what) {
  constexpr std::size_t k_chunk = 8ULL * 1024ULL * 1024ULL;
  std::vector<std::uint8_t> bounce(std::min(total_bytes, k_chunk));
  const auto* src = static_cast<const std::uint8_t*>(src_mapped);
  auto* dst = static_cast<std::uint8_t*>(dst_dev);
  std::size_t done = 0;
  while (done < total_bytes) {
    const std::size_t n = std::min(k_chunk, total_bytes - done);
    std::memcpy(bounce.data(), src + done, n);
    check_hip(hipMemcpy(dst + done, bounce.data(), n, hipMemcpyHostToDevice), what);
    done += n;
  }
}

std::optional<std::uint64_t> meta_u64(const core::GgufReader& r, std::string_view k) {
  const auto* m = r.FindMetadata(k);
  if (!m) return std::nullopt;
  if (auto* v = std::get_if<std::uint64_t>(&m->value)) return *v;
  if (auto* v = std::get_if<std::int64_t>(&m->value)) return static_cast<std::uint64_t>(*v);
  return std::nullopt;
}

std::optional<double> meta_f64(const core::GgufReader& r, std::string_view k) {
  const auto* m = r.FindMetadata(k);
  if (!m) return std::nullopt;
  if (auto* v = std::get_if<double>(&m->value)) return *v;
  return std::nullopt;
}

}  // namespace

dflash2_session_state::~dflash2_session_state() {
  for (int i = 0; i < dflash2::k_layers; ++i) {
    if (ctx_k[i]) (void)hipFree(ctx_k[i]);
    if (ctx_v[i]) (void)hipFree(ctx_v[i]);
  }
}

Dflash2Engine::~Dflash2Engine() {
  for (void* p : allocs_) {
    if (p) (void)hipFree(p);
  }
}

std::size_t Dflash2Engine::session_bytes() const {
  const std::size_t kv_row_bytes = 2ULL * dflash2::k_kv_dim * sizeof(std::uint16_t);
  return static_cast<std::size_t>(dflash2::k_layers) * static_cast<std::size_t>(kv_ring_cap_) *
         kv_row_bytes;
}

std::unique_ptr<dflash2_session_state> Dflash2Engine::NewSessionState() const {
  auto ss = std::make_unique<dflash2_session_state>();
  std::shared_lock<std::shared_mutex> gate(CaptureGate());
  ss->kv_cap = kv_ring_cap_;
  const std::size_t bytes =
      static_cast<std::size_t>(kv_ring_cap_) * dflash2::k_kv_dim * sizeof(std::uint16_t);
  for (int i = 0; i < dflash2::k_layers; ++i) {
    ss->ctx_k[i] = alloc_dev(bytes, "dflash2 ctx_k");
    ss->ctx_v[i] = alloc_dev(bytes, "dflash2 ctx_v");
    check_hip(hipMemset(ss->ctx_k[i], 0, bytes), "zero dflash2 ctx_k");
    check_hip(hipMemset(ss->ctx_v[i], 0, bytes), "zero dflash2 ctx_v");
    ss->bytes += 2 * bytes;
  }
  return ss;
}

void Dflash2Engine::EnsureCtxScratch(int n_rows) {
  if (n_rows <= ctx_cap_) return;
  const int new_cap = std::max(n_rows, 512);
  auto realloc_f = [&](float*& ptr, std::size_t elems, const char* label) {
    if (ptr) {
      allocs_.erase(std::remove(allocs_.begin(), allocs_.end(), static_cast<void*>(ptr)),
                    allocs_.end());
      (void)hipFree(ptr);
      ptr = nullptr;
    }
    ptr = static_cast<float*>(alloc_dev(elems * sizeof(float), label));
    allocs_.push_back(ptr);
  };
  realloc_f(d_ctx_cat_, static_cast<std::size_t>(new_cap) * (4 * dflash2::k_dim), "dflash2 ctx cat");
  realloc_f(d_ctx_fused_, static_cast<std::size_t>(new_cap) * dflash2::k_dim, "dflash2 ctx fused");
  realloc_f(d_ctx_all_kv_,
            static_cast<std::size_t>(new_cap) * (dflash2::k_layers * 2 * dflash2::k_kv_dim),
            "dflash2 ctx all kv");
  ctx_cap_ = new_cap;
}

std::unique_ptr<Dflash2Engine> Dflash2Engine::Load(
    const std::string& gguf_path, const void* target_token_embd, int target_token_embd_type,
    const float* target_token_embd_norm, float target_rms_eps, const void* target_lm_head_q8,
    int vocab_unpadded, std::uint32_t max_context, std::uint32_t ubatch, std::string* error) {
  try {
    if (!target_lm_head_q8 || !target_token_embd || !target_token_embd_norm) {
      throw std::runtime_error("target token_embd / token_embd_norm / lm_head_q8 required");
    }
    core::GgufOpenOptions open_opts;
    std::string why;
    auto reader = core::GgufReader::OpenFile(gguf_path, &why, open_opts);
    if (!reader) throw std::runtime_error("cannot open " + gguf_path + ": " + why);

    const auto* arch_m = reader->FindMetadata("general.architecture");
    const auto* arch = arch_m ? std::get_if<std::string_view>(&arch_m->value) : nullptr;
    if (!arch || *arch != "dflash") {
      throw std::runtime_error("expected general.architecture=dflash in " + gguf_path);
    }

    auto eng = std::unique_ptr<Dflash2Engine>(new Dflash2Engine());
    eng->max_context_ = max_context;
    eng->w_.target_lm_head_q8 = target_lm_head_q8;
    eng->w_.vocab_unpadded = vocab_unpadded;
    eng->w_.rms_eps =
        static_cast<float>(meta_f64(*reader, "dflash.attention.layer_norm_rms_epsilon").value_or(1e-6));
    eng->w_.rope_theta =
        static_cast<float>(meta_f64(*reader, "dflash.rope.freq_base").value_or(10000.0));
    eng->w_.swa_win =
        static_cast<int>(meta_u64(*reader, "dflash.attention.sliding_window").value_or(2048));
    eng->w_.mask_token_id =
        static_cast<int>(meta_u64(*reader, "tokenizer.ggml.mask_token_id").value_or(200056));
    eng->w_.post_softcap =
        static_cast<float>(meta_f64(*reader, "dflash.final_logit_softcapping").value_or(30.0));

    eng->kv_ring_cap_ = std::max(eng->w_.swa_win + static_cast<int>(ubatch), 2560);

    if (const auto* tv = reader->FindMetadata("dflash.target_layers")) {
      std::vector<int> vs;
      if (const auto* uvec = std::get_if<std::vector<std::uint64_t>>(&tv->value)) {
        for (auto v : *uvec) vs.push_back(static_cast<int>(v));
      } else if (const auto* ivec = std::get_if<std::vector<std::int64_t>>(&tv->value)) {
        for (auto v : *ivec) vs.push_back(static_cast<int>(v));
      }
      if (vs.size() == 4) {
        for (int i = 0; i < 4; ++i) eng->target_visits_[i] = vs[i];
      }
    }
    // Optional post-visit tap shift check (`{5,23,41,48}` -> `{6,24,42,48}` in pre-visit hook)
    if (const char* env_pv = std::getenv("INKLING2_DFLASH2_POST_VISIT")) {
      const int pv = std::atoi(env_pv);
      if (pv != 0) {
        for (int i = 0; i < 3; ++i) eng->target_visits_[i] += pv;
      }
    }
    if (const char* env_tm = std::getenv("INKLING2_DFLASH2_TAIL_MULT")) {
      eng->tail_mult_ = static_cast<float>(std::atof(env_tm));
    }

    auto find_req = [&](std::string_view name, core::GgmlType want_type) -> const core::GgufTensorInfo& {
      const auto* t = reader->FindTensor(name);
      if (!t || !t->data) throw std::runtime_error("missing tensor " + std::string(name));
      if (t->type != want_type) {
        throw std::runtime_error("tensor " + std::string(name) + " has unexpected ggml type");
      }
      return *t;
    };

    auto upload_exact = [&](std::string_view name, core::GgmlType want_type, const char* label) -> const void* {
      const auto& t = find_req(name, want_type);
      void* dev = alloc_dev(t.size_bytes, label);
      eng->allocs_.push_back(dev);
      copy_mapped_to_dev(dev, t.data, t.size_bytes, label);
      eng->weight_bytes_ += t.size_bytes;
      return dev;
    };

    auto uf32 = [&](std::string_view name) -> const float* {
      return static_cast<const float*>(upload_exact(name, core::GgmlType::kF32, "dflash2 f32"));
    };
    auto uq8 = [&](std::string_view name) -> const void* {
      return upload_exact(name, core::GgmlType::kQ8_0, "dflash2 q8_0");
    };
    auto ubf16 = [&](std::string_view name) -> const void* {
      return upload_exact(name, core::GgmlType::kBF16, "dflash2 bf16");
    };

    eng->w_.fc_norm = uf32("enc.output_norm.weight");
    eng->w_.fc_proj = uq8("fc.weight");
    eng->w_.output_norm = uf32("output_norm.weight");
    eng->w_.selector_hidden = uq8("selector_hidden.weight");
    eng->w_.pred_codebook_bf16 = ubf16("selector_predecessor.weight");
    eng->w_.succ_codebook_bf16 = ubf16("selector_successor.weight");

    constexpr std::size_t k_q8_row_2304 = (dflash2::k_dim / 32) * 34;
    const std::size_t all_kv_bytes =
        static_cast<std::size_t>(dflash2::k_layers) * 2 * dflash2::k_kv_dim * k_q8_row_2304;
    auto* dev_all_kv = static_cast<std::uint8_t*>(alloc_dev(all_kv_bytes, "dflash2 all_ctx_kv"));
    eng->allocs_.push_back(dev_all_kv);
    eng->weight_bytes_ += all_kv_bytes;
    eng->w_.all_ctx_kv_proj = dev_all_kv;

    auto* dev_all_knorm =
        static_cast<float*>(alloc_dev(dflash2::k_layers * dflash2::k_head_dim * sizeof(float), "dflash2 all_knorm"));
    eng->allocs_.push_back(dev_all_knorm);
    eng->w_.all_ctx_k_norm = dev_all_knorm;

    for (int il = 0; il < dflash2::k_layers; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      auto& L = eng->w_.layers[il];
      L.attn_norm = uf32(p + "attn_norm.weight");
      L.attn_conv_base = uf32(p + "attn_conv_base");
      L.attn_conv_proj = uq8(p + "attn_conv_proj.weight");
      L.q_norm = uf32(p + "attn_q_norm.weight");
      L.k_norm = uf32(p + "attn_k_norm.weight");
      L.o_proj = uq8(p + "attn_output.weight");
      L.ffn_norm = uf32(p + "ffn_norm.weight");
      L.ffn_conv_base = uf32(p + "ffn_conv_base");
      L.ffn_conv_proj = uq8(p + "ffn_conv_proj.weight");
      L.gate_proj = uq8(p + "ffn_gate.weight");
      L.up_proj = uq8(p + "ffn_up.weight");
      L.down_proj = uq8(p + "ffn_down.weight");

      const auto& tq = find_req(p + "attn_q.weight", core::GgmlType::kQ8_0);
      const auto& tk = find_req(p + "attn_k.weight", core::GgmlType::kQ8_0);
      const auto& tv = find_req(p + "attn_v.weight", core::GgmlType::kQ8_0);
      const std::size_t qkv_bytes = tq.size_bytes + tk.size_bytes + tv.size_bytes;
      auto* dev_qkv = static_cast<std::uint8_t*>(alloc_dev(qkv_bytes, "dflash2 qkv_proj"));
      eng->allocs_.push_back(dev_qkv);
      copy_mapped_to_dev(dev_qkv, tq.data, tq.size_bytes, "dflash2 q_proj");
      copy_mapped_to_dev(dev_qkv + tq.size_bytes, tk.data, tk.size_bytes, "dflash2 k_proj");
      copy_mapped_to_dev(dev_qkv + tq.size_bytes + tk.size_bytes, tv.data, tv.size_bytes, "dflash2 v_proj");
      L.qkv_proj = dev_qkv;
      eng->weight_bytes_ += qkv_bytes;

      std::uint8_t* dst_kv = dev_all_kv + static_cast<std::size_t>(il) * (tk.size_bytes + tv.size_bytes);
      check_hip(hipMemcpy(dst_kv, dev_qkv + tq.size_bytes, tk.size_bytes + tv.size_bytes,
                          hipMemcpyDeviceToDevice),
                "dflash2 copy ctx_kv");
      check_hip(hipMemcpy(dev_all_knorm + il * dflash2::k_head_dim, L.k_norm,
                          dflash2::k_head_dim * sizeof(float), hipMemcpyDeviceToDevice),
                "dflash2 copy k_norm");
    }

    reader.reset();

    {
      auto* d_mask_id = static_cast<std::int32_t*>(alloc_dev(sizeof(std::int32_t), "mask id"));
      auto* d_mask_raw = static_cast<float*>(alloc_dev(dflash2::k_dim * sizeof(float), "mask raw"));
      auto* d_mask_norm = static_cast<float*>(alloc_dev(dflash2::k_dim * sizeof(float), "mask norm"));
      eng->allocs_.push_back(d_mask_norm);
      const std::int32_t mid = eng->w_.mask_token_id;
      check_hip(hipMemcpy(d_mask_id, &mid, sizeof(mid), hipMemcpyHostToDevice), "upload mask id");
      hip::EmbedRows(nullptr, target_token_embd_type, target_token_embd, dflash2::k_dim,
                     d_mask_id, 1, d_mask_raw, dflash2::k_dim);
      hip::RmsNorm(nullptr, d_mask_raw, dflash2::k_dim, target_token_embd_norm, d_mask_norm,
                   dflash2::k_dim, dflash2::k_dim, 1, target_rms_eps);
      check_hip(hipDeviceSynchronize(), "mask norm sync");
      (void)hipFree(d_mask_id);
      (void)hipFree(d_mask_raw);
      eng->w_.mask_embd_normed = d_mask_norm;
    }

    const char* env_q4 = std::getenv("INKLING2_DFLASH2_HEAD_Q4");
    eng->use_q4_head_ = (env_q4 == nullptr) ? true : (std::atoi(env_q4) != 0);
    if (eng->use_q4_head_) {
      const std::size_t q4_bytes =
          static_cast<std::size_t>(vocab_unpadded) * (dflash2::k_dim / 32) * 18;
      eng->w_.target_lm_head_q4 = alloc_dev(q4_bytes, "dflash2 lm_head_q4");
      eng->allocs_.push_back(eng->w_.target_lm_head_q4);
      eng->weight_bytes_ += q4_bytes;
      dflash2::convert_lm_head_q8_to_q4(nullptr, target_lm_head_q8, eng->w_.target_lm_head_q4,
                                        vocab_unpadded);
      check_hip(hipDeviceSynchronize(), "dflash2 q4 head sync");
    }

    auto alloc_f = [&](std::size_t elems, const char* label) -> float* {
      auto* p = static_cast<float*>(alloc_dev(elems * sizeof(float), label));
      eng->allocs_.push_back(p);
      return p;
    };
    auto alloc_i = [&](std::size_t elems, const char* label) -> std::int32_t* {
      auto* p = static_cast<std::int32_t*>(alloc_dev(elems * sizeof(std::int32_t), label));
      eng->allocs_.push_back(p);
      return p;
    };

    // Allocate 12-row prequant scratch (covers both B=8 draft and k<=12 decode/verify UpdateContext!)
    constexpr std::size_t k_pq_rows = 12;
    const std::size_t pq_blocks = k_pq_rows * dflash2::k_max_preq_nu;
    eng->pq_.aq_hi = alloc_dev(pq_blocks * 32, "dflash2 pq_hi");
    eng->allocs_.push_back(eng->pq_.aq_hi);
    eng->pq_.aq_lo = alloc_dev(pq_blocks * 32, "dflash2 pq_lo");
    eng->allocs_.push_back(eng->pq_.aq_lo);
    eng->pq_.asc = alloc_f(pq_blocks, "dflash2 pq_asc");

    eng->d_cur_ = alloc_f(k_block_size * dflash2::k_dim, "dflash2 cur");
    eng->d_normed_ = alloc_f(k_block_size * dflash2::k_dim, "dflash2 normed");
    eng->d_dyn_ = alloc_f(k_block_size * dflash2::k_dyn_dim, "dflash2 dyn");
    eng->d_conv_ = alloc_f(k_block_size * dflash2::k_dim, "dflash2 conv");
    eng->d_qkv_ = alloc_f(k_block_size * dflash2::k_qkv_dim, "dflash2 qkv");
    eng->d_attn_out_ = alloc_f(k_block_size * dflash2::k_q_dim, "dflash2 attn_out");
    eng->d_proj_out_ = alloc_f(k_block_size * dflash2::k_dim, "dflash2 proj_out");
    eng->d_ffn_gate_ = alloc_f(k_block_size * dflash2::k_ff_dim, "dflash2 ffn_gate");
    eng->d_prop_normed_ = alloc_f(k_max_draft * dflash2::k_dim, "dflash2 prop_normed");
    eng->d_sel_hidden_ = alloc_f(k_max_draft * dflash2::k_rank, "dflash2 sel_hidden");
    eng->d_partial_scores_ =
        alloc_f(k_max_draft * dflash2::k_head_blocks * dflash2::k_top_k, "dflash2 part_s");
    eng->d_partial_ids_ =
        alloc_i(k_max_draft * dflash2::k_head_blocks * dflash2::k_top_k, "dflash2 part_i");
    eng->d_screen_scores_ = alloc_f(k_max_draft * dflash2::k_q4_cand, "dflash2 scr_s");
    eng->d_screen_ids_ = alloc_i(k_max_draft * dflash2::k_q4_cand, "dflash2 scr_i");
    eng->d_uniforms_ = alloc_f(k_block_size, "dflash2 uniforms");
    eng->d_tok_dev_ = alloc_i(k_block_size, "dflash2 tok_dev");
    eng->d_cand_ids_ = alloc_i(k_max_draft * dflash2::k_top_k, "dflash2 cand_ids");
    eng->d_cand_probs_ = alloc_f(k_max_draft * dflash2::k_top_k, "dflash2 cand_probs");
    eng->d_beam_pool_ = static_cast<dflash2::dflash2_beam_node*>(
        alloc_dev(k_beam_pool_max * sizeof(dflash2::dflash2_beam_node), "dflash2 beam_pool"));
    eng->allocs_.push_back(eng->d_beam_pool_);
    eng->d_params_ = static_cast<dflash2::draft_runtime_params*>(
        alloc_dev(sizeof(dflash2::draft_runtime_params), "dflash2 params"));
    eng->allocs_.push_back(eng->d_params_);

    eng->EnsureCtxScratch(static_cast<int>(ubatch));
    eng->fingerprint_ = crypto::Sha256FileHex(gguf_path);
    return eng;
  } catch (const std::exception& ex) {
    if (error) *error = std::string("inkling2 dflash2: ") + ex.what();
    return nullptr;
  }
}

void Dflash2Engine::UpdateContext(hipStream_t stream, dflash2_session_state& ss, int pos0,
                                  int n_rows, const float* const taps[4], int prompt_end_pos,
                                  bool allow_lazy_swa) {
  if (n_rows <= 0) return;
  int keep_off = 0;
  if (allow_lazy_swa && prompt_end_pos > w_.swa_win) {
    const int keep_from = prompt_end_pos - w_.swa_win;
    if (pos0 + n_rows <= keep_from) return;
    if (pos0 < keep_from) keep_off = keep_from - pos0;
  } else if (n_rows > w_.swa_win) {
    keep_off = n_rows - w_.swa_win;
  }
  const int eff_n = n_rows - keep_off;
  const int eff_pos0 = pos0 + keep_off;
  if (pos0 == 0 || eff_pos0 > pos0) ss.valid_from_pos = eff_pos0;
  EnsureCtxScratch(eff_n);

  const dflash2::prequant_scratch* pq_ptr = (eff_n <= 8) ? &pq_ : nullptr;
  dflash2::cat_target_taps(stream, taps, keep_off, eff_n, d_ctx_cat_);
  dflash2::gemm_q8_fp32(stream, dflash2::k_dim, 4 * dflash2::k_dim, w_.fc_proj, d_ctx_cat_,
                        d_ctx_fused_, eff_n, pq_ptr);
  dflash2::rms_norm_rows(stream, d_ctx_fused_, w_.fc_norm, d_ctx_fused_, eff_n, w_.rms_eps);
  dflash2::gemm_q8_fp32(stream, dflash2::k_layers * 2 * dflash2::k_kv_dim, dflash2::k_dim,
                        w_.all_ctx_kv_proj, d_ctx_fused_, d_ctx_all_kv_, eff_n, pq_ptr);
  dflash2::write_all_layers_ctx_kv(stream, d_ctx_all_kv_, w_.all_ctx_k_norm, eff_pos0, eff_n,
                                   ss.kv_cap, ss.ctx_k, ss.ctx_v, w_.rms_eps, w_.rope_theta);
}

void Dflash2Engine::PrepareDraftCall(hipStream_t stream, const dflash2_session_state& ss,
                                     int anchor_tok, int anchor_pos, int n_draft,
                                     float temperature, std::span<const float> sample_uniforms,
                                     float top_p, float min_p, float point_mass_thr) {
  h_params_.anchor_pos = anchor_pos;
  h_params_.kv_cap = ss.kv_cap;
  h_params_.n_draft = n_draft;
  h_params_.sampled = (temperature > 0.0f && !sample_uniforms.empty()) ? 1 : 0;
  h_params_.valid_from_pos = ss.valid_from_pos;
  h_params_.temperature = temperature;
  h_params_.post_softcap = w_.post_softcap;
  h_params_.tail_mult = tail_mult_;
  h_params_.top_p = top_p;
  h_params_.min_p = min_p;
  h_params_.point_mass_thr = point_mass_thr;
  for (int i = 0; i < dflash2::k_layers; ++i) {
    h_params_.ctx_k[i] = ss.ctx_k[i];
    h_params_.ctx_v[i] = ss.ctx_v[i];
  }
  h_anchor_ = anchor_tok;
  check_hip(hipMemcpyAsync(d_params_, &h_params_, sizeof(h_params_), hipMemcpyHostToDevice, stream),
            "upload dflash2 params");
  check_hip(hipMemcpyAsync(d_tok_dev_, &h_anchor_, sizeof(h_anchor_), hipMemcpyHostToDevice, stream),
            "upload dflash2 anchor");
  if (h_params_.sampled != 0) {
    const int nu = std::min<int>(n_draft, static_cast<int>(sample_uniforms.size()));
    for (int i = 0; i < nu; ++i) h_uniforms_[i] = sample_uniforms[static_cast<std::size_t>(i)];
    check_hip(hipMemcpyAsync(d_uniforms_, h_uniforms_,
                             static_cast<std::size_t>(nu) * sizeof(float), hipMemcpyHostToDevice,
                             stream),
              "upload dflash2 uniforms");
  }
}

int Dflash2Engine::RunTrunkAndHead(hipStream_t stream, int n_draft) {
  const int block_count = 1 + n_draft;
  dflash2::init_draft_block(stream, w_.mask_embd_normed, d_cur_, block_count);
  dflash2::rms_norm_rows(stream, d_cur_, w_.layers[0].attn_norm, d_normed_, block_count, w_.rms_eps);

  for (int il = 0; il < dflash2::k_layers; ++il) {
    const auto& L = w_.layers[il];
    dflash2::gemm_q8_fp32(stream, dflash2::k_dyn_dim, dflash2::k_dim, L.attn_conv_proj, d_normed_,
                          d_dyn_, block_count, &pq_);
    dflash2::grouped_dynamic_conv(stream, d_normed_, d_dyn_, L.attn_conv_base, d_conv_, nullptr,
                                  block_count, 0);
    dflash2::gemm_q8_fp32(stream, dflash2::k_qkv_dim, dflash2::k_dim, L.qkv_proj, d_conv_, d_qkv_,
                          block_count, &pq_);
    dflash2::qk_norm_rope_block(stream, d_qkv_, L.q_norm, L.k_norm, d_params_, block_count,
                                w_.rms_eps, w_.rope_theta);
    dflash2::noncausal_swa_block_attn(stream, d_qkv_, d_params_, il, w_.swa_win, block_count,
                                      d_attn_out_);
    dflash2::gemm_q8_fp32(stream, dflash2::k_dim, dflash2::k_q_dim, L.o_proj, d_attn_out_,
                          d_proj_out_, block_count, &pq_);
    dflash2::grouped_dynamic_conv_resid_rmsnorm(stream, d_proj_out_, d_dyn_, L.attn_conv_base,
                                                d_cur_, L.ffn_norm, d_normed_, block_count,
                                                w_.rms_eps, false);

    dflash2::gemm_q8_fp32(stream, dflash2::k_dyn_dim, dflash2::k_dim, L.ffn_conv_proj, d_normed_,
                          d_dyn_, block_count, &pq_);
    dflash2::grouped_dynamic_conv(stream, d_normed_, d_dyn_, L.ffn_conv_base, d_conv_, nullptr,
                                  block_count, 0);
    dflash2::gate_up_swiglu_q8_fp32(stream, dflash2::k_ff_dim, dflash2::k_dim, L.gate_proj,
                                    L.up_proj, d_conv_, d_ffn_gate_, block_count, &pq_);
    dflash2::gemm_q8_fp32(stream, dflash2::k_dim, dflash2::k_ff_dim, L.down_proj, d_ffn_gate_,
                          d_proj_out_, block_count, &pq_);
    const bool is_last = (il + 1 == dflash2::k_layers);
    const float* next_nw = is_last ? w_.output_norm : w_.layers[il + 1].attn_norm;
    float* next_no = is_last ? d_prop_normed_ : d_normed_;
    dflash2::grouped_dynamic_conv_resid_rmsnorm(stream, d_proj_out_, d_dyn_, L.ffn_conv_base,
                                                d_cur_, next_nw, next_no, block_count, w_.rms_eps,
                                                is_last);
  }

  dflash2::gemm_q8_fp32(stream, dflash2::k_rank, dflash2::k_dim, w_.selector_hidden, d_prop_normed_,
                        d_sel_hidden_, n_draft, &pq_);

  if (use_q4_head_ && w_.target_lm_head_q4 != nullptr) {
    dflash2::head_q4_screen_and_rescore_top16(stream, w_.target_lm_head_q4, w_.target_lm_head_q8,
                                              d_prop_normed_, n_draft, w_.vocab_unpadded,
                                              d_screen_scores_, d_screen_ids_, d_partial_scores_,
                                              d_partial_ids_);
    return 64;
  }
  dflash2::head_q8_top16(stream, w_.target_lm_head_q8, d_prop_normed_, n_draft, w_.vocab_unpadded,
                         d_partial_scores_, d_partial_ids_);
  return dflash2::k_head_blocks;
}

void Dflash2Engine::DraftBody(hipStream_t stream, int n_draft, bool want_candidates) {
  const int partial_blocks = RunTrunkAndHead(stream, n_draft);
  dflash2::selector_chain_pick(
      stream, d_partial_scores_, d_partial_ids_, partial_blocks, d_sel_hidden_,
      w_.pred_codebook_bf16, w_.succ_codebook_bf16, d_params_, d_uniforms_, d_tok_dev_,
      want_candidates ? d_cand_ids_ : nullptr, want_candidates ? d_cand_probs_ : nullptr, n_draft);
}

void Dflash2Engine::DraftTreeBody(hipStream_t stream, int beam_steps) {
  const int partial_blocks = RunTrunkAndHead(stream, beam_steps);
  dflash2::selector_beam_tree(
      stream, d_partial_scores_, d_partial_ids_, partial_blocks, d_sel_hidden_,
      w_.pred_codebook_bf16, w_.succ_codebook_bf16, d_params_, d_tok_dev_, d_beam_pool_,
      beam_steps);
}

void Dflash2Engine::CopySampledProposals(hipStream_t stream, int n_draft,
                                         std::vector<dflash2_proposal>& out_proposals) const {
  std::int32_t h_toks[k_max_draft]{};
  std::int32_t h_cids[k_max_draft * dflash2::k_top_k]{};
  float h_cprobs[k_max_draft * dflash2::k_top_k]{};
  check_hip(hipMemcpyAsync(h_toks, d_tok_dev_ + 1,
                           static_cast<std::size_t>(n_draft) * sizeof(std::int32_t),
                           hipMemcpyDeviceToHost, stream),
            "copy dflash2 sampled toks");
  check_hip(hipMemcpyAsync(h_cids, d_cand_ids_,
                           static_cast<std::size_t>(n_draft * dflash2::k_top_k) * sizeof(std::int32_t),
                           hipMemcpyDeviceToHost, stream),
            "copy dflash2 cand ids");
  check_hip(hipMemcpyAsync(h_cprobs, d_cand_probs_,
                           static_cast<std::size_t>(n_draft * dflash2::k_top_k) * sizeof(float),
                           hipMemcpyDeviceToHost, stream),
            "copy dflash2 cand probs");
  check_hip(hipStreamSynchronize(stream), "sync dflash2 sampled");

  out_proposals.resize(static_cast<std::size_t>(n_draft));
  for (int s = 0; s < n_draft; ++s) {
    auto& prop = out_proposals[static_cast<std::size_t>(s)];
    prop.token = h_toks[s];
    prop.probability = 0.0f;
    for (int c = 0; c < dflash2::k_top_k; ++c) {
      const std::int32_t cid = h_cids[s * dflash2::k_top_k + c];
      const float cp = h_cprobs[s * dflash2::k_top_k + c];
      prop.ids[static_cast<std::size_t>(c)] = static_cast<std::uint32_t>(cid);
      prop.probabilities[static_cast<std::size_t>(c)] = cp;
      if (cid == prop.token) prop.probability += cp;
    }
  }
}

}  // namespace gufo::models::inkling2
