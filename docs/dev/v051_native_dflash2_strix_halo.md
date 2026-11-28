# Native DFlash2 (`v0.3.0` – `v0.5.1`) Engineering Log on AMD Strix Halo (`gfx1151`)

## 1. Overview

Releases `v0.3.0` through `v0.5.1` add full native C++/HIP support for **`incoai/Inkling-2-Mini-DFlash2`** (5-layer non-causal block-attention drafter with 20 dynamic input-conditioned depthwise convolutions and rank-256 dual-codebook autoregressive tree selector) to the `inkling2` Gufo extension on **AMD Ryzen AI MAX+ 395 (`gfx1151`, RDNA 3.5, 128 GiB LPDDR5X-8000 UMA)** — with zero modifications to upstream `gufo` core sources and **100% `SHA-256` Bit-Exact (`0-ULP`) decode parity**.

### Key Milestones (`v0.3.0` → `v0.5.1`)

- **`v0.3.0` — Native DFlash2 `W=4` Selector Beam Tree & Zero-Spill RDNA 3.5 Kernels**:
  - Exact mathematical parity with `incoai/Inkling-2-Mini-DFlash2` and `llama.cpp#33049`: raw loop activations tapped at visits `{5, 23, 41, 48}` (`4 × 2304 = 9216`), `token_embd` + `token_embd_norm` reuse, `after_correction` `30 * tanh(x / 30)` softcap ordering, and `valid_vocab_size = 200,064` mask guard.
  - Hybrid `Q8_0` GGUF (`dflash2_inkling2_mini_q8_0.gguf`, `593.92 MiB`): cosine similarity `0.987175` vs BF16 (`0.99999788` C++/HIP vs PyTorch `Q8_0` oracle; `Q4_0` degrades to `0.5768` across 20 cascaded dynamic convolutions).
  - Zero-LDS, zero-barrier dual-plane `sudot4` pre-quantized GEMM (`k_prequant_act_dual` + `k_gemm_q8_preq_dual` + `k_gate_up_swiglu_q8_preq_dual`), two-stage `Q4` coarse screen (`Top-64`) → `Q8_0` exact rescore (`Top-16`), and 4-warp vectorized `W=4` `k_selector_beam_tree` (~35 µs).
- **`v0.4.0` — Joint-Roofline Multi-Session `VerifyForest` & Native Micro-Thinking Budget**:
  - Generalized `TreeVerify` HIP kernels into multi-session `VerifyForest` / `CommitForest` (`total_m <= 12`) with `DecodeN` DFlash2 context keep-alive (eliminating tail acceptance collapse under staggered session lengths).
  - Native `Block::kThinking` + UTF-8 codepoint-safe thinking budget enforcement (`minimal=200`, `low=360`, or explicit `thinking_budget`).
- **`v0.5.0` — GPU `CompactSampleRows`, Constrained `DFlash2` Tree, `32K` Suffix Index & Zero-LDS `MoeCoalV2`**:
  - Compresses `200,064 × 4B` full-vocab D2H copies into `1,568 B/slot` `CompactSampleSummary` (Top-256 + `unseen_max` + exact FP64 `exp_sum`) with an exact **Sandwich Certificate** for `JsonConstraint` masks (on-demand single-row `FetchVerifiedLogitRow` fallback guarantees 100% lossless distribution).
  - Unlocks `DFlash2` `W=4` tree speculation, `std::weak_ptr` ABA-safe `QueryMaskSmallAllowed` deterministic forced-token fast-forward, and 32K 2-gram unambiguous suffix fast-path (`SuffixV2`) for single-stream `tool_calls` and `json_schema`.
  - Adds `0-ULP` active-expert coalesced MoE (`k_moe_gu_coal_v2` / `k_moe_down_e_coal_v2` matching `LPR=8` butterfly reduction and `v_fmac_f32` contraction) + `SyncSlotTbl` cache + startup `.gguf` `MADV_DONTNEED` & ELF `mlock`.
  - Static AMDGPU ELF v3 YAML audit across all 147 kernels (`131` in `dflash2_kernels.hip.o` + `16` in `fast.hip.o`): **`priv=0, vsp=0, ssp=0` (0 register/stack spills)**.
- **`v0.5.1` — Concurrent Constrained `DecodeBatch` (`json_schema` / `tools`) & Batch `SuffixV2`**:
  - Removes the `!orig_sampler.NeedsConstraintMask()` fallback in `Inkling2Runner::DecodeBatch`, unlocking grammar-prefiltered `DFlash2` trees (`kGreedyTree` & low-temp `kSampledTree`), `0 ms` `forced_gram_chain`, `SuffixV2` (`6-gram` constrained / `16-gram` unconstrained), and single-slot `FetchVerifiedLogitRow` fallback across `2x–4x` concurrent structured/tool sessions.

---

## 2. Benchmark Summary (AMD Ryzen AI MAX+ 395 / `gfx1151` / `UD-Q4_K_XL` + `DFlash2 Q8_0`)

All Greedy runs (`temperature=0, seed=42`) are verified **100% `SHA-256` Bit-Exact** against Pure AR (`--speculative none`), with settled ROCm KFD `ev_delta_ms = 0 ms`.

### 2.1 Single-Stream & Structured Output Decode (`v0.5.1`)

| Workload | Pure AR (`v0.1.2`) | DSpark (`v0.2.0`) | **Native DFlash2 (`v0.5.1`)** | Gain vs Pure AR |
| :--- | ---: | ---: | ---: | ---: |
| `g1_py_lru_greedy` (Python code, `temp=0`) | 45.76 tok/s | 70.91 tok/s | **90.68 tok/s** | **1.98× (+98.2%)** |
| `g2_code_edit_greedy` (Code refactor, `temp=0`) | 45.67 tok/s | 67.97 tok/s | **80.40 tok/s** | **1.76× (+76.0%)** |
| `g3_gsm8k_greedy` (Math reasoning, `temp=0`) | ~45.7 tok/s | 74.66 tok/s | **90.30 tok/s** | **1.98× (+97.6%)** |
| `l1_long_refactor_greedy` (3.5K ctx code edit, `temp=0`) | ~44.5 tok/s | ~68.0 tok/s | **102.80 tok/s** | **2.31× (+131%)** |
| `t3_json_schema_greedy` (`json_schema` audit, `temp=0`) | ~45.0 tok/s | — | **78.65 tok/s** | **1.75× (+74.8%)** |
| `t4_tool_long_py_greedy` (Forced `write_file` tool, `temp=0`) | ~45.0 tok/s | — | **83.93 tok/s** | **1.87× (+86.5%)** |
| `s1_code_edit_topp95` (`temp=1.0, top_p=0.95` exact) | ~45.5 tok/s | 49.45 tok/s | **90.60 tok/s** | **1.99× (+99.1%)** |
| `l2_long_refactor_topp95` (3.5K ctx `temp=1.0, top_p=0.95`) | ~44.5 tok/s | — | **99.30 tok/s** | **2.23× (+123%)** |

### 2.2 Multi-Session Concurrent `DecodeBatch` (`v0.5.0` vs `v0.5.1`, `SHA-256` Bit-Exact)

| Concurrent Batch Case | `v0.5.0` Wall (`per-lane tok/s`) | **`v0.5.1` Wall (`per-lane tok/s`)** | Gain (`v0.5.1` vs `v0.5.0`) | Bit-Exact `SHA-256` |
| :--- | :---: | :---: | :---: | :---: |
| `b1_2x_json_schema_greedy` (`2x json_schema`, `temp=0`) | `59.03` (`31.97 / 31.98`) | **`78.80`** (**`43.65 / 46.46`**) | **`+33.5%`** (lane `+37%..+45%`) | **EXACT MATCH** |
| `b2_2x_tool_long_greedy` (`2x tool_choice`, `temp=0`) | `57.80` (`32.50 / 33.14`) | **`83.75`** (**`49.67 / 51.35`**) | **`+44.9%`** (lane `+53%..+55%`) | **EXACT MATCH** |
| `b3_2x_json_schema_topp95` (`2x json_schema`, `temp=1.0`) | `80.08` (`44.57 / 47.77`) | **`80.53`** (**`45.03 / 48.28`**) | **`+0.6%`** | **EXACT MATCH** (`seed=42`) |
| `b4_3x_json_tool_py_greedy` (`3x` mixed constrained) | `68.65` (`24.95 / 30.99 / 59.15`) | **`86.06`** (**`33.63 / 39.11 / 41.22`**) | **`+25.4%`** (constrained `+26%..+35%`) | **EXACT MATCH** |
| `m1_2x_code_math_greedy` (`2x` unconstrained code+math) | `87.43` (`62.60 / 52.20`) | **`88.18`** (**`64.16 / 43.41`**) | **`+0.9%`** | **EXACT MATCH** |

---

## 3. Converting Official `incoai/Inkling-2-Mini-DFlash2` Weights to GGUF

```bash
huggingface-cli download incoai/Inkling-2-Mini-DFlash2 --local-dir ./hf_dflash2
python3 tools/convert_inkling_dflash2_gguf.py \
  --hf-dir ./hf_dflash2 \
  --out-dir ./models \
  --modes q8_0
# Produces ./models/dflash2_inkling2_mini_q8_0.gguf (593.92 MiB, 81 tensors)
```
