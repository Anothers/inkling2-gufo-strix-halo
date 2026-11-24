# v0.2.0 Engineering Notes: DSpark GPU Beam-Tree Decode & 2,109 tok/s 32K Prefill on Strix Halo (`gfx1151`)

This document summarises the engineering work between upstream `headbouyJB/inkling2-gufo` `v0.1.2` (`8bb6cd5`) and `v0.2.0` across `src/dspark.{hpp,cpp}`, `src/hip/dspark_kernels.{hpp,hip}`, `src/hip/fast.{hpp,hip}`, `src/hip/kernels.hip`, `src/engine.{hpp,cpp}`, `src/runner.cpp`, `src/state_layout.cpp`, and `extension.cmake`.

All measurements below were recorded on AMD Ryzen AI Max+ 395 (`gfx1151`, 40 CUs, 32 MB MALL, 128 GiB LPDDR5X-8000 unified memory, `102.0 W` sustained SMU package power clamp under prefill WMMA load at ~`2,226 MHz`) running `Gufo v0.35.0` (`0260e11`) with `Inkling-2-Mini-UD-Q4_K_XL.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`, `temperature=0, seed=42, enable_thinking=false, --cache-ram-bytes off`, with `0 ms` ROCm KFD queue evictions across every run.

---

## 1. DSpark GPU `W=4` Speculative Beam-Search Tree & Zero-Spill GEMVs

Upstream `0.1.2` had no DSpark speculative decoding support. `v0.2.0` implements full native GPU DSpark speculative decoding (`dspark-Inkling-2-Mini-Q8_0.gguf`, `general.architecture=dflash`, 3 dense layers, rank 256, Markov RNN + causal block draft):

- **Exact Markov RNN state update (`k_markov_proj_bf16`, `k_beam_markov_proj_bf16`)**: implements `gate = sigmoid(d0)`, `cand = tanh(d1)`, `state_out = fmaf(gate, state_in - cand, cand)`, `latent_out = tanh(d2)` alongside Softcap-aligned candidate logits (`weights_.config.logit_softcap`).
- **On-chip Q4 shadow screening head (`INKLING2_DSPARK_Q4_HEAD=1`)**: converts target `lm_head` Q8 weights once at startup into packed Q4 (`+243 MiB`), screens the full vocabulary on-chip and re-scores the Top-512 candidates in full Q8 (`~2.8 ms` per draft step instead of `~3.8 ms`).
- **GPU `W=4` beam-search tree & HIP Graph capture (`DraftTreeBody`, `INKLING2_DSPARK_TREE=1`, `INKLING2_BEAM_STEPS=3`, `INKLING2_DSPARK_GRAPH=1`)**: expands up to `1 + 3x4 = 13` candidate tree nodes per round on GPU (`k_beam_init`, `k_beam_markov_corr_bf16`, `k_beam_cand_eval_q8`, `k_beam_select_step`) with zero host roundtrips during drafting.
- **Zero-mutation tree verification (`VerifyTreeGreedy` + `ArgmaxRows`)**: verifies selected prefix-closed subsets (`M <= 6`) without mutating sliding-window ShortConv4 state during speculation (`d_tree_conv_rec`, `ia::attn_decode_tree<4>`), committing accepted tokens via `k_commit_tree_kv`, `k_commit_tree_conv`, and `k_gather_tree_taps`. Fixed C++20 `std::optional` greedy fast-path detection (`!sampler.config().logprobs.has_value()`) and `DMix` `ShortConv4` tree-verify gating.
- **Probabilistic cost-table adaptive controller (`ewma_gamma=0.78`, `tree_cool_thr=0.23`, `tree_alpha=1.30`, `tree_pscale=0.70`)**: expands aggressively on high-acceptance code/structured prompts (`py_lru 70.91 tok/s`, `code_edit 68.21 tok/s`) and cools down cleanly on low-acceptance prose (`zh_prose 45.02 tok/s`, avoiding throughput regression vs pure AR `45.7 tok/s`).
- **Zero-spill `NB<=10` decode GEMVs (`ProjMulti`, `GemvQ8`)**: eliminated 114-1026 VGPR register spills and private stack traffic (`priv=0, vsp=0, ssp=0`), lifting 4-session concurrent decode to `88.28 tok/s` wall / `94.58 tok/s` gen-window (`+5.8%` over `0.1.2`).

---

## 2. `0-ULP` Exact Cold Prefill Microarchitecture (`1K -> 8K: 1,745 -> 1,821 tok/s`)

Controlled by `INKLING2_LOSSY_PREFILL=0` (or active automatically on short requests `<= 256` tokens and the last `256`-token suffix of long prompts):

- **`extension.cmake` (`-O3 -g0`)**: prevents DWARF debug nodes from inhibiting vector coalescing and instruction scheduling in AMDGPU LLVM codegen on extension objects without modifying host Gufo build flags.
- **`BK=32` `128x128` WMMA GEMMs & `128+32` MoE buckets**: sustains `2 WGs/CU` under `32,768 B` LDS (`180-183` VGPRs, zero spills) across Dense `Q8_0`, MoE GateUp+SiLU, and MoE Down (`rgi_major=1` L2 reuse).
- **XOR-swizzled `float4` LDS LoopController + `32 MB` MALL `ctl[0]` reuse (`INKLING2_CTL_MALL=1`)**: `k_gate_p_v3` (`16,896 B` LDS, `3 WGs/CU`), `k_gate_p_v3_r32` (`4 WGs/CU`), and serial `CtlApplyOnePrefill -> ctl[0]` (`18.87 MB < 32 MB MALL`) + `k_rmsnorm_exact_f16`.
- **Exact `0-ULP` vectorized `ShortConv4` fusion (`#pragma clang fp contract(off)`)**: prevents FMA contraction drift in `k_post_conv_resid_p` and `k_sum_pairs_conv_resid_p`, matching Phase 0 `0-ULP` SHA-256 (`1024 -> b5eecaf116d8`, `4096 -> ba7406e03b04`, `16384 -> c41ff8e11e7d`).
- **12-wave Global FlashAttention (`INKLING2_FAST_ATTN_P=4`, `attn_prefill_g384_pf<true>`)**: `kvh`-major reverse-LPT load balancing, register KV double-buffering, XOR-swizzled `sVt` LDS, wave-level `__any(mn > m)` alpha skip, and lossless bitwise `pf_u` packing (`32K` improved to `1,646.0 tok/s`).

---

## 3. Controlled Lossy Long-Context Prefill (`INKLING2_LOSSY_PREFILL=1`, Default in `v0.2.0`)

Because `Inkling-2-Mini` visits 48 layers (`~9.0 GFLOPs/token`) and `8` dense global attention layers (`~125.1 TFLOPs` at `50.5K` tokens), `102.0 W` package power clamps `32K` dense prefill at `~1,646 tok/s`. `v0.2.0` adds three gated, hot-switchable approximations targeting the prefix while keeping short prompts, suffix tokens, and decode generation **bit-exact** (`8/8 PASS` on short decode, `15/15` NIAH):

1. **Stateless Quest Block-Sparse Global Attention (`INKLING2_SPARSE_ATTN_P=1`, `INKLING2_SPARSE_TOPK=2048`)**:
   - `k_build_k_minmax` builds per-`64`-key channel min/max envelopes; `k_select_quest_tiles` scores `4x16`-query subblocks across `3` GQA heads via `fdot2` and selects the `top-32` KV tiles (`2,048` tokens), unconditionally keeping **`S_sink = 4` sink tiles**, **local sliding-window tiles**, and a **dense final-`64`-query guard** across Gufo's `4,096`-token forward chunks (`Session::SetPrefillTargetEnd`).
2. **Lossless DSpark Prefix SWA Lazy Skip (`INKLING2_DSPARK_LAZY_P=1`)**:
   - In `dspark::UpdateContext`, ubatches with `pos0 + n <= prompt_end_pos - 2048` run `global_only`, skipping SWA tap (`il=0,2`) and `frnn_ring` updates that cannot be referenced at decode time.
3. **FP16 WMMA `Router` & `LoopController` (`INKLING2_WMMA_CTL_P=1`, `T >= 256`) + Prefix MoE Top-K Pruning (`INKLING2_MOE_TOPK_P=6`, `INKLING2_MOE_TAIL_EXACT=256`)**:
   - Reuses pre-converted `__half` weights via `k_router_wmma_f16`, `k_ctl_down_wmma_f16`, and `k_ctl_apply_wmma_f16` (preserving `tanhf` gating and scalar `CtlPJob` args for zero spills).
   - Prunes active routed experts from `K=8` to `K_eff=6` strictly for prefix tokens (`pos < prompt_end_pos - 256`) in `k_topk_p`; the last `256` prompt tokens and all decode tokens remain native `K=8`.

### Kernel ELF Resource Audit (`v0.2.0` Final Build, `llvm-readelf --notes`)

All `14` new/modified kernel instantiations compile cleanly with **`priv=0, vsp=0, ssp=0`**:

| Kernel Symbol | VGPR | SGPR | LDS (B) | Scratch (`priv`) | Spills (`vsp`/`ssp`) |
| --- | ---: | ---: | ---: | ---: | :---: |
| `k_topk_p` | 40 | 18 | 0 | 0 | 0 / 0 |
| `k_router_wmma_f16` | 124 | 12 | 32768 | 0 | 0 / 0 |
| `k_ctl_down_wmma_f16` | 130 | 32 | 32768 | 0 | 0 / 0 |
| `k_ctl_apply_wmma_f16` | 139 | 33 | 24576 | 0 | 0 / 0 |
| `k_sum_pairs` | 13 | 20 | 0 | 0 | 0 / 0 |
| `k_hist` / `k_scatter` | 3 / 9 | 7 / 18 | 0 | 0 | 0 / 0 |
| `k_sum_pairs_conv_resid_p` | 48 | 19 | 0 | 0 | 0 / 0 |
| `k_conv_state_sum8_p` | 12 | 12 | 0 | 0 | 0 / 0 |
| `k_build_k_minmax` | 9 | 12 | 0 | 0 | 0 / 0 |
| `k_select_quest_tiles` | 44 | 28 | 14880 | 0 | 0 / 0 |
| `attn_prefill_g384_pf` (2 instances) | 247 / 247 | 39 / 40 | 32768 / 35840 | 0 | 0 / 0 |
| `k_fuse_taps` (`dspark`) | 51 | 22 | 48 | 0 | 0 / 0 |

---

## 4. End-to-End Benchmarks & Quality Verification (`v0.2.0`, Zero Env Vars)

### Cold Prefill (`bench_prefill`, 2 reps mean, `ev_delta_ms = 0`)

| Target Length | Measured Tokens | Phase 9 `0-ULP` (tok/s) | **`v0.2.0` Default (tok/s)** | Gain vs Phase 9 | TTFT (`v0.2.0`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `1024` | `[1600, 1610]` | 1,744.7 | **1,862.2** | +6.7% | 0.862 s |
| `2048` | `[3155, 3174]` | 1,788.5 | **1,959.6** | +9.6% | 1.615 s |
| `4096` | `[6322, 6308]` | 1,763.4 | **1,958.8** | +11.1% | 3.224 s |
| `8192` | `[12673, 12608]` | 1,820.8 | **2,040.5** | +12.1% | 6.195 s |
| `16384` | `[25230, 25314]` | 1,764.5 | **2,094.9** | +18.7% | 12.064 s |
| `32768` | `[50443, 50507]` | 1,646.0 | **2,108.8** | **+28.1%** | **23.936 s** (-6.75 s) |

### Decode (`256` tok, 2 reps), 4x Concurrent, NIAH & Long-Context QA

- **1x Decode + DSpark (`8` runs)**: `57.91 tok/s` mean (`py_lru` **70.91**, `code_edit` **67.97**, `en_story` **47.74**, `zh_prose` **45.02**), **`8/8` bit-exact PASS** vs `0-ULP` Phase 9 (`ev_delta_ms = 0`).
- **4x Concurrent Decode (`2` reps)**: `errors = 0`, **`88.28 tok/s` wall / `94.58 tok/s` gen-window** (`median_first_spread_s = 0.1703`).
- **NIAH & Long-Context QA (`tools/bench_niah_quality.py`)**: **`15/15` NIAH PASS** across `8K / 16K / 32K x {10%, 30%, 50%, 70%, 90%}` (`pp = 2038.5 / 2043.5 / 2033.8 tok/s`), **`3/3` Long-Context QA PASS** (`6/6` keywords at `4K / 8K / 16K`, Jaccard vs `0-ULP` ref: `1.0 / 0.76 / 0.755`).
- **Lossless toggle (`INKLING2_LOSSY_PREFILL=0`)**: verified bit-exact SHA-256 against `0-ULP` long-prompt reference (`1024 -> b5eecaf116d8`, `4096 -> ba7406e03b04`).
