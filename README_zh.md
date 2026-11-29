[English](README.md) | **简体中文**

# inkling2-gufo-strix-halo (`v0.5.1`)

针对 **AMD Strix Halo (`gfx1151`, ROCm/HIP)** 深度优化的 [Gufo](https://github.com/gufo-org/gufo) `Inkling-2-Mini`（Thinking Machines 26B 3 次循环稀疏 MoE 模型）高性能推理扩展。

本项目基于上游 [`headbouyJB/inkling2-gufo`](https://github.com/headbouyJB/inkling2-gufo)（`v0.1.2`）构建，完整保留上游 MIT 协议与多模态 / 前缀缓存 / 工具调用兼容性，并在 **`v0.2.0` → `v0.5.1`** 中完成官方 **`incoai/Inkling-2-Mini-DFlash2`** 全原生 C++/HIP 移植与 RDNA 3.5 微架构极限压榨（全库 147 个 HIP 核 **`0` 寄存器/栈溢出**，所有 Greedy 单流与多并发 **`100% SHA-256 Bit-Exact`**）：

- **原生 `DFlash2` `W=4` 选择器束搜索树 + 32K 二元后缀直通（`v0.3.0`–`v0.5.1`）**：支持 `dflash2_inkling2_mini_q8_0.gguf`（零 LDS 双平面 `sudot4`、`Q4` Top-64 粗筛 → `Q8_0` Top-16 精排、4-Warp 向量化 `k_selector_beam_tree` ~35 µs、32K 滑窗 2-gram 无歧义零草稿快路），单流代码解码达 **`90.7–102.8 tok/s`**（较上游 `45.7 tok/s` 提速 **`2.0x–2.3x`**，较官方 Strata 提速 **`2.7x+`**）。
- **GPU `CompactSampleRows` 精确紧凑采样 + 全链路结构化约束投机（`v0.5.0`–`v0.5.1`）**：将 `200,064 × 4B` 全词表 D2H 拷贝压缩为 `1,568 B/槽` 的 `CompactSampleSummary`（配合 `JsonConstraint` 上下界 **Sandwich Certificate** 与单行按需回退，数学 `100%` 严格无损），在单流与 `2x–3x` 并发 `DecodeBatch` 下全面打通 `json_schema` / `tool_calls` 语法预剪枝树与 `0 ms` 强制语法快进（`1x tool` **`83.9 tok/s`**，`2x tool` **`83.8 tok/s`**，`2x json_schema` **`78.8 tok/s`**，`3x` 混合约束 **`86.1 tok/s`**）。
- **`0-ULP` 活跃 MoE 专家合并（`MoeCoalV2`）+ 联合 Roofline 森林验证（`VerifyForest`）+ 微思考硬控预算**：`nb >= 8` 宽树/多会话森林自动启用 `LPR=8` 零偏差专家合并，支持 `Block::kThinking` UTF-8 边界安全的微思考预算控制（如 `200 / 360` token），并配备启动期 `.gguf` `MADV_DONTNEED` 与 ELF `mlock` 防 KFD 队列驱逐护栏。
- **零衰减超长上下文冷预填充（`32K–69K` 稳定 `2,010–2,109 tok/s`）**：同时提供 `INKLING2_LOSSY_PREFILL=0` 全链路 `0-ULP` 无损预填充与默认受控稀疏加速模式（`8K–32K` NIAH `15/15` 全命中）。详见 [docs/dev/v051_native_dflash2_strix_halo.md](docs/dev/v051_native_dflash2_strix_halo.md) 与 [docs/dev/v020_strix_halo_dspark_prefill.md](docs/dev/v020_strix_halo_dspark_prefill.md)。

---

## 实测性能总览（AMD Ryzen AI Max+ 395 / `gfx1151` / `UD-Q4_K_XL`）

> 测试平台：128 GiB LPDDR5X-8000 UMA 内存、Gufo `v0.35.0`、`dflash2_inkling2_mini_q8_0.gguf`、全程 ROCm KFD 队列驱逐 `ev_delta_ms = 0`，全部 Greedy 用例 `100% SHA-256 Bit-Exact`。

### 1. 单流、结构化约束与多会话并发对比（`v0.5.1`）

| 评测场景 | Strata 调优版 | 上游 `v0.1.2` (无草稿) | `v0.2.0` (`+ DSpark`) | **`v0.5.1` (`+ Native DFlash2`)** | 相对上游提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1x `py_lru` 代码 (`temp=0`, tok/s)** | 38.18 | 45.76 | 70.91 | **90.68** | **+98.2%** |
| **1x `code_edit` 重构 (`temp=0` / `top_p=0.95`)** | 36.81 | 45.67 | 67.97 / 49.45 | **80.40 / 90.60** | **+76.0% / +98.4%** |
| **1x `gsm8k` 数学推理 (`temp=0`, tok/s)** | — | ~45.7 | 74.66 | **90.30** | **+97.6%** |
| **1x `3.5K` 长代码重构 (`temp=0` / `top_p=0.95`)** | — | ~44.5 | ~68.0 | **102.80 / 99.30** | **+131.0% / +123.1%** |
| **1x `json_schema` / 强制 `tool_call` (`temp=0`)** | — | ~45.0 | — | **78.65 / 83.93** | **+74.8% / +86.5%** |
| **2x 并发 `json_schema` (`temp=0` / `top_p=0.95`)** | — | ~58.5 | — | **78.80 / 80.53** | **单路达 `43.7–48.3`** |
| **2x 并发强制 `tool_call` (`temp=0`, Wall tok/s)** | — | ~57.8 | — | **83.75** | **单路达 `49.7–51.4`** |
| **3x 混合并发 (`json_schema`+`tool`+`py`, Wall)** | — | ~68.6 | — | **86.06** | **+25.4% (`3/3` Exact)** |
| **2x 无约束并发 (`py_lru`+`gsm8k`, Wall tok/s)** | 61.22 | 83.94 | 88.28 (4x) | **88.18 (2x) / 90.80 (4x)** | **Bit-Exact 零掉率** |

### 2. 冷启动长上下文预填充对比（`1K -> 69K`, `tok/s`）

| 上下文档位 | 实测 Token 数 | llama.cpp HIP | 上游 `v0.1.2` | `INKLING2_LOSSY_PREFILL=0` (`0-ULP`) | **默认预填充模式** | 相对上游提速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1K` / `4K`** | ~1.6K / ~6.3K | ~345 | 1,272.5 / 1,326.1 | 1,744.7 / 1,763.4 | **1,862.2 / 1,958.8** | **+46.3% / +47.7%** |
| **`8K` / `16K`** | ~12.6K / ~25.3K | ~181–205 | 1,331.4 / 1,298.8 | 1,820.8 / 1,897.7 | **2,040.5 / 2,094.9** | **+53.3% / +61.3%** |
| **`32K` / `69K`** | ~50.5K / ~69.4K | — | 1,222.3 | 1,646.0 / **2,010.1** | **2,108.8** | **+72.5%（零衰减）** |

---

## 模型权重准备（含 `DFlash2` GGUF 一键转换）

需自行下载 GGUF 权重（仓库不含权重，推荐 Unsloth / ggml-org 主模型 + 官方 `incoai/Inkling-2-Mini-DFlash2` 草稿器）：

- **主模型**：`Inkling-2-Mini-UD-Q4_K_XL.gguf`（`16.42 GiB`）
- **Native DFlash2 投机草稿器（强烈推荐，`v0.5.1` 主力）**：使用内置脚本将 [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) 转换为 `Q8_0` GGUF（`593.92 MiB`）：
  ```sh
  huggingface-cli download incoai/Inkling-2-Mini-DFlash2 --local-dir ./hf_dflash2
  python3 tools/convert_inkling_dflash2_gguf.py --hf-dir ./hf_dflash2 --out-dir ./models --modes q8_0
  ```
- **DSpark 投机草稿器（兼容保留）**：`dspark-Inkling-2-Mini-Q8_0.gguf`
- **视觉投影权重（可选，开启 `--mmproj` 多模态图片输入）**：`mmproj-Inkling-2-Mini-Q8_0.gguf`

### 推荐生产启动命令（`DFlash2` + 多模态 + 3 会话并发）

```sh
gufo serve --host 127.0.0.1 --port 8081 llm \
  --model ./models/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --mmproj ./models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --speculative dflash2 --dflash-model ./models/dflash2_inkling2_mini_q8_0.gguf \
  --sessions 3 --context 524288
```

---

### 推荐客户端 / Agent（DSH）最佳生成参数与桥接器

经单文件复杂交互应用端到端实测与真机浏览器校验，推荐日常代码/Agent 场景采用 **`minimal`（200 token 微思考）+ `temperature=0.2, top_p=0.95` + `max_tokens=32768`**（3.6s 完成前置规划后命中 `W=4` `VerifyTreeSampled` 高速出码，比 0 思考盲写快 36–58s 且消除语法滑点）：

- **轻量 OpenAI / DSH 兼容桥接器**：`node tools/inkling2_openai_bridge.mjs`（默认 `:8082 -> :8081`，自动完成 `tools` JSON Schema 属性字母序重排、`200 / 360 / 1200` 阶梯思考预算注入、缺省 `temp=0.2 / top_p=0.95` 注入、`max_tokens<=96` 标题请求免思考快路及可选 `sharp` WebP→JPEG 转换）。
- **DeepSeek Harness (`dsh`) 即插即用配置模板**：见 [`docs/dsh_inkling2_settings.yaml`](docs/dsh_inkling2_settings.yaml)。

---

## 安装与构建

### 方式一：通过 Gufo 扩展命令直接安装（需 Gufo 携带扩展 SDK）

```sh
gufo extension install https://github.com/Anothers/inkling2-gufo-strix-halo@v0.5.1 --yes
gufo extension list
# 期望输出: inkling2 0.5.1 [installed, ready]
```

### 方式二：集成至 Gufo 源码树编译（推荐开发者使用）

前置要求：`Gufo v0.35.0` 源码（`0260e11`）、ROCm（面向 `gfx1151`）、CMake >= 3.27 与 Ninja，详见 [BUILD.md](BUILD.md)：

```sh
export GUFO_EXTENSION_DIRS=/path/to/inkling2-gufo-strix-halo
cmake -S /path/to/gufo -B /path/to/gufo/build -G Ninja \
  -DGUFO_HIP_ARCHITECTURES=gfx1151 -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build /path/to/gufo/build -j 16 --target gufo
```

---

## 运行与评测

### 启动服务（启用 DSpark 投机解码与 Vision）

```sh
gufo serve --host 127.0.0.1 --port 5830 llm \
  --model /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --mmproj /path/to/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --speculative dspark \
  --dspark-model /path/to/dspark-Inkling-2-Mini-Q8_0.gguf \
  --context 65536 --sessions 4 \
  --cache-ram-bytes off
```

> 若使用 OpenAI `/v1/chat/completions` 接口，`model` 字段请填 `"inkling-2-mini"`；关闭思考链可传递 `"chat_template_kwargs": {"enable_thinking": false}` 或 `"reasoning_effort": "none"`。

### 复现长上下文 NIAH & QA 评测

```sh
python3 tools/bench_niah_quality.py --url http://127.0.0.1:5830 --output runs/niah_quality.json
```

---

## 核心环境变量说明

正常使用无需设置任何环境变量。如需在纯无损模式与极限长文本吞吐间切换或做实验调优，可配置以下运行时开关（前缀缓存会自动将数值相关开关纳入 checkpoint 校验签名，避免跨模式误恢复）：

| 环境变量 | 默认值 | 说明 |
| --- | :---: | --- |
| `INKLING2_LOSSY_PREFILL` | `1` | `v0.2.0` 受控有损预填充总开关；**设为 `0` 立即切换至全链路 `0-ULP` 无损预填充**（纳入缓存签名） |
| `INKLING2_SPARSE_ATTN_P` | `1` | 启用 Quest 块稀疏全局注意力（`INKLING2_LOSSY_PREFILL=1` 时有效，纳入缓存签名） |
| `INKLING2_SPARSE_TOPK` | `2048` | Quest 每 Query 块保留的全局 KV token 预算（按 64-token 块夹逼至 `[1024, 4096]`，纳入缓存签名） |
| `INKLING2_DSPARK_LAZY_P` | `1` | 无损跳过前缀无用 SWA tap 与 DSpark `frnn_ring` 状态写入（`pos0+n <= prompt_end-2048`） |
| `INKLING2_WMMA_CTL_P` | `1` | `T >= 256` 时使用 FP16 WMMA 加速 `Router` 与 `LoopController`（`0` 回退 F32 核，纳入缓存签名） |
| `INKLING2_MOE_TOPK_P` | `6` | 前缀 MoE 有效活跃专家数（范围 `[4..8]`，`8` 为全展开；纳入缓存签名） |
| `INKLING2_MOE_TAIL_EXACT` | `256` | Prompt 末尾保持原生 `K=8` 无损精度的 token 保护长度（纳入缓存签名） |
| `INKLING2_FAST_ATTN_P` | `4` | 全局预填充注意力内核选择（`4`=12-wave XOR、`5`=pad LDS、`3`=8-wave `g256`、`0`=原版；纳入缓存签名） |
| `INKLING2_DSPARK_TREE` | `1` | 启用 GPU `W=4` 束搜索树投机采样（设为 `0` 退回线性草稿） |
| `INKLING2_BEAM_STEPS` | `3` | DSpark 束搜索最大扩展深度（范围 `3..7`） |
| `INKLING2_DSPARK_Q4_HEAD` | `1` | DSpark 启用片上 Q4 粗筛头 + Top-512 Q8 精确重评分 |
| `INKLING2_DSPARK_GRAPH` | `1` | 为 DSpark 草稿与验证开启 HIP Graph 捕获 |
| `INKLING2_GPU_ARGMAX` | `1` | 贪婪采样启用设备端 `ArgmaxRows`（跳过 6.4 MB D2H logits 拷贝） |
| `INKLING2_EWMA_GAMMA` | `0.78` | 投机接受率无偏几何移动平均衰减系数 |
| `INKLING2_SUFFIX_FAST` | `0` | 设为 `1` 开启长后缀 n-gram 无草稿器快路径（适合高度重复代码库） |

> 完整基础环境变量列表与构建故障排查请参阅英文文档 [README.md](README.md#environment-switches)、[BUILD.md](BUILD.md) 与研发详情 [docs/dev/v020_strix_halo_dspark_prefill.md](docs/dev/v020_strix_halo_dspark_prefill.md)。

---

## 致谢与开源协议

- 感谢上游项目 **[headbouyJB/inkling2-gufo](https://github.com/headbouyJB/inkling2-gufo)** 奠定了 `Gufo` 下的 `Inkling 2 Mini` 核心运行时、NVFP4 解码核与完备测试基准。
- 感谢 [Gufo](https://github.com/gufo-org/gufo)（MIT）、[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)（MIT）、Thinking Machines 与 Unsloth。
- 本仓库采用 **MIT License** 开源，详见 [LICENSE](LICENSE) 与 [THIRD_PARTY.md](THIRD_PARTY.md)（不包含模型权重文件）。
