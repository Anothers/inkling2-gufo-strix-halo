[English](README.md) | **简体中文**

# inkling2-gufo-strix-halo (`v0.2.0`)

针对 **AMD Strix Halo (`gfx1151`, ROCm/HIP)** 深度优化的 [Gufo](https://github.com/gufo-org/gufo) `Inkling-2-Mini`（Thinking Machines 26B 3 次循环稀疏 MoE 模型）高性能推理扩展。

本项目基于上游 [`headbouyJB/inkling2-gufo`](https://github.com/headbouyJB/inkling2-gufo)（`v0.1.2`）构建，完整保留上游 MIT 协议与多模态 / 前缀缓存 / 工具调用兼容性，并在 **`v0.2.0`** 中新增超过 **10,500 行** HIP/C++ 微架构与算法级优化，包括：

- **原生 DSpark GPU `W=4` 束搜索树投机解码**：支持 `dspark-Inkling-2-Mini-Q8_0.gguf`（片上 Q8→Q4 粗筛头 + Top-512 精确 Q8 重打分、HIP Graph 捕获、零状态变异树验证 `VerifyTreeGreedy`、设备端 `ArgmaxRows`、概率代价表自适应树深控制器）。
- **零寄存器溢出 GEMV 与 4 路高并发批调度**：消除多行 GEMV `VGPR` 溢出与私有栈访问（`priv=0, vsp=0, ssp=0`），4 路并发解码生成窗吞吐达 **`94.58 tok/s`**。
- **彻底消除长上下文预填充衰减（`32K` 突破 `2,108.8 tok/s`）**：结合 `-O3 -g0`、`BK=32 128x128` WMMA、`32 MB` MALL 复用与默认开启的受控稀疏优化（Quest 块稀疏全局注意力 `top-2048` + 无损 DSpark SWA 前缀跳过 + FP16 WMMA 控制器/路由 + 前缀 MoE `K=6` 裁剪与末 `256` token 精确保护）。
- **无损回退开关与严格质量守门**：短文本与所有生成步维持 **`0-ULP` 比特精确一致**；`8K–32K` 大海捞针 **`15/15` 全命中**、长文摘要 **`3/3` 全通过**；设置 `INKLING2_LOSSY_PREFILL=0` 即可一键切回全链路 `0-ULP` 无损预填充。

---

## 实测性能总览（AMD Ryzen AI Max+ 395 / `gfx1151` / `UD-Q4_K_XL`）

> 测试平台：128 GiB LPDDR5X-8000 UMA 内存、Gufo `v0.35.0`、`temperature=0, seed=42, enable_thinking=false, --cache-ram-bytes off`，全程 ROCm KFD 队列驱逐 `ev_delta_ms = 0`。

### 1. 解码与多路并发对比

| 指标 | Strata SQ-20 优化版 | 上游 `inkling2 v0.1.2` (无草稿) | **`v0.2.0` (`+ DSpark`)** | 相对上游提升 |
| --- | ---: | ---: | ---: | ---: |
| **1x `py_lru` 代码（tok/s）** | 38.18 | 45.76 | **70.91** | **+55.0%** |
| **1x `code_edit` 代码重构（tok/s）** | 36.81 | 45.67 | **67.97**（峰值 68.21） | **+48.8%** |
| **1x `en_story` 英文散文（tok/s）** | 30.99 | 45.80 | **47.74** | +4.2% |
| **1x `zh_prose` 中文散文（tok/s）** | 30.30 | 45.68 | **45.02** | 基本持平（自动退避防倒退） |
| **1x 4 题综合均值（tok/s）** | 34.07 | 45.73 | **57.91**（`8/8` Bit-Exact） | **+26.6%** |
| **4x 并发 Wall / 生成窗（tok/s）** | 61.22 / 62.38 | 83.94 / 89.36 | **88.28 / 94.58**（`errors=0`） | **+5.2% / +5.8%** |

### 2. 冷启动长上下文预填充对比（`1K -> 32K`, `tok/s`）

| 上下文档位 | 实测 Token 数 | llama.cpp HIP | 上游 `v0.1.2` | `v0.2.0` 纯无损模式 (`LOSSY=0`) | **`v0.2.0` 默认模式** | 相对上游提速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1K`** | ~1,605 | ~345 | 1,272.5 | 1,744.7 | **1,862.2** | **+46.3%** |
| **`2K`** | ~3,165 | 344.6 | 1,300.3 | 1,788.5 | **1,959.6** | **+50.7%** |
| **`4K`** | ~6,315 | — | 1,326.1 | 1,763.4 | **1,958.8** | **+47.7%** |
| **`8K`** | ~12,641 | — | 1,331.4 | 1,820.8 | **2,040.5** | **+53.3%** |
| **`16K`** | ~25,272 | ~181–205 | 1,298.8 | 1,764.5 | **2,094.9** | **+61.3%** |
| **`32K`** | ~50,475 | — | 1,222.3（41.30s） | 1,646.0（30.69s） | **2,108.8（23.94s）** | **+72.5%（零衰减）** |

### 3. 长上下文质量守门（`tools/bench_niah_quality.py`）

- **NIAH 大海捞针**：`8K / 16K / 32K × {10%, 30%, 50%, 70%, 90%}` 共 **`15/15` 全部精确命中**（NIAH 均值 `2038.5 / 2043.5 / 2033.8 tok/s`）。
- **多实体精确摘要 QA**：`4K / 8K / 16K` 共 **`3/3` 全过（`6/6` 关键数值/人名关键词全命中）**。

---

## 模型权重准备

需自行下载 GGUF 权重（仓库不含权重，推荐 Unsloth / ggml-org 版本）：

- **主模型**：`Inkling-2-Mini-UD-Q4_K_XL.gguf`（`16.42 GiB`，亦兼容 `UD-IQ4_XS`、`UD-Q8_K_XL`、`Q8_0` 等格式）
- **DSpark 投机草稿器（推荐开启）**：`dspark-Inkling-2-Mini-Q8_0.gguf`
- **视觉投影权重（可选，开启 `--mmproj` 多模态图片输入）**：`mmproj-Inkling-2-Mini-Q8_0.gguf`

---

## 安装与构建

### 方式一：通过 Gufo 扩展命令直接安装（需 Gufo 携带扩展 SDK）

```sh
gufo extension install https://github.com/Anothers/inkling2-gufo-strix-halo@v0.2.0 --yes
gufo extension list
# 期望输出: inkling2 0.2.0 [installed, ready]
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
