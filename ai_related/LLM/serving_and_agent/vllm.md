# vLLM 部署、观测与调优速查手册

> [← 返回 LLM 目录](../README.md) · 官方文档：[vLLM Docs](https://docs.vllm.ai/) · [CLI Serve 参数](https://docs.vllm.ai/en/latest/cli/serve.html)

面向长上下文（256K / 1M）、多模态（VL）及 Agent（Reasoning + Tool Call）场景的 vLLM 实战笔记。按 **「懂原理 → 上线前核对 → 配参数启动 → `curl` 体检 → 压测调优与扩缩容 → 排错」** 的真实工作流编排，兼顾**系统复习**与**临场速查**。

**高频速查直达**：[显存与卡数速算](#22-卡数与显存速算) · [核心参数速查](#31-核心参数速查) · [启动脚本模板](#32-标准启动脚本与启动前自检) · [`curl` 负载体检](#42-服务负载与吞吐体检curl-速查) · [吞吐瓶颈调优](#51-吞吐瓶颈定位与调优速查) · [无损扩缩容](#52-多实例无损扩缩容与探针) · [报错排错](#六常见报错与排错速查)

---

## 一、先懂原理：3 分钟建立 vLLM 心智模型

先看清一条请求在 vLLM 里是怎么跑的，后面所有参数就都串联起来了：

```text
用户请求（Prompt）
  │
  ▼  1. Prefill（首字计算，吃算力）
  │     • 开启 --enable-prefix-caching：命中的历史前缀直接跳过计算
  │     • 开启 --enable-chunked-prefill：超长输入按 --max-num-batched-tokens 切块，与 Decode 穿插执行
  ▼  2. 写入 KV Cache（吃显存）
  │     • 总容量由 --gpu-memory-utilization 和 --kv-cache-dtype 决定
  │     • 显存打满（>95%）会触发 Preemption（踢出请求重算），吞吐断崖下跌
  ▼  3. 并发 Decode（逐 token 生成，吃显存带宽）
  │     • 单实例同时在跑的请求数上限由 --max-num-seqs 控制
  │     • 多卡间每层做通信：能小 TP 多副本，就别无谓拉大 TP
  ▼  4. 输出解析（Agent 关键）
        • --reasoning-parser 剥离思考链，--tool-call-parser 解析结构化工具调用
```

**记住 3 条核心铁律**：
1. **显存决定“能装多少上下文与并发”**：权重占完后，剩下的显存全是 KV Cache；KV 池越大，不仅并发更高，**Prefix Cache 留存的历史轮次越多，命中率越高，反而越省算力**。
2. **吞吐优化优先“小 TP + 多副本”**：只要小 TP（如 `TP=2`）能放下权重和目标 KV Cache，同样 8 卡跑 **4 × `TP=2`** 通常比 **2 × `TP=4`** 总吞吐高 **20%~35%**（每层少一半跨卡 AllReduce 通信）。
3. **调参先看指标再动手**：先看 `/metrics` 判断卡在并发上限（`Waiting > 0` 但 KV 空）、显存上限（KV > 90%）、还是算力/通信上限，绝不盲调。

---

## 二、上线前准备：环境、卡数与模型核对

### 2.1 环境安装与必设环境变量

新架构模型（如新一代 Qwen / MoE / VL）强依赖特定版本的 `vllm` 与 `transformers`，优先使用验证过的容器镜像，或在独立环境中锁版本：

```shell
conda create -n vllm python=3.12 -y && conda activate vllm
pip install uv && uv pip install "vllm==<target_version>"
```

> 集群共享盘环境下，尽量使用镜像内置或本地化 Python/`vllm`，避免 `PATH` 混入慢速网络盘导致导入极慢或依赖错位。

| 环境变量 | 推荐值 | 作用 |
| :--- | :--- | :--- |
| `VLLM_USE_MODELSCOPE` | `0` | 禁用 ModelScope 拦截，强制读本地权重，防止离线环境触发 Hub 拉取 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `1800` | 拉长初始化超时（秒）；长上下文 + 量化 + CUDA Graph 预热耗时较长，防误杀 |
| `VLLM_USE_RUST_FRONTEND` | `0` | 关闭 Rust 前端；复杂自定义模板或特定版本存在兼容性问题时更稳妥 |
| `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` | `0` | 放行超大请求体（如多模态 base64 截图超过默认 32 MiB 时必设） |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | `1` | 彻底禁止离线集群尝试联网请求 HuggingFace |

### 2.2 卡数与显存速算

拿到新模型先做两行粗估，避免反复试错 OOM：

1. **单卡权重显存**（MoE 按**总参数量**算，不按激活参数量）：
   $$\text{单卡权重显存} \approx \frac{\text{总参数量} \times \text{每参数字节数}}{\text{TP}}$$
   BF16/FP16 = `2 B/param`，FP8 = `1 B/param`，INT4 = `0.5 B/param`（若有 N-gram 等超大嵌入表卸载到 CPU，则从 GPU 参数量中扣除）。
2. **可用 KV Cache 空间**：
   $$\text{单卡可用 KV 显存} \approx \text{单卡显存} \times \text{gpu\_memory\_utilization} - \text{单卡权重} - \text{激活与 CUDA Graph 余量（约 5-10 GB）}$$

**选型口诀**：
- **单卡/小 TP 放得下** → 优先扩多副本（或 `--data-parallel-size`），少跨卡通信、总吞吐最高；
- **放不下或极端长文（如满载 1M）KV 吃紧** → 在**单机 NVLink 内**扩 TP；
- **MoE 超大模型** → 结合 `TP/DP + EP`（`--enable-expert-parallel`）；
- **单机 8 卡仍放不下** → 跨机加 PP（Ray 后端）。

### 2.3 新模型接入 6 步核对清单

迁移部署新模型（尤其是新一代 Qwen / MoE / VL）时，写启动命令前先查完这 6 项：

| 序号 | 核对项 | 检查方法与动作 |
| :--- | :--- | :--- |
| 1 | **架构与版本支持** | 查 `config.json` 的 `architectures`，确认当前 `vllm` / `transformers` 原生支持 |
| 2 | **是否预量化** | 查 `config.json` 是否已有 `quantization_config`（已量化勿叠加在线 `--quantization`） |
| 3 | **并行与卸载策略** | 按 2.2 节估显存；MoE 评估 `--moe-backend` / EP；含超大 N-gram 表评估 CPU offload |
| 4 | **上下文与调度上限** | 查 `max_position_embeddings` 与 `rope_scaling`，设定 `--max-model-len` 与调度参数 |
| 5 | **是否多模态（VL）** | 纯文本删掉 `--mm-*` / `--limit-mm-per-prompt`；VL 必限像素或单请求图数防 OOM |
| 6 | **Tokenizer 与 Parser** | 自定义 tokenizer 必加 `--trust-remote-code`；用 `vllm serve --help \| grep -A 5 -E "tool-call-parser\|reasoning-parser"` 核对当前版本精确 parser 名 |

**1 秒零显存确认架构支持**：

```bash
jq '{architectures, model_type, transformers_version}' "$MODEL_DIR/config.json"
python -c "from vllm.model_executor.models.registry import ModelRegistry; print('<ArchName>' in ModelRegistry.get_supported_archs())"
python -c "from transformers import AutoConfig; print(type(AutoConfig.from_pretrained('$MODEL_DIR', trust_remote_code=True)))"
```

---

## 三、启动配置：核心参数速查与脚本模板

### 3.1 核心参数速查

#### A. 并行、精度与算子

| 参数 | 常用值 | 含义与选型要点 |
| :--- | :--- | :--- |
| `--tensor-parallel-size` (`-tp`) | `2` / `4` / `8` | 张量并行卡数；留在单机 NVLink 内，需整除注意力头数（尤其是 GQA 的 `num_key_value_heads`） |
| `--data-parallel-size` (`-dp`) | `1` / `2` / `4` | 数据并行副本数；单组 TP 能放下时，扩 DP 或多实例比拉大 TP 吞吐更高 |
| `--pipeline-parallel-size` (`-pp`) | `1` / `${NUM_NODES}` | 流水线并行阶数；单机放不下需要跨机时启用 |
| `--enable-expert-parallel` | 开关 | MoE 跨卡切分专家权重，降低单卡专家显存与通信 |
| `--moe-backend` | `triton` / 默认 | MoE 底层算子；`triton` 最稳兼容好，Hopper（H800）大 batch 下默认融合后端通常快 10%~25%（切前先单副本验证） |
| `--engram-config` | `'{"cpu_offload":true}'` | 将超大 N-gram 查表权重卸载到主机内存（如 Qwen4 的 20B N-gram），省出大量 GPU 显存 |
| `--dtype` | `bfloat16` | 主计算精度；Ampere/Hopper 及更新架构首选 `bfloat16` |
| `--quantization` | `fp8` / `fp8_per_tensor` | 在线权重量化；预量化权重勿重复指定 |
| `--kv-cache-dtype` | `auto` / `fp8` / `nvfp4` | KV Cache 精度；`auto` 跟随 BF16；原生 QAT 支持的 `nvfp4`（配合 `--attention-config.indexer_kv_dtype fp8`）可将 KV 池放大 3~4 倍 |

#### B. 长上下文与批调度

| 参数 | 常用值 | 含义与选型要点 |
| :--- | :--- | :--- |
| `--max-model-len` | `262144` / `1048576` | 单请求最大总长度（输入 + 输出），不可超过模型支持上限 |
| `--gpu-memory-utilization` | `0.85` / `0.92` | 预分配显存占比；多模态/长上下文建议从 `0.85` 起步，确认稳定后再提到 `0.90~0.92` |
| `--max-num-seqs` | `32` / `64` / `128` | **单实例**最大并发请求数（多副本总上限 = 单实例 × 副本数）；过高会触发抢占或增加 CUDA Graph 开销 |
| `--max-num-batched-tokens` | `8192` / `16384` | **单步迭代**最大打包 token 数（Prefill + Decode 合计）；`8192` 延迟稳，`16384` 离线 Rollout/评测总吞吐更高 |
| `--enable-prefix-caching` | 开关 | **Agent 必开**；复用相同前缀的 KV Cache，KV 充裕时多轮命中率常达 85%~93% |
| `--enable-chunked-prefill` | 开关 | **长上下文必开**；按 `--max-num-batched-tokens` 切块 Prefill，与 Decode 穿插执行防卡死 |

> **硬约束**：若关闭 `--enable-chunked-prefill` 且 `--max-num-batched-tokens < --max-model-len`，处理长请求会直接报错。

#### C. 多模态（Vision-Language，纯文本跳过）

| 参数 | 常用值 | 含义与选型要点 |
| :--- | :--- | :--- |
| `--mm-encoder-tp-mode` | `data` | 视觉编码器（ViT）按图做数据并行，吞吐通常优于 `weights` |
| `--mm-processor-kwargs` | `'{"max_pixels":3686400}'` | 限制单图最大像素（约 `1920×1920`），防高清图展开成上万 visual token 撑爆显存 |
| `--limit-mm-per-prompt` | `'{"image":16,"video":0}'` | 限制单请求携带的多模态对象上限，防异常请求 OOM |

#### D. Reasoning、Tool Call 与模板（Agent 最易踩坑）

| 参数 | 常用值 | 含义与选型要点 |
| :--- | :--- | :--- |
| `--trust-remote-code` | 开关 | 模型自带自定义 tokenizer/processor（如 Qwen4 `tokenization_qwen4.py`）时必开 |
| `--enable-auto-tool-choice` | 开关 | 允许客户端传 `tool_choice="auto"`；开 `--tool-call-parser` 前必开 |
| `--tool-call-parser` | `qwen4` / `qwen3_coder` / `hermes` | 解析工具调用为结构化 `tool_calls` 数组，需与模型代际严格对应 |
| `--reasoning-parser` | `qwen4` / `qwen3` / `deepseek_r1` | 剥离思考链避免污染 `content`。**注意**：不同版本 vLLM 输出字段名可能是 `reasoning` 或 `reasoning_content`，调用侧建议兼容读取 |
| `--chat-template` | `${CHAT_TEMPLATE}` | 仅需覆盖默认模板时使用；自带原生 tokenizer 的新模型（如 Qwen4）无需强行外挂旧模板 |
| `--chat-template-content-format` | `openai` | 多模态或 OpenAI 标准 content list 格式时建议显式指定 |

### 3.2 标准启动脚本与启动前自检

保持变量全部置顶、自包含，方便直接复用到容器启动命令或本地脚本：

```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. 模型与服务配置
MODEL_DIR="${MODEL_DIR:-/path/to/hf_checkpoint}"
MODEL_NAME="${MODEL_NAME:-my_served_model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# 2. 关键环境变量
export VLLM_USE_MODELSCOPE=0
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_HTTP_MAX_REQUEST_BODY_SIZE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 3. 启动（exec 让 vLLM 作为 PID 1 直接接收 SIGTERM 优雅释放显存）
exec vllm serve "$MODEL_DIR" \
  --served-model-name "$MODEL_NAME" \
  --host "$HOST" --port "$PORT" \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --kv-cache-dtype auto \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --limit-mm-per-prompt '{"image": 16, "video": 0}'
```

大模型冷启动耗时较长，正式拉起前可按需跑轻量自检（展开查看）：

<details>
<summary>展开：Pre-flight 分片完整性自检 & 零显存 CLI 参数干跑（Python）</summary>

1. **Pre-flight 完整性自检**（1 秒暴露版本错位、模板不可读、safetensors 分片缺失）：

```python
import importlib.metadata as md
import json, os, sys
from pathlib import Path
from vllm import envs


def preflight_check(model_dir: str, template_path: str = "", expected_vllm: str = "") -> None:
    """启动前校验 vLLM 版本、环境变量、模板与 HF 权重分片完整性。"""
    model = Path(model_dir)
    version = md.version("vllm")
    package = Path(md.distribution("vllm").locate_file("vllm")).resolve()
    print(f"Python {sys.version.split()[0]} ({sys.executable}), vLLM {version} ({package})")

    if expected_vllm and version.split("+")[0] != expected_vllm:
        raise SystemExit(f"Expected vLLM {expected_vllm}, got {version}")
    if template_path:
        tpl = Path(template_path)
        if not tpl.is_file() or not os.access(tpl, os.R_OK):
            raise SystemExit(f"Missing or unreadable chat template: {tpl}")

    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    index_path = model / "model.safetensors.index.json"
    if index_path.is_file():
        shards = set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values())
        missing = [
            f for f in sorted(shards)
            if not ((model / f).is_file() and (model / f).stat().st_size > 0 and os.access(model / f, os.R_OK))
        ]
        if missing:
            raise SystemExit(f"Incomplete or unreadable shards ({len(missing)}): {missing[:5]}")
    if envs.VLLM_USE_MODELSCOPE:
        raise SystemExit("Unexpected ModelScope override (VLLM_USE_MODELSCOPE != 0)")

    print("Validated local HF checkpoint:", model.name, config.get("architectures"))
```

2. **零显存 `--check-only` 参数干跑**（不占卡、不加载权重，验证整串 `vllm serve` 参数合法性）：

```python
import sys
from vllm.entrypoints.cli.serve import cmd_init
from vllm.utils.argparse_utils import FlexibleArgumentParser

# 用法：python check_args.py serve /path/to/model --tensor-parallel-size 4 ...
parser = FlexibleArgumentParser()
cmd = cmd_init()[0]
cmd.subparser_init(parser.add_subparsers(dest="subparser"))
parsed = parser.parse_args(sys.argv[1:])
cmd.validate(parsed)
print("vLLM serve arguments parsed and validated. Server not started.")
```

> 小技巧：若容器里 `python` 与 `vllm` 不在同一环境，通过 `head -n 1 $(command -v vllm)` 读取 shebang 定位匹配 Python。

</details>

### 3.3 什么时候需要 Ray（多机部署 3 条原则）

> **先分清**：单机多卡（默认 `mp` 多进程后端）以及**多副本水平扩容**（每个副本是独立完整模型，由负载均衡分发）都**不需要 Ray**；只有**单个模型太大、单机 8 卡放不下，必须把同一个模型跨机切分**（`PP > 1` 或跨机 `TP`）时才需要起 Ray。

Ray 基础拉起命令见 [deploy_and_request.md](./deploy_and_request.md#使用-vllm-部署)，跨机只抓 3 条：
- **机内 TP，跨机 PP**：`--tensor-parallel-size` 吃满单机 NVLink，`--pipeline-parallel-size` 设为节点数。
- **所有节点环境一致**：镜像、Python/`vllm` 路径、权重挂载路径在 Head 与 Worker 完全一致。
- **多网卡显式绑网卡**：建链超时时显式设置 `NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`。

---

## 四、上线验收与实时体检（`curl` 速查）

先定义目标服务地址变量：

```bash
URL="http://<service-host>:8000"
```

### 4.1 上线冒烟验证（健康 + 模型 + Reasoning & Tool Call）

不要只测 `/health`，务必用带 `tools` 的请求确认思考链与工具调用均已正确结构化解析：

```bash
# 1. 健康检查与已加载模型信息
curl -sS -w "HTTP %{http_code}\n" "${URL}/health"
curl -sS "${URL}/v1/models" | jq '.data[] | {id, max_model_len, root}'

# 2. Reasoning + Tool Call 冒烟
curl -sS "${URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my_served_model",
    "messages": [{"role": "user", "content": "查一下北京今天的天气"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "获取指定城市天气",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto",
    "max_tokens": 512
  }' | jq '.choices[0].message | {content, reasoning, reasoning_content, tool_calls}'
```

**通过标准**：`reasoning`（或 `reasoning_content`）非空且不混入 `content`；`tool_calls` 为结构化数组且 `content` 为 `null`（不裸露 `<tool_call>` 文本）。

### 4.2 服务负载与吞吐体检（`curl` 速查）

vLLM 默认在 `/metrics` 暴露全量 Prometheus 指标，无需进容器，4 条命令看透服务状态：

#### ① 查实际生效的 KV Cache 参数与理论容量

```bash
curl -sS "${URL}/metrics" | grep '^vllm:cache_config_info{' \
  | grep -oE '(cache_dtype|gpu_memory_utilization|kv_cache_size_tokens|kv_cache_max_concurrency|num_gpu_blocks|enable_prefix_caching)="[^"]+"'
```

- `cache_dtype` / `gpu_memory_utilization`：确认量化与显存占比已按预期生效；
- `kv_cache_size_tokens`：单实例 KV 池总容量（如 `16,975,624` ≈ 17M tokens）；
- `kv_cache_max_concurrency`：所有请求均打满 `max_model_len` 时的最坏并发倍数。

#### ② 查当前瞬时负载、排队、KV 占用、抢占与报错

```bash
curl -sS "${URL}/metrics" | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total|request_success_total)\{'
```

| 字段 | 判读标准 |
| :--- | :--- |
| `num_requests_running` | 当前在跑并发数；长期贴近 `--max-num-seqs` 说明单实例并发配额已满 |
| `num_requests_waiting` | 排队数；持续 > 0 时结合下方 KV 占用决定加并发还是扩显存/副本 |
| `kv_cache_usage_perc` | KV 池占用比例（`0.35` = 35%）；逼近 `0.90+` 为高危警戒线 |
| `num_preemptions_total` | 显存不足触发的抢占重算次数；理想值 `0` |
| `request_success_total` | 按 `stop` / `length` / `abort` / `error` 统计完成情况，核对有无异常中断 |

#### ③ 查累计平均延迟（TTFT / 单流 OTPS）与前缀命中率

```bash
curl -sS "${URL}/metrics" | grep -E '^vllm:(prompt_tokens_total|generation_tokens_total|prefix_cache_queries_total|prefix_cache_hits_total|time_to_first_token_seconds_(sum|count)|inter_token_latency_seconds_(sum|count))\{'
```

- **前缀命中率** = `prefix_cache_hits_total / prefix_cache_queries_total`（多轮 Agent 理想 `80%~95%`）
- **平均 TTFT（秒）** = `time_to_first_token_seconds_sum / time_to_first_token_seconds_count`
- **单流平均 Decode OTPS（tok/s）** = `inter_token_latency_seconds_count / inter_token_latency_seconds_sum`
- **平均单请求输入 / 输出长度** = `prompt_tokens_total`（或 `generation_tokens_total`）`/` `time_to_first_token_seconds_count`

#### ④ 测 5 秒窗口的实时总吞吐（总输出 OTPS & 总 Prefill TPS）

```bash
m1=$(curl -sS "${URL}/metrics"); sleep 5; m2=$(curl -sS "${URL}/metrics")
g1=$(echo "$m1" | awk '/^vllm:generation_tokens_total\{/{print $2}')
g2=$(echo "$m2" | awk '/^vllm:generation_tokens_total\{/{print $2}')
p1=$(echo "$m1" | awk '/^vllm:prompt_tokens_total\{/{print $2}')
p2=$(echo "$m2" | awk '/^vllm:prompt_tokens_total\{/{print $2}')
awk -v g1="$g1" -v g2="$g2" -v p1="$p1" -v p2="$p2" \
  'BEGIN { printf "Window 5s: total_gen_OTPS=%.1f tok/s, total_prompt_TPS=%.1f tok/s\n", (g2-g1)/5, (p2-p1)/5 }'
```

> **多副本提醒**：若 `URL` 经由 Service 负载均衡转发给多个副本，两次 `curl` 可能落到不同 Pod 导致差值失真。测多副本实时吞吐时，请直连单个 Pod IP，或按 `vllm:prefix_cache_queries_created` 区分不同 Pod 后分别做差。

### 4.3 引擎周期日志速读

```text
Engine 000: Avg prompt throughput: 21331.0 tokens/s, Avg generation throughput: 1221.1 tokens/s, Running: 97 reqs, Waiting: 0 reqs, GPU KV cache usage: 19.0%, Prefix cache hit rate: 88.4%
```

与 `/metrics` 一一对应：重点看 `Running/Waiting`、`GPU KV cache usage`（警戒线 `90%+`）与 `Prefix cache hit rate`（偏低时检查 system prompt、工具顺序或动态时间戳是否每轮变动）。

---

## 五、吞吐调优与无损扩缩容

### 5.1 吞吐瓶颈定位与调优速查

先跑 4.2 节的 `curl` 体检，再按表对症下药：

| 观测到的瓶颈信号 | 真实原因 | 优先调整动作 |
| :--- | :--- | :--- |
| `Waiting > 0`，但 `KV Cache` < 60% | 显存还很空，被单实例并发硬上限拦住 | 调大 `--max-num-seqs`（如 `32 → 64 → 128`） |
| `KV Cache` ≥ 90% 或 `Preemptions > 0` | 显存 KV 池打满，历史前缀被挤出导致命中率暴跌 | 开启 KV 量化（如 `nvfp4` / `fp8`）、提高 `--gpu-memory-utilization`（`0.92`）、或扩副本 |
| `Running` 已满、`KV Cache` 充裕、但 Rollout 总吞吐仍不够 | 算力利用率或跨卡通信成为瓶颈 | 调大 `--max-num-batched-tokens`（如 `16384`）；或同样卡数下**缩小 TP、增加独立副本**（如 `4×TP2` 替代 `2×TP4`） |
| 多副本负载不均，且窗口前缀命中率明显下滑 | 请求在副本间随机漂移，导致多轮轨迹跨副本 Cache Miss | 客户端按 `session_id` / `task_id` 做一致性哈希路由 |
| 高并发下 MoE 计算占比高 | 通用 Triton MoE 算子未吃满 Hopper 特性 | 单副本小测去掉 `--moe-backend triton`（走默认 Hopper 融合后端）对比 ITL |

### 5.2 多实例无损扩缩容与探针

在 K8s / 容器平台部署多副本时，做到 **“扩容不打到未就绪实例、缩容不掐断在跑请求”** 靠 4 项配合：

1. **必配就绪探针（Readiness Probe）**：
   - 大模型加载权重与预热需数分钟；不配探针时容器一起就挂流量，新副本启动期间请求会直接 `Connection refused`。
   - 探测 `GET :8000/health`（初始延迟 `30~60s`、间隔 `10s`、超时 `5s`、失败阈值 `3`）。
   - **坑点**：若平台仅支持 `EXEC` 探针，命令必须拆为独立参数数组 `["curl", "-sf", "http://127.0.0.1:8000/health"]`（单字符串不会自动套 `sh -c`，会报 `no such file or directory`）。
2. **慎配存活探针（Liveness Probe）**：权重加载慢或超长上下文高负载时，过严的存活探针会把正常实例误杀陷入重启循环。
3. **`exec` 启动 + 调大优雅停机时间**：脚本用 `exec vllm serve ...` 让 vLLM 作为 PID 1 接 `SIGTERM`，平台 `termination_grace_period_seconds` 设为 `300s`，给长生成请求留足收尾时间。
4. **滚动更新策略**：多副本正式服务设 `maxUnavailable: 0`（先起新副本就绪后再摘旧副本）；单副本且集群卡紧时可先保持默认避免等卡卡死。

---

## 六、常见报错与排错速查

| 现象 | 常见原因 | 排查与处理 |
| :--- | :--- | :--- |
| 启动阶段 OOM | 权重 + CUDA Graph + `max-model-len` 预估显存超限 | 先加 `--enforce-eager` 关 CUDA Graph 确认基础显存；下调 `--gpu-memory-utilization`、`--max-num-seqs` 或增大 TP |
| 启动很久后报 timeout 退出 | 长上下文 / 量化转换 / 首次 JIT 编译耗时超过默认超时 | 调大 `VLLM_ENGINE_READY_TIMEOUT_S=1800`；必要时加 `--disable-flashinfer-autotune` 加速冷启动 |
| `tool_calls` 为空、标签裸露在 `content` | 未开 `--enable-auto-tool-choice`，或 `--tool-call-parser` 与模型不匹配 | 核对原始输出标签并用 `vllm serve --help` 查精确 parser 名 |
| `reasoning` 为空、思考链混入正文 | `--reasoning-parser` 选错，或客户端只读 `reasoning_content` 未兼容 `reasoning` | 核对 parser 名与返回 JSON 顶层字段 |
| 多模态请求偶发 OOM 或 413 拒收 | 高分辨率原图展开过多 visual token，或 base64 请求体超 32 MiB | 配置 `--mm-processor-kwargs` 与 `--limit-mm-per-prompt`，并设 `VLLM_HTTP_MAX_REQUEST_BODY_SIZE=0` |
| 启动时尝试联网拉模型或报 Hub 错误 | `VLLM_USE_MODELSCOPE` 未关闭，或权重分片缺失 | 设 `VLLM_USE_MODELSCOPE=0`、`HF_HUB_OFFLINE=1` 并跑 Pre-flight 分片校验 |
| 就绪探针报 `exec: "curl ...": no such file or directory` | 容器平台 `EXEC` 探针将整行字符串当成单个可执行文件名 | 将探针命令拆分为独立参数数组：`["curl", "-sf", "http://127.0.0.1:8000/health"]` |
