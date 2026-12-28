# vLLM 部署与调优指南

> [← 返回 LLM 目录](../README.md) · 相关笔记：[部署与请求总览](./deploy_and_request.md) · [Tool Calls 机制](./tool_calls.md) · [显存与资源估算](../fundamentals/llm_basics.md#三资源计算参数量存储显存) · [推理效率问答](../../Q_and_A/llm_related.md#llm-架构与推理效率)

面向长上下文（如 256K）、多模态（VL）及 Agent（Reasoning + Tool Call）场景的 vLLM 生产级部署实践与参数调优笔记。

- [一、环境安装与关键环境变量](#一环境安装与关键环境变量)
- [二、核心启动参数分组拆解](#二核心启动参数分组拆解)
  - [2.1 并行、精度与量化](#21-并行精度与量化)
  - [2.2 卡数与显存速算（TP / DP / EP 选型）](#22-卡数与显存速算tp--dp--ep-选型)
  - [2.3 长上下文、显存与批处理调度](#23-长上下文显存与批处理调度)
  - [2.4 多模态（Vision-Language）控制](#24-多模态vision-language控制)
  - [2.5 Reasoning、Tool Call 与 Chat Template](#25-reasoningtool-call-与-chat-template)
- [三、启动脚本模板与工程自检](#三启动脚本模板与工程自检)
  - [3.1 标准启动脚本（纯 Bash）](#31-标准启动脚本纯-bash)
  - [3.2 启动前自检与零显存干跑校验（Python）](#32-启动前自检与零显存干跑校验python)
- [四、多机部署原则与上线验证](#四多机部署原则与上线验证)
  - [4.1 多机部署（Ray）核心原则](#41-多机部署ray核心原则)
  - [4.2 上线冒烟验证（Reasoning + Tool Call）](#42-上线冒烟验证reasoning--tool-call)
  - [4.3 运行日志指标速读](#43-运行日志指标速读)
- [五、迁移适配新模型（如 Qwen 新一代 / MoE）核对清单](#五迁移适配新模型如-qwen-新一代--moe核对清单)
- [六、常见问题排错速查](#六常见问题排错速查)

---

## 一、环境安装与关键环境变量

官方文档：[vLLM Docs](https://docs.vllm.ai/) · [CLI Serve 参数参考](https://docs.vllm.ai/en/latest/cli/serve.html)

### 1.1 安装建议

新架构模型（如新一代 Qwen / MoE / VL 变体）往往强依赖特定版本的 `vllm` 与 `transformers`，优先使用验证过的镜像环境，或在独立环境中显式锁版本：

```shell
conda create -n vllm python=3.12 -y
conda activate vllm
pip install uv
uv pip install "vllm==<target_version>"
```

> 在集群共享存储（如 NFS / 网络盘）环境下，尽量使用容器镜像内置的 Python 与 `vllm`，避免 `PATH` 混入共享盘环境导致导入极慢或依赖错位。

### 1.2 常用关键环境变量

| 环境变量 | 推荐值 | 作用与使用场景 |
| :--- | :--- | :--- |
| `VLLM_USE_MODELSCOPE` | `0` | 禁用 ModelScope 拦截，强制从本地 HF 目录加载权重，防止离线或内网环境触发意外的 Hub 拉取 |
| `VLLM_USE_RUST_FRONTEND` | `0` | 关闭 Rust 前端；在自定义 `chat_template`、复杂 Tool/Reasoning Parser 或特定版本存在兼容性问题时更稳妥 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `1800` | 拉长引擎就绪超时（单位：秒）；256K 长上下文 + FP8 量化 + 多模态 + CUDA Graph 预热耗时较长，默认超时易误杀正在初始化的进程 |
| `CUDA_VISIBLE_DEVICES` | 如 `0,1` | 显式绑定当前服务占用的物理卡，避免与同机其他进程抢卡 |
| `VLLM_ATTENTION_BACKEND` | 按需设置 | 显式指定注意力后端（如 `FLASH_ATTN` / `FLASHINFER`），用于排查特定架构或量化下的算子精度/兼容问题 |

---

## 二、核心启动参数分组拆解

### 2.1 并行、精度与量化

| 参数 | 示例值 | 含义与调优要点 |
| :--- | :--- | :--- |
| `--tensor-parallel-size` (`-tp`) | `2` / `4` / `8` | 张量并行卡数；优先留在单机 NVLink 内，需能整除注意力头数（尤其是 GQA 的 `num_key_value_heads`） |
| `--data-parallel-size` (`-dp`) | `1` / `2` / `4` | 数据并行副本数；单组 TP 已能放下模型和 KV Cache 时，扩 DP 比继续拉大 TP 的总吞吐更高（少跨卡 AllReduce） |
| `--pipeline-parallel-size` (`-pp`) | `1` / `${NUM_NODES}` | 流水线并行阶数；通常跨机且单机放不下时才启用（搭配 Ray 后端） |
| `--enable-expert-parallel` | 开关（MoE 专用） | MoE 模型跨卡切分专家权重；配合 TP/DP 减少单卡专家权重显存与通信开销 |
| `--dtype` | `bfloat16` | 主计算与默认权重精度；Ampere/Hopper 及更新架构优先 `bfloat16`（数值范围比 `float16` 更稳，不易溢出） |
| `--quantization` | `fp8_per_tensor` / `fp8` | 权重量化方案；256K 长上下文下常用 FP8 压低权重显存、把空间让给 KV Cache。**注意**：若权重本身已是预量化 checkpoint（检查 `config.json` 的 `quantization_config`），勿重复指定冲突的在线量化参数 |
| `--kv-cache-dtype` | `auto` / `fp8` | KV Cache 精度；设为 `auto` 会跟随主精度（如 BF16），保长文与多步推理精度；显存极紧时才考虑 `fp8` 并评估掉点 |

### 2.2 卡数与显存速算（TP / DP / EP 选型）

拿到新模型先做三行粗估，再拍卡数与量化，避免反复试错 OOM：

1. **单卡权重显存**：
   $$\text{单卡权重显存} \approx \frac{\text{总参数量} \times \text{每参数字节数}}{\text{TP}}$$
   其中 BF16/FP16 为 `2 B/param`，FP8 为 `1 B/param`，INT4 为 `0.5 B/param`（MoE 模型按**总参数量**算显存，不按激活参数量）。
2. **可用 KV Cache 空间**：
   $$\text{KV Cache 可用显存} \approx \text{单卡总显存} \times \text{gpu\_memory\_utilization} - \text{单卡权重显存} - \text{激活与 CUDA Graph 余量}$$
   例如 27B Dense 模型在 2×80GB 卡上跑 FP8（权重每卡约 `13.5 GB`），`gpu_memory_utilization=0.85`（每卡约 `68 GB`），扣除激活与框架开销后每卡仍可留出约 `45+ GB` 给 256K KV Cache；若不量化走 BF16，单卡权重约 `27 GB`，并发长上下文容量会直接少一半。
3. **并行策略选型优先级**：
   - **能单卡/小 TP 放下**：优先开多实例或 `--data-parallel-size` 提吞吐，不要无谓拉高 TP（每层多两次 AllReduce 通信）；
   - **单卡放不下或单条 256K KV Cache 吃紧**：在**单机 NVLink 内**扩 TP；
   - **MoE 大模型**：结合 `DP + EP` 或 `TP + EP` 切分专家；
   - **单机 8 卡仍放不下**：再跨机加 PP（Ray 后端）。

### 2.3 长上下文、显存与批处理调度

| 参数 | 示例值 | 含义与调优要点 |
| :--- | :--- | :--- |
| `--max-model-len` | `262144`（256K） | 服务允许的最大单请求总长度（输入 + 输出），不可超过模型配置或 RoPE scaling 支持上限 |
| `--gpu-memory-utilization` | `0.85` | vLLM 预分配的显存占比；纯文本可尝试 `0.90`，**多模态 + 超长上下文建议留 10%~15% 余量**给视觉编码器激活、CUDA Graph 与临时 buffer |
| `--max-num-seqs` | `32` | 单步最大并发调度序列数；同时影响 CUDA Graph 捕获上界，过大增加启动耗时和显存占用 |
| `--max-num-batched-tokens` | `8192` | 单次迭代最多处理的 token 总数（Prefill + Decode 合计）；256K 场景需设为合理上限（如 `8192` / `16384`），防止单条超长 Prefill 撑爆激活显存 |
| `--enable-prefix-caching` | 开关 | **Agent 多轮对话必开**；自动缓存相同前缀的 KV Cache（系统提示词、工具定义、历史对话），多轮任务命中率常达 80%+，显著降 TTFT |
| `--enable-chunked-prefill` | 开关 | **长上下文必开**；把超长输入按 `--max-num-batched-tokens` 切块，与 Decode 穿插调度，消除单条长请求卡死全服 |

> **参数联动提醒**：`--enable-chunked-prefill` 与 `--max-num-batched-tokens` 强联动。开启 Chunked Prefill 后，256K 请求会被切成多个 `8192` 的块逐步 Prefill；如果关闭 Chunked Prefill 而 `--max-num-batched-tokens < --max-model-len`，启动或处理长请求时会直接报错。

### 2.4 多模态（Vision-Language）控制

> 纯文本模型无需配置以下 `--mm-*` 参数。

| 参数 | 示例值 | 含义与调优要点 |
| :--- | :--- | :--- |
| `--mm-encoder-tp-mode` | `data` | 视觉编码器（ViT）的并行模式；`data` 表示多图在 TP 卡间做数据并行，避免 ViT 内部小层频繁 AllReduce，吞吐通常优于 `weights` |
| `--mm-processor-kwargs` | `'{"max_pixels":3686400}'` | 透传给多模态预处理器的参数；限制单图最大像素（`3,686,400` 约合 `1920×1920`），防止高清截图展开成上万个 visual token 撑爆上下文与显存 |
| `--limit-mm-per-prompt` | `'{"image":16}'`（按需） | 限制单条请求允许携带的多模态对象上限，防止异常多图请求引发 OOM |

### 2.5 Reasoning、Tool Call 与 Chat Template

这是 Agent 与推理模型部署时**最容易踩坑**的区域，任何一项不匹配都会导致 `tool_calls` 或 `reasoning_content` 解析失败并退化成普通文本。

| 参数 | 示例值 | 含义与调优要点 |
| :--- | :--- | :--- |
| `--enable-auto-tool-choice` | 开关 | 允许客户端传入 `tool_choice="auto"`；启用 `--tool-call-parser` 前必须打开 |
| `--tool-call-parser` | `qwen3_coder` / `hermes` 等 | 解析工具调用标记并映射为 OpenAI 规范的 `tool_calls` 字段；不同模型变体格式可能不同，需与模板严格匹配 |
| `--reasoning-parser` | `qwen3` / `deepseek_r1` 等 | 将思考标记（如 `<think>...</think>`）剥离到响应的 `reasoning_content` 字段，避免污染最终 `content` |
| `--chat-template` | `${CHAT_TEMPLATE}` | 外挂自定义 Jinja2 模板，覆盖权重目录默认模板（例如定制 `reasoning_effort` 档位映射或修复工具返回格式） |
| `--chat-template-content-format` | `openai` | 指定传入模板的消息内容格式；多模态模型或使用 OpenAI 标准 content list 数组时建议显式设为 `openai` |

不同版本 vLLM 内置的 parser 名称会持续新增，写脚本前直接用 CLI 自查当前环境支持的精确名称：

```shell
vllm serve --help | grep -A 5 -E "tool-call-parser|reasoning-parser"
```

---

## 三、启动脚本模板与工程自检

### 3.1 标准启动脚本（纯 Bash）

日常调试与部署优先保持脚本干净可读，一眼看清核心参数：

```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. 模型与服务配置（可通过环境变量覆盖）
MODEL_DIR="${MODEL_DIR:-/path/to/your/hf_checkpoint}"
MODEL_NAME="${MODEL_NAME:-my_served_model}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-/path/to/chat_template.jinja}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# 2. 关键环境变量
export VLLM_USE_MODELSCOPE=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_ENGINE_READY_TIMEOUT_S=1800

# 3. 启动参数
args=(
  serve "$MODEL_DIR"
  --served-model-name "$MODEL_NAME"
  --host "$HOST" --port "$PORT"
  --tensor-parallel-size 2 --dtype bfloat16
  --quantization fp8_per_tensor --kv-cache-dtype auto
  --max-model-len 262144 --gpu-memory-utilization 0.85
  --max-num-seqs 32 --max-num-batched-tokens 8192
  --enable-prefix-caching --enable-chunked-prefill
  # 多模态模型启用，纯文本模型删除以下两行
  --mm-encoder-tp-mode data
  --mm-processor-kwargs '{"max_pixels":3686400}'
  # Agent 推理与工具调用解析（按目标模型实际格式调整）
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --reasoning-parser qwen3
  --chat-template "$CHAT_TEMPLATE" --chat-template-content-format openai
)

# 使用 exec 替换 shell 进程，确保容器/调度系统的 SIGTERM 直接送达 vLLM 优雅释放显存
exec vllm "${args[@]}"
```

### 3.2 启动前自检与零显存干跑校验（Python）

大模型权重加载与预热耗时较长，正式拉起前推荐配两个轻量校验（独立保存为 `preflight.py`，若生产交付需要单文件 `serve.sh`，也可按需用 heredoc 内联进去）：

1. **Pre-flight 完整性自检**（1 秒暴露低级错误：版本错位、共享盘路径污染、模板不可读、safetensors 分片缺失）：

<details>
<summary>查看 Pre-flight 自检代码（Python）</summary>

```python
import importlib.metadata as md
import json
import os
import sys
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

</details>

2. **零显存 `--check-only` CLI 参数干跑**：直接复用 vLLM 内部参数解析器与校验器，**不占卡、不加载权重**即可验证整串 `vllm serve` 参数拼写、枚举值与互斥约束是否合法：

```python
import sys
from vllm.entrypoints.cli.serve import cmd_init
from vllm.utils.argparse_utils import FlexibleArgumentParser

# 用法：python check_args.py serve /path/to/model --tensor-parallel-size 2 ...
parser = FlexibleArgumentParser()
cmd = cmd_init()[0]
cmd.subparser_init(parser.add_subparsers(dest="subparser"))
parsed = parser.parse_args(sys.argv[1:])
cmd.validate(parsed)
print("vLLM serve arguments parsed and validated. Server not started.")
```

> **定位匹配 Python 的小技巧**：如果容器里 `python` 和 `vllm` 落在不同虚拟环境，可通过 `head -n 1 $(command -v vllm)` 读取 `vllm` 的 shebang 路径，确保运行自检的 Python 与 `vllm` CLI 来自同一环境。

---

## 四、多机部署原则与上线验证

### 4.1 多机部署（Ray）核心原则

多机 Ray 集群的基础拉起命令（`ray start --head` / `ray start --address` + `--distributed-executor-backend ray`）见 [deploy_and_request.md](./deploy_and_request.md#使用-vllm-部署)，跨机部署重点把握 3 条原则：

- **机内走 TP，跨机走 PP**：`--tensor-parallel-size` 尽量设为单机卡数（吃满机内 NVLink），`--pipeline-parallel-size` 设为节点数（跨机只传层间激活，通信量远小于跨机 TP）。
- **所有节点环境严格一致**：镜像版本、Python/`vllm` 路径及权重目录挂载路径需在 Head 与所有 Worker 保持一致。
- **多网卡环境显式绑网卡**：遇到 Ray 或 NCCL 建链超时，显式指定高速网卡名（`NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`）。

### 4.2 上线冒烟验证（Reasoning + Tool Call）

服务就绪后不要只测 `/health`，务必用一条带 `tools` 的请求确认 **`reasoning_content` 与 `tool_calls` 均已正确解析**：

```bash
# 1. 健康检查与模型列表
curl -s http://127.0.0.1:8000/health && echo "OK"
curl -s http://127.0.0.1:8000/v1/models | jq .

# 2. 冒烟验证 Reasoning + Tool Call 解析
curl -s http://127.0.0.1:8000/v1/chat/completions \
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
  }' | jq '.choices[0].message | {content, reasoning_content, tool_calls}'
```

重点观察返回 JSON：
- `reasoning_content` 非空，且思考文本没有混进 `content`；
- `tool_calls` 为标准结构化数组，而不是在 `content` 里吐出裸 `<tool_call>...</tool_call>` 文本。

### 4.3 运行日志指标速读

vLLM 周期打印的核心引擎日志格式如下：

```text
Engine 000: Avg prompt throughput: 21331.0 tokens/s, Avg generation throughput: 1221.1 tokens/s, Running: 97 reqs, Waiting: 0 reqs, GPU KV cache usage: 19.0%, Prefix cache hit rate: 88.4%
```

| 指标 | 关注重点与诊断信号 |
| :--- | :--- |
| `Avg prompt throughput` | Prefill 阶段吞吐；偏低时检查是否被超长序列或跨卡通信拖慢 |
| `Avg generation throughput` | Decode 阶段吞吐；反映高并发下的整体生成速率 |
| `Running / Waiting` | `Waiting` 持续大于 0 说明已触及 `--max-num-seqs` 或 KV Cache 容量上限 |
| `GPU KV cache usage` | 长期逼近 `95%+` 会触发抢占（preemption/recompute），吞吐断崖下跌，应降低并发、缩 `max-model-len` 或扩大 TP |
| `Prefix cache hit rate` | 多轮 Agent 场景若显著偏低，检查每轮是否无意变动了 system prompt、工具列表顺序或动态时间戳导致前缀失效 |

---

## 五、迁移适配新模型（如 Qwen 新一代 / MoE）核对清单

把已有脚本迁移到新模型（例如部署 Qwen4）时，按以下 6 步逐项核对：

| 序号 | 核对项 | 具体检查方法与动作 |
| :--- | :--- | :--- |
| 1 | **模型架构与版本支持** | 查看 `${MODEL_DIR}/config.json` 中的 `architectures` 字段，确认当前 `vllm` 与 `transformers` 版本已原生支持该架构 |
| 2 | **Dense vs MoE 并行策略** | 按第 2.2 节重估权重与 KV Cache 显存；MoE 模型按总参数量估卡数，评估是否开启 `--enable-expert-parallel` 或 `DP + EP` |
| 3 | **量化与 KV Cache 匹配** | 检查 `config.json` 是否含 `quantization_config`（已预量化权重不要再叠加上在线 `--quantization`） |
| 4 | **上下文上限与调度参数** | 检查 `max_position_embeddings` 与 `rope_scaling`，按目标长度与卡数设定 `--max-model-len`、`--gpu-memory-utilization`、`--max-num-seqs` 和 `--max-num-batched-tokens` |
| 5 | **是否多模态（VL）** | 纯文本模型删掉 `--mm-encoder-tp-mode` 与 `--mm-processor-kwargs`；VL 模型确认预处理器支持的像素上限键名 |
| 6 | **模板与解析器对齐** | 查看权重自带的 `tokenizer_config.json` / `chat_template.jinja`，并用 `vllm serve --help` 核对支持的 `--tool-call-parser` 与 `--reasoning-parser`；先跑零显存干跑校验，拉起后用第 4.2 节冒烟脚本实测 |

---

## 六、常见问题排错速查

| 现象 | 常见原因 | 排查与处理 |
| :--- | :--- | :--- |
| 启动阶段 OOM | 权重 + CUDA Graph + `max-model-len` 预估显存超限，或 `gpu-memory-utilization` 过高 | 先加 `--enforce-eager` 关掉 CUDA Graph 确认基础显存是否够用；下调 `--gpu-memory-utilization`（如 `0.85`）、`--max-num-seqs` 或增大 TP |
| 启动很久后报 timeout 退出 | 256K 长上下文 / FP8 权重转换 / 多卡编译耗时超过默认超时 | 调大 `VLLM_ENGINE_READY_TIMEOUT_S`（如 `1800`） |
| `tool_calls` 为空、标签裸露在 `content` 中 | 未开 `--enable-auto-tool-choice`，或 `--tool-call-parser` 与 `chat_template` 输出格式不匹配 | 打印模型原始生成文本核对标签格式，并用 `vllm serve --help` 核对对应 parser 名称 |
| `reasoning_content` 为空、`<think>` 混在正文 | `--reasoning-parser` 选错，或模板未注入思考开启前缀 | 核对 `chat_template` 的思考开关变量（如 `enable_thinking` / `reasoning_effort`）及对应 `--reasoning-parser` |
| 多模态请求偶发 OOM 或延迟飙升 | 高分辨率原图未限制像素，展开成过多 visual token | 配置 `--mm-processor-kwargs '{"max_pixels":...}'` 与 `--limit-mm-per-prompt`，并将 `--mm-encoder-tp-mode` 设为 `data` |
| 启动时尝试联网拉模型或报 Hub 错误 | `VLLM_USE_MODELSCOPE` 被环境变量开启，或权重目录缺 `config.json` / 分片损坏 | 设置 `VLLM_USE_MODELSCOPE=0` 并在启动前运行 Pre-flight 分片完整性检查 |
