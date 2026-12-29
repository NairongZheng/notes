# LLM

> [← 返回 AI 总览](../README.md)

大语言模型相关笔记，按技术链路划分为基础架构、训练与后训练、推理部署与交互协议、示例代码四个子目录。

## `fundamentals/` — 基础与架构

- [llm_basics.md](./fundamentals/llm_basics.md)：模型文件结构（`config.json` / `tokenizer` / `safetensors`）、核心参数与显存估算
- [gpu_hardware.md](./fundamentals/gpu_hardware.md)：AI 显卡与算力硬件指南（主流 GPU 全景对比、算术强度、NVLink/PCIe 拓扑、选卡速查与验卡命令）
- [transformer/](./fundamentals/transformer/README.md)：现代 LLM 的 Transformer 核心组件（BPE/BBPE、Embedding、RoPE、MHA、FFN）
- [Attention.md](./fundamentals/Attention.md)：注意力机制演进（MHA、MQA、GQA、MLA、DSA）
- [probability_theory_in_LLM.md](./fundamentals/probability_theory_in_LLM.md)：大语言模型中的概率论视角
- [temperature_and_top_p.md](./fundamentals/temperature_and_top_p.md)：采样策略（Temperature 与 Top-p）

## `training/` — 训练与后训练

- [model_train.md](./training/model_train.md)：分布式与并行训练（DP / DDP / TP / PP / SP / CP / ZeRO / FSDP）
- [fine_tuning.md](./training/fine_tuning.md)：大模型微调方法（全参微调、LoRA、Adapter、Prompt-based）
- [on_policy_distillation.md](./training/on_policy_distillation.md)：On-Policy Distillation（OPD）专题，含 k1 策略梯度、top-k 概率对齐与 TA-OPD
- 延伸阅读：[RLHF](../RL/RLHF.md) · [大模型与后训练问答](../Q_and_A/llm_related.md)

## `serving_and_agent/` — 推理部署与协议

- [deploy_and_request.md](./serving_and_agent/deploy_and_request.md)：推理框架部署（sglang / lightllm / vLLM 速查）与 API 请求方式
- [vllm.md](./serving_and_agent/vllm.md)：vLLM 生产级部署与调优指南（256K 长上下文、FP8、多模态、Reasoning/Tool Call、Pre-flight 自检与 `--check-only`）
- [tool_calls.md](./serving_and_agent/tool_calls.md)：JSON Schema 与 Function Calling / Tool Calls 机制
- [mcp/](./serving_and_agent/mcp/README.md)：Model Context Protocol（MCP）原理、客户端实现与底层 JSON-RPC 协议抓取

## `code/` — 示例代码

- [code/](./code/README.md)：`chat_template`、Hugging Face `AutoTokenizer`/`AutoModel`、多平台 LLM API 调用示例
