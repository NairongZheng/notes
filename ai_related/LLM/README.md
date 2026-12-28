# LLM

> [← 返回 AI 总览](../README.md)

大语言模型相关笔记，涵盖基础架构、训练与后训练、推理部署及工具调用协议。

## 基础与架构

- [llm_basics.md](./llm_basics.md)：模型文件结构（`config.json` / `tokenizer` / `safetensors`）、核心参数与显存估算
- [transformer/](./transformer/README.md)：现代 LLM 的 Transformer 核心组件（BPE/BBPE、Embedding、RoPE、MHA、FFN）
- [Attention.md](./Attention.md)：注意力机制演进（MHA、MQA、GQA、MLA、DSA）
- [probability_theory_in_LLM.md](./probability_theory_in_LLM.md)：大语言模型中的概率论视角
- [temperature_and_top_p.md](./temperature_and_top_p.md)：采样策略（Temperature 与 Top-p）

## 训练与后训练

- [model_train.md](./model_train.md)：分布式与并行训练（DP / DDP / TP / PP / SP / CP / ZeRO / FSDP）
- [fine_tuning.md](./fine_tuning.md)：大模型微调方法（全参微调、LoRA、Adapter、Prompt-based）
- [on_policy_distillation.md](./on_policy_distillation.md)：On-Policy Distillation（OPD）专题，含 k1 策略梯度、top-k 概率对齐与 TA-OPD
- 延伸阅读：[RLHF](../RL/RLHF.md) · [后训练与推理模型问答](../Q_and_A/llm_related.md)

## 推理部署与协议

- [deploy_and_request.md](./deploy_and_request.md)：推理框架部署（sglang / lightllm / vLLM）与 API 请求方式
- [tool_calls.md](./tool_calls.md)：JSON Schema 与 Function Calling / Tool Calls 机制
- [mcp/](./mcp/README.md)：Model Context Protocol（MCP）原理、客户端实现与底层 JSON-RPC 协议抓取

## 示例代码

- [code/](./code/README.md)：`chat_template`、Hugging Face `AutoTokenizer`/`AutoModel`、多平台 LLM API 调用示例
