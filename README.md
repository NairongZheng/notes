# Technical Notes

个人技术笔记仓库，覆盖大模型与 Agent、强化学习、深度学习基础、开发速查及常用软件/数据库工具配置。

## 目录总览

| 目录 | 定位 | 核心内容 |
| :--- | :--- | :--- |
| [ai_related/](./ai_related/README.md) | **AI 核心知识区（高频更新）** | [LLM](./ai_related/LLM/README.md)（架构 / 分布式训练 / 微调 / OPD / MCP）、[Q&A 专题](./ai_related/Q_and_A/README.md)（Agent Harness / LLM 推理与后训练）、[RL](./ai_related/RL/README.md)、[CV](./ai_related/CV/README.md)、[ML](./ai_related/ML/README.md)、[经典网络](./ai_related/network_related/README.md) |
| [install_related/](./install_related/README.md) | **软件、工具与数据库指南** | [AI Agent 与训练工具](./install_related/README.md#ai--ai--llm-相关)（Claude Code / Codex / DeepSeek Harness / Hermes / LLaMA-Factory）、[数据库与存储](./install_related/README.md#database--数据库--存储--检索)（Lance / Milvus / ES / MySQL / PostgreSQL / Redis）、[通用开发工具](./install_related/README.md#tools--通用开发工具) |
| [dev_related/](./dev_related/README.md) | **开发日常速查** | [Docker](./dev_related/docker.md)、[Git](./dev_related/git.md)、[Linux/OS 命令](./dev_related/op_and_cmd.md)、[Shell](./dev_related/shell.md)、[SSH](./dev_related/ssh.md)、[Python](./dev_related/python.md)、[Go](./dev_related/go_related.md) |
| [other/](./other/README.md) | **早期历史归档** | 遥感/高分3号数据处理、语义分割标注工具、早期 TensorRT/Docker 记录与导图 |

## 常用直达入口

- **大模型与后训练**：[LLM 专题目录](./ai_related/LLM/README.md) · [Attention 演进](./ai_related/LLM/fundamentals/Attention.md) · [分布式训练](./ai_related/LLM/training/model_train.md) · [On-Policy Distillation](./ai_related/LLM/training/on_policy_distillation.md)
- **Agent 与核心问答**：[Q&A 总目录](./ai_related/Q_and_A/README.md) · [Agent 与 Harness 问答](./ai_related/Q_and_A/agent_related.md) · [LLM 架构与后训练问答](./ai_related/Q_and_A/llm_related.md)
- **常用数据与开发工具**：[Lance 与 DuckDB](./install_related/database/lance.md) · [GitHub/GitLab CI & Runner](./install_related/tools/github_and_gitlab.md) · [CI 示例配置](./.github/workflows/manual-ci.yml)

## 写作参考

- Markdown 数学公式和符号表：[参考链接 1](https://zhuanlan.zhihu.com/p/450465546)、[参考链接 2](https://blog.csdn.net/konglongdanfo1/article/details/85204312)
