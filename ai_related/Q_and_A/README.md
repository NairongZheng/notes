# Q&A 专题问答

> [← 返回 AI 总览](../README.md)

问题与答案按专题整理为折叠卡片，以下目录可直接跳转到对应文档及小节。

## [计算机基础](./computer_basic.md)

```text
1. 进程、线程、协程
```

## [深度学习基础](./deeplearning_basic.md)

```text
1. 查全率、查准率、PR曲线、ROC曲线
2. 损失函数
3. 激活函数
4. 反向传播与梯度下降
5. 梯度下降与优化器
6. 正则化
```

## [强化学习相关](./rl_related.md)

```text
1. 强化学习的两种优化方法
2. on-policy与off-policy
3. PPO (Proximal Policy Optimization, 近端策略优化)
4. loss不断下降，但reward一直震荡，是什么原因
```

## [大模型相关](./llm_related.md)

### [Transformer 与经典架构](./llm_related.md#transformer-与经典架构)

```text
1. transformer 中为什么使用 layer normalization 而不是用 batch normalization
2. multi-head self-attention（及transformer代码）
3. 位置编码相关
4. transformer在softmax中为什么要除以根号d_k
5. Seq2Seq模型的核心组件是什么？Encoder-Decoder结构如何解决长程依赖问题？输入序列过长，如何解决计算量问题？
6. MoE（专家混合模型，Mixture of Experts）
7. 大模型幻觉
```

### [LLM 架构与推理效率](./llm_related.md#llm-架构与推理效率)

```text
1. 一段文本输入 Decoder-only Transformer 后，模型是怎样预测下一个 token 的？
2. 为什么训练时可以并行计算多个 token，生成时却通常需要逐个生成？
3. Prefill 和 Decode 分别做什么？两个阶段的输入、输出有什么区别？
4. 首字延迟、每个输出 token 的耗时和吞吐量分别是什么？它们对应什么使用体验？
5. 什么是“计算受限”和“显存带宽受限”？为什么 Prefill 和 Decode 的瓶颈往往不同？
6. 为什么把多个请求组成一个 batch，通常能提高吞吐量？为什么不一定让单个请求更快？
7. KV Cache
8. 模型在训练和推理时的显存占用如何估算？
9. 权重量化、激活量化和 KV Cache 量化分别压缩什么？FP16、INT8、INT4 和 W4A16 这些名称怎么看？
10. 为什么量化后显存更省，却不一定更快？精度下降又可能影响什么？
11. 线性注意力是怎样保存历史信息的？它和保存完整 KV Cache 的方式有什么区别？
```

### [微调与偏好对齐](./llm_related.md#微调与偏好对齐)

```text
1. LoRA (Low-Rank Adaptation of Large Language Models)
2. DPO (Direct Preference Optimization, 直接偏好优化)
3. TRPO (Trust Region Policy Optimization, 信赖域策略优化)
4. GRPO (Group Relative Policy Optimization)
```

### [推理模型与后训练](./llm_related.md#推理模型与后训练)

```text
1. Pretrain、Midtrain 和 SFT 中，哪些 token 应该计算 loss？
2. SFT、偏好优化和 RLVR 分别解决什么问题？什么时候选择哪一种？
3. 推理模型的 Test-time Scaling 是什么？增加思考长度、多次采样和搜索有什么区别？
4. 结果奖励与过程奖励有什么区别？如何避免模型钻奖励函数的空子？
```

### [多模态 SFT 与训练排错](./llm_related.md#多模态-sft-与训练排错)

```text
1. Packing 长度没有超限，为什么训练仍会 OOM？多模态输入会增加哪些显存开销？
```

## [RAG 相关](./rag_related.md)

```text
1. RAG（检索增强生成，Retrieval-Augmented Generation）技术
2. RAG 过程中的 Query 改写技术
```

## [Agent 相关](./agent_related.md)

### [Agent 与 harness 的基本概念](./agent_related.md#agent-与-harness-的基本概念)

```text
1. 一个最小可用的 Agent loop 应该包含哪些步骤？什么时候应该停止？
2. 固定 Workflow 和自主 Agent 各适合什么场景？应该如何选择？
3. ReAct、先规划再执行、边执行边调整有什么区别？
4. 为什么同一个模型换一个 harness，任务成功率可能差很多？
5. 长时间运行的 Agent 如何记录进度、恢复中断，并确认任务真的完成？
```

### [主流 harness 的特点、优缺点与对比](./agent_related.md#主流-harness-的特点优缺点与对比)

```text
1. 主流 harness 各有什么设计特点？优缺点如何对比？
2. Codex 和 Claude Code 的 harness 有什么异同？
3. DeepSeek Harness 的插件化有什么特点？相比只接几个工具，好在哪里、代价是什么？
4. OpenHands 为什么强调状态与执行环境分离？这种设计有什么优缺点？
5. OpenCode 的多模型设计有什么优势？什么时候只换 API 地址就够，什么时候不够？
6. WorkBuddy 这类办公 Agent，与 Coding Agent 的 harness 有什么不同？
7. 面试中如何回答“你会怎么选择和评估一个 harness”？
```

### [上下文、记忆与 Skills](./agent_related.md#上下文记忆与-skills)

```text
1. Context Engineering 和 Prompt Engineering 有什么区别？
2. 为什么上下文窗口足够大，Agent 仍然会遗漏信息或偏离任务？
3. 上下文裁剪、摘要压缩、保存到文件、按需检索分别适合什么场景？
4. 上下文压缩时必须保留哪些信息？如何避免丢失用户约束和任务进度？
5. Session 触发压缩后，下一次发给 LLM 的内容有哪些？哪些信息需要重新加载？
6. 对话历史、工作记忆、长期记忆有什么区别？什么信息值得长期保存？
7. Skill 的按需加载是怎么实现的？谁决定加载，加载后如何进入上下文？
8. Agentic RAG 和普通 RAG 有什么区别？Agent 如何决定是否检索、继续检索还是停止？
```

### [工具调用与可靠执行](./agent_related.md#工具调用与可靠执行)

```text
1. 如何设计工具名称、描述、参数和返回值，让模型更容易正确使用？
2. 工具很多时，如何做工具发现和按需加载，避免占满上下文？
3. 工具调用失败时，如何区分应该重试、修改参数、换方案还是询问用户？
4. 多个工具什么时候可以并行调用？存在依赖或副作用时如何处理？
5. 什么是间接 Prompt Injection？如何防止网页、文件或工具结果中的内容变成 Agent 的指令？
```

### [多 Agent 协作](./agent_related.md#多-agent-协作)

```text
1. 是否使用多 Agent、使用多少个，由谁决定？什么情况下值得用？
2. 主 Agent 如何拆分和下发任务？怎样避免重复工作和依赖混乱？
3. 子 Agent 的上下文由谁准备？应该继承完整历史，还是只接收任务说明？
4. 主 Agent 调用子 Agent、Agent 之间 handoff、多个 Agent 并行协作有什么区别？
5. 多个 Agent 如何共享结果、处理冲突，并由主 Agent 验收？
6. A2A 和 MCP 有什么区别？普通的子 Agent 调用一定需要 A2A 吗？
```

### [Agent 评估与问题定位](./agent_related.md#agent-评估与问题定位)

```text
1. 规则校验、LLM-as-a-Judge 和人工评估各适合什么任务？如何避免评估偏差？
2. pass@k 和 pass^k 有什么区别？为什么 Agent 需要重复运行评估？
3. 如何从 trace 中判断失败来自模型、上下文、工具、执行环境还是任务定义？
```

### [Agent 训练与轨迹数据](./agent_related.md#agent-训练与轨迹数据)

```text
1. Agent 的多轮工具调用轨迹如何用于 SFT？哪些 token 应该计算 loss？
2. Agent 任务往往只有最终成败奖励，如何判断中间哪些动作做得好、哪些做得不好？
3. 为什么训练 Agent 时需要关注训练环境、工具和 harness 与实际部署的一致性？
4. 如何筛选高质量 Agent 训练轨迹？失败轨迹、纠错轨迹和合成轨迹分别有什么价值？
```

### [补充综述：Agent 基础、工具与评估](./agent_related.md#补充综述agent-基础工具与评估)

```text
1. Agent关键技术与流程
2. Agent中的tool use
3. Agent/LLM 输出质量评估方法
```
