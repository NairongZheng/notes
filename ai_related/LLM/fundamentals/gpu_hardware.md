# AI 显卡与算力硬件指南

> [← 返回 LLM 目录](../README.md)

面向大模型预训练、长上下文 SFT/RL 后训练与高并发推理部署的 GPU 硬件速查手册。重点关注**显存容量、显存带宽、Dense 有效算力与互联拓扑**如何直接决定算法方案与并行切分。

- [一、算法视角看 GPU 的 4 个核心指标](#一算法视角看-gpu-的-4-个核心指标)
  - [1.1 硬件指标与算法瓶颈映射](#11-硬件指标与算法瓶颈映射)
  - [1.2 两个最容易看错的口径](#12-两个最容易看错的口径)
- [二、主流 AI GPU 全景对比表](#二主流-ai-gpu-全景对比表)
  - [2.1 数据中心主力卡（训练与生产推理）](#21-数据中心主力卡训练与生产推理)
  - [2.2 消费级 / 工作站与非 NVIDIA 生态速览](#22-消费级--工作站与非-nvidia-生态速览)
- [三、硬件特性如何影响算法与部署决策](#三硬件特性如何影响算法与部署决策)
  - [3.1 代际演进与精度支持路线](#31-代际演进与精度支持路线)
  - [3.2 Compute-Bound vs Memory-Bound（算术强度拐点）](#32-compute-bound-vs-memory-bound算术强度拐点)
  - [3.3 互联拓扑与并行策略（PCIe / SXM NVSwitch / NVL72）](#33-互联拓扑与并行策略pcie--sxm-nvswitch--nvl72)
  - [3.4 HBM 与 GDDR 的本质区别](#34-hbm-与-gddr-的本质区别)
- [四、按算法任务场景选卡速查](#四按算法任务场景选卡速查)
- [五、拿到新机器 10 秒验卡命令](#五拿到新机器-10-秒验卡命令)

---

## 一、算法视角看 GPU 的 4 个核心指标

### 1.1 硬件指标与算法瓶颈映射

| 核心指标 | 常用单位 | 决定的直接问题 | 对应主要场景 |
| :--- | :--- | :--- | :--- |
| **显存容量（VRAM）** | GB | 模型权重 + 优化器状态 / KV Cache **能不能塞得下**，决定最小卡数 | 超大模型、MoE（按总参数占显存）、256K 长上下文、大 Batch |
| **显存带宽（Bandwidth）** | TB/s | 每步从显存搬运权重与 KV Cache 有多快，决定 **Memory-Bound** 上限 | **LLM 推理 Decode 阶段**、小 Batch 生成、逐元素/Norm 算子 |
| **Tensor Core 算力（Dense）** | TFLOPS | 矩阵乘（GEMM）峰值吞吐，决定 **Compute-Bound** 上限 | 预训练、长序列 SFT、**推理 Prefill 阶段**、大 Batch 矩阵计算 |
| **卡间/机间互联带宽** | GB/s（双向） | 跨卡 AllReduce / All-to-All 通信开销，决定 **TP / EP / FSDP** 扩展效率 | 多卡张量并行（TP）、MoE 专家并行（EP）、多机分布式训练 |

### 1.2 两个最容易看错的口径

1. **Dense（稠密）vs Sparse（2:4 结构化稀疏）算力差 2 倍**
   - 厂商宣传页（尤其是 NVIDIA 消费卡与工作站卡）常把 2:4 稀疏算力标成主推数字（例如 H100 标 `1,979 TFLOPS BF16`、RTX PRO 6000 标 `4 PFLOPS FP4`）。
   - 主流 LLM 训练与推理默认都是**稠密矩阵乘**，做 MFU（Model FLOPs Utilization）与耗时估算时**一律看 Dense 算力**（宣传 Sparse 值除以 2）。
2. **同型号 SXM 版 vs PCIe 版不是一回事**
   - SXM 模组通过主板 **NVSwitch** 实现全互联（如 H100 SXM 达 `900 GB/s`），且 TDP 更高、算力更满；
   - PCIe 卡通常无 NVSwitch（或仅靠 2 卡桥接），卡间只能走 PCIe Gen4/Gen5（`64~128 GB/s`）甚至绕 CPU，**8 卡跑 TP=8 时通信会直接把吞吐拖垮**。

---

## 二、主流 AI GPU 全景对比表

> 以下算力**统一按单卡 Dense（稠密）峰值 TFLOPS** 口径整理（非 2:4 Sparse 标称值），方便横向做真实算力估算。

### 2.1 数据中心主力卡（训练与生产推理）

| 型号（主力形态） | 架构 | 显存容量与类型 | 显存带宽 | BF16 (Dense) | FP8 (Dense) | FP4 (Dense) | 机内互联（双向） | 典型定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A100 80G** (SXM4) | Ampere | 80 GB HBM2e | 2.0 TB/s | 312 T | — | — | NVLink 3 (`600 GB/s`) | 经典训练/微调主力，无原生 FP8 |
| **A800 80G** (SXM4) | Ampere | 80 GB HBM2e | 2.0 TB/s | 312 T | — | — | NVLink 3 (`400 GB/s` 限速) | A100 合规版，算力不变、互联降速 |
| **L40S** (PCIe) | Ada | 48 GB GDDR6 | 0.86 TB/s | 362 T | 733 T | — | 无 NVLink（PCIe Gen4） | 中小模型推理/轻量微调，不适合大 TP |
| **H100 80G** (SXM5) | Hopper | 80 GB HBM3 | 3.35 TB/s | 989 T | 1,979 T | — | NVLink 4 (`900 GB/s`) | 现代训练基准卡，引入原生 FP8 |
| **H800 80G** (SXM5) | Hopper | 80 GB HBM3 | 3.35 TB/s | 989 T | 1,979 T | — | NVLink 4 (`400 GB/s` 限速) | H100 合规版，单卡算力同 H100、互联受限 |
| **H20** (96G SXM) | Hopper | 96 GB HBM3 | **4.0 TB/s** | 148 T | 296 T | — | NVLink 4 (`900 GB/s`) | **高显存高带宽低算力**；非常适合长上下文推理 Decode |
| **H200** (SXM5) | Hopper | **141 GB HBM3e** | **4.8 TB/s** | 989 T | 1,979 T | — | NVLink 4 (`900 GB/s`) | H100 显存升级版；长上下文/大模型减卡利器 |
| **B200** (SXM / GB200) | Blackwell | **180–192 GB HBM3e** | **8.0 TB/s** | 2,250 T | 4,500 T | **9,000 T** | NVLink 5 (`1.8 TB/s`) | 旗舰训练与推理，引入原生 NVFP4 |
| **B300** (Blackwell Ultra) | Blackwell Ultra | **288 GB HBM3e** | **8.0 TB/s** | 2,250 T | 4,500 T | **13,500 T** | NVLink 5 (`1.8 TB/s`) | 超大显存 + 1.5× FP4 算力，面向超大推理与 MoE |

> 注：国内市场亦存在 `H20 141GB` 显存升级配置；`B300` 标称 `288 GB` HBM3e 中系统实际可用显存约 `268–270 GB`；`GB200 / GB300 NVL72` 为整机柜液冷形态（72 张 GPU 处于同一 NVLink 5 域）。

### 2.2 消费级 / 工作站与非 NVIDIA 生态速览

| 型号 | 架构 / 厂商 | 显存容量与类型 | 显存带宽 | BF16 (Dense) | FP8 (Dense) | FP4 (Dense) | 互联与生态特点 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX 4090** | Ada (NVIDIA) | 24 GB GDDR6X | 1.01 TB/s | 165 T | 330 T | — | 无 NVLink；本地调试、小模型 LoRA/推理性价比极高 |
| **RTX 5090** | Blackwell (NVIDIA) | 32 GB GDDR7 | 1.79 TB/s | 210 T | 838 T | 1,676 T | 无 NVLink；带宽大幅跃升，支持原生 FP4 |
| **RTX PRO 6000** | Blackwell (NVIDIA) | **96 GB GDDR7** (ECC) | ~1.6–1.8 TB/s | ~500 T | ~1,000 T | ~2,000 T | 完整 GB202；单卡大显存工作站/服务器推理性价比高，无 NVLink |
| **MI300X** | CDNA 3 (AMD) | **192 GB HBM3** | **5.3 TB/s** | 1,307 T | 2,615 T | — | Infinity Fabric (`896 GB/s`)；超大显存高带宽，ROCm 生态持续追赶 |
| **MI325X** | CDNA 3 (AMD) | **256 GB HBM3e** | **6.0 TB/s** | 1,307 T | 2,615 T | — | MI300X 显存带宽升级版，主打大模型高并发推理 |
| **Ascend 910B** | Da Vinci (华为) | 64 GB HBM2e | ~1.2–1.6 TB/s | ~320–400 T | 有限/演进中 | — | HCCS 机内互联（8 卡总计约 `392 GB/s`）；CANN 生态，国产算力主力 |

> 注：RTX 4090 / 5090 表格中 BF16 算力按 **FP32 累加**（训练与高精度推理常用口径）列出；消费卡 FP16 累加口径会高出一倍，但实际训练中容易精度不足。

---

## 三、硬件特性如何影响算法与部署决策

### 3.1 代际演进与精度支持路线

```text
Ampere (A100 / A800)
  ├─ 显存：80 GB HBM2e · 2.0 TB/s
  ├─ 精度：BF16 / TF32（无原生 FP8 Tensor Core）
  └─ 互联：NVLink 3（600 GB/s；A800 限 400 GB/s）
        │
        ▼
Hopper (H100 / H800 / H200 / H20)
  ├─ 显存：80 ~ 141 GB HBM3/3e · 3.35 ~ 4.8 TB/s
  ├─ 精度：新增原生 FP8（Transformer Engine，2× BF16 吞吐）
  └─ 互联：NVLink 4（900 GB/s；H800 限 400 GB/s）
        │
        ▼
Blackwell / Ultra (B200 / B300)
  ├─ 显存：192 ~ 288 GB HBM3e · 8.0 TB/s
  ├─ 精度：新增原生 FP4（NVFP4，2×~3× FP8 吞吐）
  └─ 互联：NVLink 5（1.8 TB/s；NVL72 单域扩展至 72 卡）
```

- **为什么在 A100 上开 FP8 反而可能更慢？** A100 没有原生 FP8 Tensor Core，加载 FP8 权重后只能在算子内部反量化回 BF16/FP16 计算（仅省显存、不加速算力，即 W8A16 逻辑）；从 **Hopper** 开始才有真正 2× 吞吐的原生 FP8 硬件加速。
- **为什么部署脚本（如 [vllm.md](../serving_and_agent/vllm.md)）常配 `--dtype bfloat16 --quantization fp8_per_tensor --kv-cache-dtype auto`？** 在 Hopper/Blackwell 上用 FP8 压低权重显存并吃满 FP8 算力，同时把 KV Cache 留在 BF16 保住 256K 长上下文精度。

### 3.2 Compute-Bound vs Memory-Bound（算术强度拐点）

硬件的**算术强度拐点（Ridge Point）**决定了多大的 Batch 才能把 GPU 算力真正打满：

$$\text{算术强度拐点} = \frac{\text{峰值 Dense 算力 (FLOPs/s)}}{\text{显存带宽 (Bytes/s)}}$$

| 型号 | BF16 拐点（FLOPs/Byte） | FP8 拐点（FLOPs/Byte） | 算法直觉解读 |
| :--- | :--- | :--- | :--- |
| **H20** (96G) | `148 / 4.0 ≈ 37` | `296 / 4.0 ≈ 74` | 拐点极低——小 Batch 就能打满算力，**显存大、带宽高**，天生适合 Decode 推理；但做 Pretrain / 大吞吐 Prefill 会被算力卡死 |
| **A100** (80G) | `312 / 2.0 ≈ 156` | — | 算力与带宽较均衡 |
| **H200** (141G) | `989 / 4.8 ≈ 206` | `1,979 / 4.8 ≈ 412` | 比 H100 拐点更低、带宽更大，推理 Decode 明显更快 |
| **H100** (80G) | `989 / 3.35 ≈ 295` | `1,979 / 3.35 ≈ 591` | FP8 算力极高，推理 Decode 需足够大的并发 Batch 才能摆脱带宽瓶颈 |
| **B200** (192G) | `2,250 / 8.0 ≈ 281` | `4,500 / 8.0 ≈ 563` | FP4 拐点高达 `1,125 FLOPs/Byte`——低精度下极度依赖大 Batch 或长 Prefill 吃满算力 |

- **Prefill / 训练（Compute-Bound）**：一次前向并行处理几千~几十万个 token，权重只读一次就做大量矩阵乘，算术强度远超拐点 → **优先看 Dense TFLOPS 与互联带宽**。
- **Decode 逐 token 生成（Memory-Bound）**：Batch 很小时，每吐 1 个 token 都要把整套权重和历史 KV Cache 从 HBM 搬一遍，算术强度远低于拐点 → **优先看显存带宽（TB/s）与显存容量（决定最大并发 Batch）**。

### 3.3 互联拓扑与并行策略（PCIe / SXM NVSwitch / NVL72）

```text
层级 1：卡内显存（HBM2e / HBM3 / HBM3e）
  └─ 2.0 ~ 8.0 TB/s ──▶ 单卡计算与 KV Cache 读写

层级 2：单机卡间（SXM NVSwitch vs 无 NVLink PCIe）
  ├─ SXM NVLink：400 ~ 1,800 GB/s（双向） ──▶ 适合 TP（张量并行）/ 单机 EP
  └─ PCIe Gen4/5：64 ~ 128 GB/s（常绕 CPU）──▶ 尽量不做多卡 TP，改用 DP 多副本

层级 3：跨机网络（InfiniBand / RoCE RDMA）
  └─ 400 ~ 800 Gbps / NIC（约 50 ~ 100 GB/s）──▶ 适合 PP（流水线并行）/ DP 梯度同步

层级 4：整机柜大互联域（GB200 / GB300 NVL72）
  └─ 72 卡共处同一 NVLink 5 交换域（1.8 TB/s/卡）──▶ 超大 MoE 可直接跨 72 卡做高速 EP
```

- **TP（张量并行）严格锁在 NVLink 域内**：TP 每层前向 + 反向都要做多次 AllReduce，通信量极大。8 卡 SXM（NVSwitch）跑 `TP=8` 很顺畅；换成无 NVLink 的 PCIe 卡（如 L40S / 4090 / RTX PRO 6000），`TP > 2` 时通信开销往往盖过并行收益，宁可改用多副本 DP 或缩小模型。
- **H800 / A800 限速的影响**：机内 NVLink 从 `900 / 600 GB/s` 降到 `400 GB/s`，对 `TP=2/4` 影响可控，但在 `TP=8` 或高频 All-to-All 的大规模 MoE 训练中通信占比会明显上升，更需要依赖计算-通信重叠（overlap）与合理的并行切分。
- **GB200 / GB300 NVL72 的架构意义**：传统单机 NVLink 域上限是 8 卡，跨机只能退回 IB/RoCE（带宽低一个量级）；NVL72 将 **72 张 GPU 纳入同一个 NVLink 5 交换域**，使得超大规模 MoE 可以把几十上百个专家直接做大范围 **EP（Expert Parallel）**，无需跨慢速网络做 All-to-All。

### 3.4 HBM 与 GDDR 的本质区别

| 对比维度 | HBM（HBM2e / HBM3 / HBM3e） | GDDR（GDDR6 / GDDR6X / GDDR7） |
| :--- | :--- | :--- |
| 物理形态 | 3D 垂直堆叠，通过硅中介层（CoWoS）紧贴 GPU Die | 平面排布在 PCB 板上环绕芯片 |
| 位宽与带宽 | 超宽总线（4096~8192-bit），带宽 `2.0 ~ 8.0 TB/s` | 较窄总线（256~512-bit），带宽 `0.86 ~ 1.8 TB/s` |
| 单卡容量 | `64 ~ 288 GB`，易做大容量 ECC | `24 ~ 96 GB`（RTX PRO 6000 达 96 GB） |
| 成本与定位 | 封装昂贵、产能受限；数据中心训练与高并发推理主力 | 成本低、易获得；消费级、工作站与性价比推理卡 |

---

## 四、按算法任务场景选卡速查

| 任务场景 | 第一瓶颈 | 推荐主力卡型 | 选型与避坑提示 |
| :--- | :--- | :--- | :--- |
| **大模型预训练 / 大规模 Midtrain** | Dense 算力 + 机内/跨机互联 | `B200` / `H100` / `H200`（SXM + IB） | 必选 SXM + IB/RoCE；优先吃满 BF16/FP8 算力，关注集群 MFU 而非单卡峰值 |
| **7B~32B 长上下文 SFT（128K~256K）** | 显存容量（激活值 + 优化器）+ 机内通信 | `H200` / `H100` / `H800` / `A100 80G` | 256K 训练开启 Context Parallelism（CP）+ 梯度检查点；`141GB` 的 H200 能大幅减少 CP/TP 切分与通信 |
| **在线 RL（Rollout + Train 混布 / 分离）** | Rollout 阶段看带宽与显存；Train 阶段看算力 | 混布：`H200` / `B200`；PD/训推分离：推理池可用 `H20` / `H200`，训练池用 `H100` / `B200` | RL 的长尾 rollout 往往是显存/并发受限，推理池优先保障大显存与高 KV Cache 并发 |
| **256K 多模态 / Agent 生产推理** | 显存容量（KV Cache）+ 显存带宽 | `H200` / `H20` / `B200` / `B300` | `H20`（96G/141G + 4 TB/s）在 Decode 推理性价比极高；Hopper+ 优先开 FP8 权重 + BF16 KV Cache + Prefix Caching |
| **本地 Debug / 小模型微调 / 单卡原型** | 显存容量 + 成本 | `RTX PRO 6000` (96G) / `RTX 5090` (32G) / `RTX 4090` (24G) | 无 NVLink，尽量避免在消费卡上强跑多卡大 TP |

---

## 五、拿到新机器 10 秒验卡命令

登录新开发机或训练节点后，用以下 4 条命令快速摸清卡型、互联拓扑与跨机网络：

```bash
# 1. 看卡型（注意区分 SXM vs PCIe）、显存容量、驱动与 CUDA 版本、功耗上限
nvidia-smi

# 2. 看机内卡间拓扑（最关键！）
#    NV# (如 NV12/NV18) = NVLink / NVSwitch 直连；PIX/PHB/SYS = 走 PCIe/CPU 桥接
nvidia-smi topo -m

# 3. 看 NVLink 链路状态与单链路带宽（核验是否满速或 H800/A800 限速版）
nvidia-smi nvlink --status

# 4. 看跨机 InfiniBand / RoCE 高速网卡状态（State: Active 且看 Rate 如 400 Gb/sec）
ibstat
```

> 在 `nvidia-smi topo -m` 输出中，如果任意两卡之间全是 `NV12` / `NV18`（表示多条 NVLink 通道全互联），说明是 **SXM + NVSwitch** 机器，可放心拉满单机 TP；如果出现 `SYS`（跨 NUMA CPU 互联）或 `PHB`（同一 PCIe Root），跨卡做 TP 通信会明显掉速。
