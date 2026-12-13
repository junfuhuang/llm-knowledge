# 小规模预训练与消融实验日志（含踩坑复盘）

## [SGPU-03] 【单卡第4周】85M 前沿配方复现：AdamW vs Muon 优化器 + WSD 退火期高质量数据注入 (`planned`)

- **规模配置**：总参数 `85.0M`（激活 `85.0M`） | 训练语料 `1.00B Tokens` | 比例 `11.8 Tokens/ActiveParam`
- **架构与系统**：`12L-640H-10A, GQA + QK-Norm` | 优化器：`AdamW vs Muon + WSD Schedule` | 精度：`BF16` | 并行：`Single-GPU + Activation Checkpointing` (1x GPU (16GB/24GB))
- **预算与指标**：算力 `5.10e17 FLOPs` | 预估单卡显存 `9.4 GB` | Val Loss: `-` | 实测 MFU: `-`
- **核心假设**：在单卡 10GB 显存内复现两项最新工业界主流配方：1) 对比 Muon 与 AdamW 在相同步数下的 Val Loss 收敛速度；2) 在最后 15% 退火期混入高质量数学/代码合成数据观察下游提分。

## [SGPU-02] 【单卡第3周】60M 架构与防炸消融：经典 GPT-2 vs 现代架构 + QK-Norm 抑制 Loss Spike (`planned`)

- **规模配置**：总参数 `60.0M`（激活 `60.0M`） | 训练语料 `0.60B Tokens` | 比例 `10.0 Tokens/ActiveParam`
- **架构与系统**：`12L-512H-8A, 对照 GPT-2 vs Llama3-style + QK-Norm` | 优化器：`AdamW (lr=1e-3 vs 3e-3 压力测试)` | 精度：`BF16` | 并行：`Single-GPU + Grad Accum` (1x GPU (16GB/24GB))
- **预算与指标**：算力 `2.16e17 FLOPs` | 预估单卡显存 `6.2 GB` | Val Loss: `-` | 实测 MFU: `-`
- **核心假设**：单卡固定 600M Tokens 预算（FineWeb-Edu 切片），验证：1) RoPE+SwiGLU+RMSNorm 相比 GPT-2 显著降低困惑度；2) 故意调高 lr=3e-3 观察 Loss Spike，并验证加上 QK-Norm 后训练恢复稳定。

## [SGPU-01] 【单卡第1-2周】30M Mini-Llama 破冰预训练（300M Tokens 快速闭环） (`planned`)

- **规模配置**：总参数 `30.0M`（激活 `30.0M`） | 训练语料 `0.30B Tokens` | 比例 `10.0 Tokens/ActiveParam`
- **架构与系统**：`8L-512H-8A, RoPE, RMSNorm, SwiGLU (Seq=1024)` | 优化器：`AdamW (lr=1e-3, warmup=200, grad_accum=8)` | 精度：`BF16` | 并行：`Single-GPU + Grad Accum` (1x GPU (16GB/24GB))
- **预算与指标**：算力 `5.40e16 FLOPs` | 预估单卡显存 `3.8 GB` | Val Loss: `-` | 实测 MFU: `-`
- **核心假设**：在单张 16G/24G GPU 上利用 BF16 + FlashAttention + 梯度累积，45 分钟内完成 10x Token/Param (300M Tokens) 训练，打通从分词、DataLoader、Checkpoint 到文本生成的全链路。

## [EXP-004] Mid-training 退火数据配比实验：纯合成数学/代码 vs 35% 通用语料回放 (`planned`)

- **规模配置**：总参数 `350.0M`（激活 `350.0M`） | 训练语料 `1.50B Tokens` | 比例 `4.3 Tokens/ActiveParam`
- **架构与系统**：`复用 EXP-002 Stable Checkpoint 分叉退火` | 优化器：`WSD Linear/Sqrt Decay -> 0` | 精度：`BF16` | 并行：`FSDP (ZeRO-2)` (8x GPU)
- **预算与指标**：算力 `3.15e18 FLOPs` | 预估单卡显存 `24.8 GB` | Val Loss: `-` | 实测 MFU: `-`
- **核心假设**：验证退火阶段（最后 15% Tokens）保留 35% FineWeb 高质量回放能否在获得 GSM8K/MBPP 跃升的同时，防止通用阅读理解与输出熵坍塌。

## [EXP-003] 420M 细粒度 MoE（120M 激活）无辅助损失路由负载均衡对照实验 (`running`)

- **规模配置**：总参数 `420.0M`（激活 `120.0M`） | 训练语料 `5.00B Tokens` | 比例 `41.7 Tokens/ActiveParam`
- **架构与系统**：`1 Shared + 16 Routed Experts (Top-2), MLA Lite` | 优化器：`AdamW + Bias Update Step 1e-3` | 精度：`BF16` | 并行：`FSDP + Expert Parallel (EP=2)` (8x GPU)
- **预算与指标**：算力 `3.60e18 FLOPs` | 预估单卡显存 `28.0 GB` | Val Loss: `-` | 实测 MFU: `-`
- **核心假设**：复现 DeepSeek 无辅助损失动态偏置路由：在相同激活 FLOPs（~120M active）下，对比传统 Aux-Loss (alpha=0.01) 与 Bias-only 动态均衡的专家塌缩率与语言建模困惑度。
- **踩坑与稳定性复盘**：正在观察退火期切入高比例代码数据时，路由偏置更新步长过大导致的瞬时负载抖动。

## [EXP-002] 350M 优化器与稳定性踩坑实验：高学习率下的 Loss Spike 复现与 QK-Norm 修复 (`pitfall_logged`)

- **规模配置**：总参数 `350.0M`（激活 `350.0M`） | 训练语料 `7.00B Tokens` | 比例 `20.0 Tokens/ActiveParam`
- **架构与系统**：`24L-1024H-16A, GQA(4 KV), QK-Norm 开关对照` | 优化器：`AdamW (lr=1.5e-3, clip=1.0)` | 精度：`BF16` | 并行：`FSDP (ZeRO-2)` (8x A100 80GB)
- **预算与指标**：算力 `1.47e19 FLOPs` | 预估单卡显存 `24.8 GB` | Val Loss: `2.5900` | 实测 MFU: `51.2%`
- **核心假设**：对照《Smol Training Playbook》，验证在激进学习率（1.5e-3）下注意力 Logits 膨胀是否是触发中后期 Loss Spike 的主因，以及加入 QK-Norm 能否彻底消除尖峰。
- **踩坑与稳定性复盘**：【典型踩坑记录】无 QK-Norm 组在 3.1B Tokens 处 Attention Max Logit 突破 120，随后梯度范数暴涨 40 倍触发连续 Loss Spike 且回滚换 Data Shard 仍复发；开启 QK-Norm + z-loss (1e-4) 后全程 Max Logit 稳定在 <25，顺利跑完 7B Tokens。
- **实验结论**：高学习率或混合低精度预训练中，必须提前监控每层 Attention Logit 最大值与 Grad Norm，QK-Norm 几乎零吞吐代价即可显著拓宽稳定学习率区间。

## [EXP-001] 124M Dense 基线复现：RoPE + RMSNorm + SwiGLU + WSD 学习率调度 (`completed`)

- **规模配置**：总参数 `124.0M`（激活 `124.0M`） | 训练语料 `2.50B Tokens` | 比例 `20.2 Tokens/ActiveParam`
- **架构与系统**：`12L-768H-12A, RoPE, RMSNorm, SwiGLU` | 优化器：`AdamW (lr=6e-4, wd=0.1, beta2=0.95)` | 精度：`BF16` | 并行：`DDP (ZeRO-1)` (4x A100 80GB)
- **预算与指标**：算力 `1.86e18 FLOPs` | 预估单卡显存 `16.4 GB` | Val Loss: `2.8400` | 实测 MFU: `48.5%`
- **核心假设**：在相同 2.5B FineWeb-Edu 切片上，现代 Pre-Norm (RMSNorm+SwiGLU+RoPE) 配合 WSD 调度相比经典 GPT-2 (GELU+Learned Pos+Cosine) 可降低 Val Loss >= 0.12 且方便随时分叉退火。
- **踩坑与稳定性复盘**：初期未开启 FlashAttention 与 torch.compile 时 MFU 仅 24%，开启算子融合并将词表对齐至 64 的倍数后 MFU 提升至 48.5%（吞吐翻倍）。
- **实验结论**：验证通过：Val Loss 从 GPT-2 结构基线的 2.98 降至 2.84；保存了 Stable 阶段末尾 Checkpoint 供后续退火消融直接复用。
