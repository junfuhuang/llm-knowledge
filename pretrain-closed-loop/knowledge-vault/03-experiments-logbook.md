# 全栈实验与踩坑复盘日志（预训练消融 · GRPO 强化学习 · 评测压测）

## [MGPU-02] 【多卡 RL 架构实验 · AutoDL 4×4090 约 ¥5】verl 4 卡训推协同：TP=2 vLLM 采样 + FSDP=4 GRPO 策略更新实战 (`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` · `planned`)

- **规模配置**：总参数 `3000.0M`（激活 `3000.0M`） | 训练/采样预算 `0.020B Tokens`
- **算法与系统**：`Qwen2.5/Qwen3-3B + verl HybridEngine (vLLM + FSDP)` | 优化/RL策略：`GRPO (G=8, Clip-Higher, Rollout TP=2, Actor FSDP=4)` | 精度：`BF16` | 运行形态：`4-GPU Co-located HybridEngine (TP=2 Rollout / FSDP=4 Train)` (按时租用 4x RTX 4090 24GB (AutoDL ~¥8/h, 实操 30min ~¥4-5))
- **预算与实测指标**：预算 `30 min 多卡训推切换验证` | 预估峰值显存 `17.8 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：在单张 24GB 4090 塞不下 7B GRPO 全流程时，租用 4×4090 (总计 96GB) 通过 verl HybridEngine (Rollout TP=2 + Actor FSDP=4 + Sleep Mode 释放 KV Cache) 跑通 3B/7B 数学 GRPO。
- **踩坑与稳定性复盘**：vLLM `gpu_memory_utilization` 在同卡混部时不能设 0.9，需控制在 0.5~0.6 并开启 `enable_sleep_mode=True`，否则切换回 FSDP 反向传播时会触发 CUDA OOM。

## [MGPU-01] 【多卡 15分钟低成本实验 · AutoDL 4×4090 约 ¥3】1.5B 模型 DDP(爆显存) vs ZeRO-1 vs FSDP(ZeRO-3) vs TP 显存与带宽实测 (`① 预训练 & Mid-training [核心主干]` · `planned`)

- **规模配置**：总参数 `1500.0M`（激活 `1500.0M`） | 训练/采样预算 `0.010B Tokens`
- **算法与系统**：`1.5B Modern Transformer + Megatron Column/Row TP` | 优化/RL策略：`AdamW (DDP vs ZeroRedundancyOptimizer vs FSDP)` | 精度：`BF16` | 运行形态：`4-GPU DDP / ZeRO-1 / FSDP(ZeRO-3) / TP=2` (按时租用 4x RTX 4090 24GB (AutoDL ~¥8/h, 实操 15min ~¥2-3))
- **预算与实测指标**：预算 `15 min 极速对比 (torchrun --nproc_per_node=4 dist_parallel_lab.py)` | 预估峰值显存 `8.1 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：验证 1.5B 模型在 4×RTX 4090 (24GB PCIe) 上跑纯 DDP 必爆显存 (~24.9GB)，开启 FSDP(ZeRO-3) 后单卡降至 ~8.1GB 轻松跑通，并实测 PCIe (~18GB/s) 与 NVLink (~300GB/s+) 的 All-Reduce 总线带宽差异。
- **踩坑与稳定性复盘**：【租卡省钱与避坑】消费级 4x4090 走主板 PCIe 无 NVLink，跑 FSDP/ZeRO-2 性价比极高，但 TP=4 每层两次 All-Reduce 会受 PCIe 带宽限制；做完 15 分钟测试拿到回传数据后务必立刻切『无卡模式关机/销毁』防忘关扣费！
- **实验结论**：曲线 step 1→4 依次对应 DDP(24.9G OOM) → ZeRO-1(12.3G) → ZeRO-2(10.2G) → FSDP ZeRO-3(8.1G) 的单卡显存阶梯跳水。

## [EXT-02] 【选修 · 向上系统】带外部检索 Token 掩码的微缩 Search-R1（Agentic RAG）多跳问答实验 (`④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩` · `planned`)

- **规模配置**：总参数 `1500.0M`（激活 `1500.0M`） | 训练/采样预算 `0.020B Tokens`
- **算法与系统**：`Qwen3-1.7B + Local Search Tool + GRPO` | 优化/RL策略：`GRPO with Retrieved-Token Masking` | 精度：`BF16` | 运行形态：`Single H20 96GB` (1x NVIDIA H20 96GB)
- **预算与实测指标**：预算 `Tool-Interactive Rollout (~1.5h)` | 预估峰值显存 `22.0 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：对比静态 Top-3 检索拼接与『模型自主生成 `<search>` + GRPO 奖励（屏蔽返回片段梯度）』在两跳推理题上的准确率。

## [EXT-01] 【选修 · 向下算子】在 H20 上用 Triton 体验 Fused RMSNorm / 融合交叉熵显存与带宽加速比 (`④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩` · `planned`)

- **规模配置**：总参数 `1500.0M`（激活 `1500.0M`） | 训练/采样预算 `0.010B Tokens`
- **算法与系统**：`OpenAI Triton / Liger-Kernel vs Native PyTorch` | 优化/RL策略：`Roofline Bandwidth Benchmark` | 精度：`BF16` | 运行形态：`Single H20 96GB` (1x NVIDIA H20 96GB)
- **预算与实测指标**：预算 `Memory-Bandwidth Roofline (~30 min)` | 预估峰值显存 `12.0 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：利用 H20 4.0 TB/s 显存带宽，对比融合 Triton Kernel 与原生 PyTorch 在大词表下的显存下降幅度与吞吐提升。

## [EVAL-01] 【评测与推理解锁】Pass@1 vs Pass@8 推理潜力评估、去污染审计与 H20 Prefix Cache 压测 (`③ 评测防污染 · 推理加速 · Agent沙箱 [核心主干]` · `planned`)

- **规模配置**：总参数 `4000.0M`（激活 `4000.0M`） | 训练/采样预算 `0.010B Tokens`
- **算法与系统**：`vLLM / SGLang + lm-evaluation-harness` | 优化/RL策略：`Eval & Serving Benchmark (BF16 vs FP8 KV Cache)` | 精度：`BF16 / FP8` | 运行形态：`Single H20 96GB` (1x NVIDIA H20 96GB)
- **预算与实测指标**：预算 `Memory-Bandwidth Bound (4.0 TB/s)` | 预估峰值显存 `26.0 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：1) 对比强化学习前后 Pass@1 与 Pass@16 的变化（验证 RL 是提升了单次命中率还是拓宽了能力边界）；2) 在 H20 上实测开启 Prefix Caching 对同题多采样吞吐的加速比。

## [POST-02] 【后训练进阶 · 单卡 96GB】Qwen3-4B / OLMo-7B 精调 SFT vs On-Policy DPO 对齐实验 (`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` · `planned`)

- **规模配置**：总参数 `4000.0M`（激活 `4000.0M`） | 训练/采样预算 `0.050B Tokens`
- **算法与系统**：`Qwen3-4B-Base (LoRA r=32 vs 全参 Activation Checkpointing)` | 优化/RL策略：`AdamW (lr=2e-5 SFT -> lr=5e-7 DPO beta=0.1)` | 精度：`BF16` | 运行形态：`Single 96GB Card` (1x H20 / P800 96GB)
- **预算与实测指标**：预算 `1.20e18 FLOPs` | 预估峰值显存 `54.0 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：利用 H20/P800 的 96GB 大显存直接跑 4B-7B 模型：对比『仅做 SFT』与『SFT 后用模型自采样 4 条回答构造偏好对跑 DPO』在指令格式遵循与幻觉率上的改善。

## [POST-01] 【后训练破冰 · 单卡 H20】手写纯 PyTorch GRPO 可验证规则强化学习实验 (`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` · `planned`)

- **规模配置**：总参数 `1500.0M`（激活 `1500.0M`） | 训练/采样预算 `0.020B Tokens`
- **算法与系统**：`1.5B Base / SFT Checkpoint (或极简推理沙箱模型)` | 优化/RL策略：`GRPO (G=8, clip=0.2/0.28 Clip-Higher, kl_beta=0.01)` | 精度：`BF16` | 运行形态：`Single H20 (Rollout + Policy Update 同卡)` (1x NVIDIA H20 96GB (4.0 TB/s))
- **预算与实测指标**：预算 `Rollout-Bound (~45 min)` | 预估峰值显存 `18.5 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：使用 `starter-kit/posttrain_grpo.py`，在不引入任何 Critic 价值网络的情况下，仅靠组内 G=8 相对奖励归一化 + `<think>...</think><answer>...</answer>` 格式与算术精确匹配奖励，使准确率显著跃升。
- **踩坑与稳定性复盘**：重点观察两个指标：1) 若某道题 G=8 个回答全错（reward 全 0），优势为 0 无梯度，需开启难度课程或动态重采；2) 监控策略熵防止过早坍塌为单一模板。

## [SGPU-03] 【单卡第4周】86.8M 前沿配方复现：AdamW vs Muon 优化器 + WSD 退火期高质量数据注入 (`① 预训练 & Mid-training [核心主干]` · `planned`)

- **规模配置**：总参数 `86.8M`（激活 `86.8M`） | 训练/采样预算 `1.000B Tokens`
- **算法与系统**：`12L-640H-10A, GQA + QK-Norm` | 优化/RL策略：`AdamW vs Muon + WSD Schedule` | 精度：`BF16` | 运行形态：`Single-GPU + Activation Checkpointing` (1x 昆仑芯 P800 / H20 (96GB))
- **预算与实测指标**：预算 `5.10e17 FLOPs` | 预估峰值显存 `5.3 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：在单卡 10GB 显存内复现两项最新工业界主流配方：1) 对比 Muon 与 AdamW 在相同步数下的 Val Loss 收敛速度；2) 在最后 15% 退火期混入高质量数学/代码合成数据观察下游提分。

## [SGPU-02] 【单卡第3周】58.2M 架构与防炸消融：经典 GPT-2 vs 现代架构 + QK-Norm 抑制 Loss Spike (`① 预训练 & Mid-training [核心主干]` · `planned`)

- **规模配置**：总参数 `58.2M`（激活 `58.2M`） | 训练/采样预算 `0.600B Tokens`
- **算法与系统**：`12L-512H-8A, 对照 GPT-2 vs Llama3-style + QK-Norm` | 优化/RL策略：`AdamW (lr=1e-3 vs 3e-3 压力测试)` | 精度：`BF16` | 运行形态：`Single-GPU + Grad Accum` (1x H20 / 昆仑芯 P800 (96GB))
- **预算与实测指标**：预算 `2.16e17 FLOPs` | 预估峰值显存 `3.1 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：单卡固定 600M Tokens 预算（FineWeb-Edu 切片），验证：1) RoPE+SwiGLU+RMSNorm 相比 GPT-2 显著降低困惑度；2) 故意调高 lr=3e-3 观察 Loss Spike，并验证加上 QK-Norm 后训练恢复稳定。

## [SGPU-01] 【单卡第1-2周】28.8M Mini-Llama 破冰预训练（300M Tokens，H20 ~13min / P800 ~6min） (`① 预训练 & Mid-training [核心主干]` · `planned`)

- **规模配置**：总参数 `28.8M`（激活 `28.8M`） | 训练/采样预算 `0.300B Tokens`
- **算法与系统**：`8L-512H-8A, RoPE, RMSNorm, SwiGLU (Seq=1024)` | 优化/RL策略：`AdamW (lr=1e-3, warmup=200, grad_accum=8)` | 精度：`BF16` | 运行形态：`Single-GPU + Grad Accum` (1x H20 / 昆仑芯 P800 (96GB))
- **预算与实测指标**：预算 `5.40e16 FLOPs` | 预估峰值显存 `2.1 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：在单张 16G/24G GPU 上利用 BF16 + FlashAttention + 梯度累积，45 分钟内完成 10x Token/Param (300M Tokens) 训练，打通从分词、DataLoader、Checkpoint 到文本生成的全链路。

## [EXP-004] 【多卡参考案例】Mid-training 退火数据配比实验：纯合成数学/代码 vs 35% 通用语料回放 (`① 预训练 & Mid-training [核心主干]` · `planned`)

- **规模配置**：总参数 `350.0M`（激活 `350.0M`） | 训练/采样预算 `1.500B Tokens`
- **算法与系统**：`复用 EXP-002 Stable Checkpoint 分叉退火` | 优化/RL策略：`WSD Linear/Sqrt Decay -> 0` | 精度：`BF16` | 运行形态：`FSDP (ZeRO-2)` (8x GPU)
- **预算与实测指标**：预算 `3.15e18 FLOPs` | 预估峰值显存 `24.8 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：验证退火阶段（最后 15% Tokens）保留 35% FineWeb 高质量回放能否在获得 GSM8K/MBPP 跃升的同时，防止通用阅读理解与输出熵坍塌。

## [EXP-003] 【多卡参考案例】420M 细粒度 MoE（120M 激活）无辅助损失路由负载均衡对照实验 (`① 预训练 & Mid-training [核心主干]` · `running`)

- **规模配置**：总参数 `420.0M`（激活 `120.0M`） | 训练/采样预算 `5.000B Tokens`
- **算法与系统**：`1 Shared + 16 Routed Experts (Top-2), MLA Lite` | 优化/RL策略：`AdamW + Bias Update Step 1e-3` | 精度：`BF16` | 运行形态：`FSDP + Expert Parallel (EP=2)` (8x GPU)
- **预算与实测指标**：预算 `3.60e18 FLOPs` | 预估峰值显存 `28.0 GB` | Val Loss / Reward: `-` | 实测 MFU / 吞吐效率: `-`
- **核心假设**：复现 DeepSeek 无辅助损失动态偏置路由：在相同激活 FLOPs（~120M active）下，对比传统 Aux-Loss (alpha=0.01) 与 Bias-only 动态均衡的专家塌缩率与语言建模困惑度。
- **踩坑与稳定性复盘**：正在观察退火期切入高比例代码数据时，路由偏置更新步长过大导致的瞬时负载抖动。

## [EXP-002] 【多卡参考案例】350M 优化器与稳定性踩坑实验：高学习率下的 Loss Spike 复现与 QK-Norm 修复 (`① 预训练 & Mid-training [核心主干]` · `pitfall_logged`)

- **规模配置**：总参数 `350.0M`（激活 `350.0M`） | 训练/采样预算 `7.000B Tokens`
- **算法与系统**：`24L-1024H-16A, GQA(4 KV), QK-Norm 开关对照` | 优化/RL策略：`AdamW (lr=1.5e-3, clip=1.0)` | 精度：`BF16` | 运行形态：`FSDP (ZeRO-2)` (8x A100 80GB)
- **预算与实测指标**：预算 `1.47e19 FLOPs` | 预估峰值显存 `24.8 GB` | Val Loss / Reward: `2.5900` | 实测 MFU / 吞吐效率: `51.2%`
- **核心假设**：对照《Smol Training Playbook》，验证在激进学习率（1.5e-3）下注意力 Logits 膨胀是否是触发中后期 Loss Spike 的主因，以及加入 QK-Norm 能否彻底消除尖峰。
- **踩坑与稳定性复盘**：【典型踩坑记录】无 QK-Norm 组在 3.1B Tokens 处 Attention Max Logit 突破 120，随后梯度范数暴涨 40 倍触发连续 Loss Spike 且回滚换 Data Shard 仍复发；开启 QK-Norm + z-loss (1e-4) 后全程 Max Logit 稳定在 <25，顺利跑完 7B Tokens。
- **实验结论**：高学习率或混合低精度预训练中，必须提前监控每层 Attention Logit 最大值与 Grad Norm，QK-Norm 几乎零吞吐代价即可显著拓宽稳定学习率区间。

## [EXP-001] 【多卡参考案例】124M Dense 基线复现：RoPE + RMSNorm + SwiGLU + WSD 学习率调度 (`① 预训练 & Mid-training [核心主干]` · `completed`)

- **规模配置**：总参数 `124.0M`（激活 `124.0M`） | 训练/采样预算 `2.500B Tokens`
- **算法与系统**：`12L-768H-12A, RoPE, RMSNorm, SwiGLU` | 优化/RL策略：`AdamW (lr=6e-4, wd=0.1, beta2=0.95)` | 精度：`BF16` | 运行形态：`DDP (ZeRO-1)` (4x A100 80GB)
- **预算与实测指标**：预算 `1.86e18 FLOPs` | 预估峰值显存 `16.4 GB` | Val Loss / Reward: `2.8400` | 实测 MFU / 吞吐效率: `48.5%`
- **核心假设**：在相同 2.5B FineWeb-Edu 切片上，现代 Pre-Norm (RMSNorm+SwiGLU+RoPE) 配合 WSD 调度相比经典 GPT-2 (GELU+Learned Pos+Cosine) 可降低 Val Loss >= 0.12 且方便随时分叉退火。
- **踩坑与稳定性复盘**：初期未开启 FlashAttention 与 torch.compile 时 MFU 仅 24%，开启算子融合并将词表对齐至 64 的倍数后 MFU 提升至 48.5%（吞吐翻倍）。
- **实验结论**：验证通过：Val Loss 从 GPT-2 结构基线的 2.98 降至 2.84；保存了 Stable 阶段末尾 Checkpoint 供后续退火消融直接复用。
