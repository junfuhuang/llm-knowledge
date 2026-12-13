# 底层算子与硬件微架构必修：IO-Aware 分块计算、Hopper 异步流水线与大词表显存消除

- **所属赛道**：`④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩` | **模型/体系**：FlashAttention-3 & Liger-Kernel
- **机构**：Dao-AILab / LinkedIn Systems | **时间**：2024–2026 | **开放层级**：`Fully-Open` | **推荐度**：`5/5`
- **原始链接**：https://github.com/linkedin/Liger-Kernel

## 1. 架构 / 算法核心范式
1) FlashAttention 利用在线 Softmax 在片上 SRAM 分块完成注意力，避免物化 O(N^2) 矩阵到 HBM；
2) Liger-Kernel 用 Triton 实现 Fused Linear Cross-Entropy，彻底消灭 `[B*T, Vocab]` 巨型中间张量。

## 2. 数据管线与可验证奖励工程
直接解锁单卡可跑的序列长度上限（单张 96G H20 可跑的长序列长度直接翻倍）。

## 3. 优化器、精度、KL/Clip 稳定性与防坍塌
归约求和（Softmax 指数和、RMSNorm 方差）必须在 FP32 累加器中进行，防止 BF16/FP8 下数值偏移。

## 4. 分布式训练与推理引擎协同 (Infra / Rollout / MFU)
结合 Roofline 模型解释为什么 H20 (4.0TB/s, 148TF) 和 昆仑芯 P800 (2.4TB/s, 345TF) 的最佳算子分块策略不同。

## 5. 跨阶段衔接（Mid-training / 冷启动 / 在线策略蒸馏）
长上下文退火（64K–1M）与大词表训练时，Fused Cross-Entropy 是单机不 OOM 的关键算子。

## 6. 核心评测结论与单卡 (H20/P800) 可复现启发
【向下硬件地图】只需几百行可读的 Triton 代码，就能亲手摸到 GPU 显存与算力天花板。
