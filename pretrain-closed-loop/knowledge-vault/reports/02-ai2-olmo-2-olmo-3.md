# OLMo 2 & OLMo 3 全开源技术报告：100% 透明的数据、混合注意力与训练动态

- **模型家族**：AI2 OLMo 2 / OLMo 3
- **机构**：Allen Institute for AI (AI2) | **时间**：2025–2026 | **开放层级**：`Fully-Open` | **推荐度**：`5/5`
- **原始链接**：https://allenai.org/olmo

## 1. 架构创新 (Architecture & Attention / MoE)
1) 全面转向极致稳定性架构（Post-norm 改进 / QK-Norm 等抑制高频注意力发散）；
2) OLMo 3（7B / 32B）及新一代 TPU MoE 预览探索了 Full Attention 与线性注意力变体（如 Delta Attention）按比例交替堆叠的 Hybrid Attention，大幅降低长上下文显存与训练算力（同等效果节省显著计算量）。

## 2. 数据工程与配比 (Data Pipeline & Synthetic Curation)
唯一连同完整数据清洗配方（Dolma 生态）、去重规则、退火期高价值数学/代码合成混合数据及全过程训练 Checkpoint 全部公开的模型系列；重点展示了预训练阶段直接内建工具调用与推理基础的数据组织方式。

## 3. 优化器、精度与训练稳定性 (Optimization & Low-Precision)
公开了完整的学习率退火（Annealing / Mid-training）曲线与种子敏感性分析，详细记录了在大规模 GPU 与 3000+ 芯片 TPU 集群上的数值稳定性与梯度范数监控策略。

## 4. 分布式并行与基础设施 (Distributed Systems & MFU)
同时覆盖 PyTorch FSDP（GPU）与大规模 TPU 分片并行训练实践，开源全部训练配置与评测基准套件，便于学术界零黑盒复现。

## 5. Mid-training、长上下文与后训练衔接
将预训练明确拆分为『通用大规模 Base 阶段 + 高质量领域/推理退火 Mid-training 阶段』，并专门提供面向开源强化学习研究的 OLMo 3 Think 底座模型。

## 6. 核心评测结论与小规模复现启发
【学术与复现灯塔】当你想知道某项技巧在真实训练中途到底长什么样（而非只看最终跑分），直接拉取 OLMo 的中间 Checkpoint 和训练日志做对比研究。
