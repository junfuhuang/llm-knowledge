# DeepSeek-V3 / V4 技术报告体系：极致软硬协同 MoE 与稀疏压缩长上下文

- **模型家族**：DeepSeek-V3 → V4 系列
- **机构**：DeepSeek | **时间**：2025–2026 | **开放层级**：`Open-Weights-Report` | **推荐度**：`5/5`
- **原始链接**：https://github.com/deepseek-ai

## 1. 架构创新 (Architecture & Attention / MoE)
1) V3 奠定 MLA（多头潜在注意力）+ 细粒度共享专家 DeepSeekMoE + Multi-Token Prediction (MTP)；
2) V4 进一步引入混合压缩稀疏注意力（CSA + HCA），将 1M 长上下文下的 KV Cache 压降至前代约 10%；
3) 引入流形约束超连接（Manifold-Constrained Hyper-Connections, mHC）改善超深大规模 MoE 跨层信息路由。

## 2. 数据工程与配比 (Data Pipeline & Synthetic Curation)
预训练规模从 V3 的 14.8T Tokens 扩展至 V4 世代的 32–33T Tokens；显著提高超长结构化文档、专业科研/代码库以及多步 Agent 执行轨迹（Execution Traces）在预训练中后期的权重。

## 3. 优化器、精度与训练稳定性 (Optimization & Low-Precision)
原生大规模 FP8 混合精度训练标杆（细粒度 Tile/Block 缩放抑制激活离群值）；采用无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing），通过动态偏置更新避免传统辅助 Loss 损害主任务表示质量。

## 4. 分布式并行与基础设施 (Distributed Systems & MFU)
通过计算与跨节点 All-to-All 通信深度重叠（如 DualPipe 双向流水线思想与定制通信 Kernel），在受限互联带宽下依然实现极高有效算力利用率与极低训练单 Token 成本。

## 5. Mid-training、长上下文与后训练衔接
分阶段渐进扩展上下文至 1M Window；后训练衔接上除了大规模 RL，V4 管线重点引入来自多领域专家教师模型的 On-Policy Distillation（在线策略蒸馏），兼顾长思维链深度与推理效率。

## 6. 核心评测结论与小规模复现启发
【必读首选】证明了『算法架构必须与 GPU 显存带宽/通信拓扑联合设计』。小规模可复现实验：无辅助损失 MoE 路由偏置更新 vs 传统 Aux-Loss 对比。
