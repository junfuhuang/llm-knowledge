# Qwen3 & Qwen3.5 技术报告：36T 多语言语料工程与思考/非思考统一底座

- **模型家族**：Qwen3 / Qwen3.5
- **机构**：Alibaba Qwen Team | **时间**：2025–2026 | **开放层级**：`Open-Weights-Report` | **推荐度**：`5/5`
- **原始链接**：https://huggingface.co/Qwen

## 1. 架构创新 (Architecture & Attention / MoE)
同时覆盖 Dense 与高稀疏度细粒度 MoE 矩阵（从端侧小参数到大参数旗舰），架构上强化长序列位置外推与统一双模式（Thinking Mode 与 Non-Thinking Mode 无缝切换）原生支持。

## 2. 数据工程与配比 (Data Pipeline & Synthetic Curation)
预训练规模高达 36T Tokens（覆盖 119 种语言与方言）；核心亮点是『用多模态视觉语言模型反哺文本预训练』——利用 VL 模型大规模解析海量 PDF、教材扫描件中的复杂数学公式、表格和结构化知识，配合代码与数学合成语料大幅抬高知识密度。

## 3. 优化器、精度与训练稳定性 (Optimization & Low-Precision)
多阶段学习率与 Batch Size 渐进放大调度：第一阶段海量通用语料打底，第二阶段提高 STEM/代码/推理浓度，第三阶段高质量长文本加速学习率衰减；小模型广泛受益于强教师模型的知识蒸馏。

## 4. 分布式并行与基础设施 (Distributed Systems & MFU)
针对 1M 级长上下文训练与推理优化了渐进式扩窗（Progressive Context Scaling）与 Chunked Prefill / 分布式序列并行机制，严控长文本激活显存。

## 5. Mid-training、长上下文与后训练衔接
在预训练末期与后训练衔接处，通过分阶段长上下文合成数据与结构化思维链冷启动，使单一模型能够根据预算动态切换快思考与慢思考，无需拆分成两套独立模型线。

## 6. 核心评测结论与小规模复现启发
【数据工程教科书】证明了当互联网纯网页语料见顶后，『多模态文档解析提取 + 针对性合成推理数据』是突破 30T+ Token 质量瓶颈的核心抓手。
