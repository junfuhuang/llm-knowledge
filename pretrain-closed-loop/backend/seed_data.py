# -*- coding: utf-8 -*-
"""
Authoritative seed data implementing the 4-Line LLM Pre-training Closed-Loop Plan:
1. 4-Stage Curriculum & Engineering Playbooks
2. 6-Dimension Open Technical Reports & Closed System Card Reverse-Signals
3. High-Signal Continuous Tracking Inbox
4. Small-Scale Ablation & Pitfall Logbook
"""

from backend.db import now_iso


ROADMAP_SEED = [
    # Stage 1: 理论与极简代码打底
    {
        "stage": 1,
        "stage_name": "阶段 1：理论与极简代码打底",
        "pillar": "Architecture",
        "title": "手写 BPE Tokenizer 与现代 Transformer 核心组件（RoPE / RMSNorm / SwiGLU / GQA）",
        "resource_name": "Stanford CS336 (Language Modeling from Scratch) Assignments 1-2",
        "resource_url": "https://stanford-cs336.github.io/",
        "deliverable": "不依赖 HuggingFace 封装，独立实现字节级 BPE 与 Pre-Norm Transformer 前向/反向并对齐数值精度",
        "status": "in_progress",
        "mastery_level": 3,
        "study_notes": "重点理清词表大小（32k vs 128k+）对压缩率、多语言效率及 Embedding 显存开销的权衡。",
        "sort_order": 1,
    },
    {
        "stage": 1,
        "stage_name": "阶段 1：理论与极简代码打底",
        "pillar": "Optimization",
        "title": "精确推导预训练显存账本、训练 FLOPs（6ND）与 MFU（Model FLOPs Utilization）",
        "resource_name": "Stanford CS336 + Karpathy nanoGPT / llm.c",
        "resource_url": "https://github.com/karpathy/llm.c",
        "deliverable": "建立参数权重、梯度、AdamW 优化器状态与激活值显存核算表，跑通 124M 模型完整训练循环",
        "status": "done",
        "mastery_level": 5,
        "study_notes": "BF16 混合精度下静态显存约 16 Bytes/Param（权重2 + 梯度2 + FP32主权重4 + Adam m/v 8），激活显存随 Batch*Seq*Hidden 增长。",
        "sort_order": 2,
    },
    {
        "stage": 1,
        "stage_name": "阶段 1：理论与极简代码打底",
        "pillar": "Infra",
        "title": "走读工业级预训练代码骨架：torchtitan 与 OLMo 训练循环拆解",
        "resource_name": "PyTorch torchtitan & AI2 OLMo GitHub",
        "resource_url": "https://github.com/pytorch/torchtitan",
        "deliverable": "绘制从 DataLoader Checkpoint 恢复、梯度裁剪到异步指标记录的完整工程流程图",
        "status": "todo",
        "mastery_level": 1,
        "study_notes": "",
        "sort_order": 3,
    },
    # Stage 2: 数据工程与炼丹消融直觉
    {
        "stage": 2,
        "stage_name": "阶段 2：数据工程与炼丹消融直觉",
        "pillar": "Data",
        "title": "掌握万亿级网页语料清洗管线：URL过滤、文本提取、MinHash 去重与质量分类器",
        "resource_name": "Hugging Face FineWeb & FineWeb-Edu 技术报告",
        "resource_url": "https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1",
        "deliverable": "使用小规模 CommonCrawl 切片复现启发式过滤 + 教育质量打分筛选对比实验",
        "status": "todo",
        "mastery_level": 2,
        "study_notes": "全局去重过度有时反而伤性能，按快照独立去重 + 模型打分过滤是 FineWeb 核心经验。",
        "sort_order": 1,
    },
    {
        "stage": 2,
        "stage_name": "阶段 2：数据工程与炼丹消融直觉",
        "pillar": "Optimization",
        "title": "精读《The Smol Training Playbook》：Loss Spike 诊断、WSD 调度与小规模消融陷阱",
        "resource_name": "Hugging Face - The Smol Training Playbook",
        "resource_url": "https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook",
        "deliverable": "整理『小模型消融结论在放大时失效的 5 种典型场景』及 QK-Norm / Z-loss 稳定训练清单",
        "status": "in_progress",
        "mastery_level": 3,
        "study_notes": "Warmup-Stable-Decay (WSD) 无需提前锁死总 Token 数，极适合配合退火期注入高质量数据做消融。",
        "sort_order": 2,
    },
    {
        "stage": 2,
        "stage_name": "阶段 2：数据工程与炼丹消融直觉",
        "pillar": "Optimization",
        "title": "完成优化器与架构微型消融实验：AdamW vs Muon、Dense vs 细粒度 MoE",
        "resource_name": "Muon Optimizer Papers & DeepSeekMoE Architecture",
        "resource_url": "https://arxiv.org/",
        "deliverable": "在 150M-350M 规模完成相同 Token 预算下的收敛速度、最终 Val Loss 与吞吐对比报告",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 3,
    },
    {
        "stage": 2,
        "stage_name": "阶段 2：数据工程与炼丹消融直觉",
        "pillar": "Data",
        "title": "多模态辅助数据清洗与合成预训练语料设计（PDF公式提取、合成教科书与代码改写）",
        "resource_name": "Qwen3 技术报告 & Cosmopedia / Nemotron-CC",
        "resource_url": "https://huggingface.co/Qwen",
        "deliverable": "设计一套针对理工科 PDF/代码的清洗+改写 Prompt 管线并评估下游 GSM8K/HumanEval 增益",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 4,
    },
    # Stage 3: 超大规模分布式并行系统
    {
        "stage": 3,
        "stage_name": "阶段 3：超大规模分布式并行系统",
        "pillar": "Infra",
        "title": "吃透 5D 并行机制：DP(ZeRO/FSDP) + TP + PP + CP(长序列) + EP(专家并行)",
        "resource_name": "Hugging Face - The Ultra-Scale Playbook",
        "resource_url": "https://huggingface.co/spaces/nanotron/ultrascale-playbook",
        "deliverable": "根据节点内 NVLink 带宽与跨节点 IB/RoCE 带宽，能独立推算给定模型规模的最优并行切分方案",
        "status": "todo",
        "mastery_level": 1,
        "study_notes": "TP 尽量限制在单机 NVLink 域内；PP 注意 Bubble 率（1F1B / Zero-Bubble）；MoE 核心瓶颈在 All-to-All 通信重叠。",
        "sort_order": 1,
    },
    {
        "stage": 3,
        "stage_name": "阶段 3：超大规模分布式并行系统",
        "pillar": "Infra",
        "title": "深入 FP8 混合精度训练与通信计算重叠（DualPipe / 细粒度 Tile/Block Quantization）",
        "resource_name": "DeepSeek-V3 / V4 Technical Reports & TransformerEngine",
        "resource_url": "https://github.com/deepseek-ai",
        "deliverable": "梳理哪些算子（Embedding、Output Head、Norm、MoE Gating）必须保持高精度以防数值发散",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "stage": 3,
        "stage_name": "阶段 3：超大规模分布式并行系统",
        "pillar": "Architecture",
        "title": "超长上下文架构演进：MLA 潜在注意力、压缩稀疏注意力（CSA/HCA）与线性混合注意力",
        "resource_name": "DeepSeek-V4 & AI2 OLMo 3 Hybrid Attention Reports",
        "resource_url": "https://allenai.org/olmo",
        "deliverable": "对比标准 GQA、MLA、Linear+Full Hybrid 在 128K-1M 上下文下的 KV Cache 占用与大海捞针表现",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 3,
    },
    # Stage 4: Mid-training 与前沿闭环沉淀
    {
        "stage": 4,
        "stage_name": "阶段 4：Mid-training 与前沿闭环沉淀",
        "pillar": "Mid-training",
        "title": "研究 Mid-training（退火/中期训练）范式：长上下文渐进扩窗与推理/Agent 轨迹打底",
        "resource_name": "OLMo 2/3 + Qwen3 + DeepSeek-V4 Mid-training 章节",
        "resource_url": "https://arxiv.org/",
        "deliverable": "总结『Pre-training for RL』关键规律：如何在预训练末期为后续强化学习保留高熵探索能力与推理先验",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
    {
        "stage": 4,
        "stage_name": "阶段 4：Mid-training 与前沿闭环沉淀",
        "pillar": "Mid-training",
        "title": "闭源三巨头 System Card / Model Card 反向信号研读法",
        "resource_name": "GPT-6.3 Astra / Gemini 4 / Claude Fable 5.2 & Opus 5.5 System Cards",
        "resource_url": "",
        "deliverable": "从闭源系统卡评测项反推前沿演进方向（原生音视频预训练、24小时长时自主 Agent 记忆与状态保持）",
        "status": "todo",
        "mastery_level": 2,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "stage": 4,
        "stage_name": "阶段 4：Mid-training 与前沿闭环沉淀",
        "pillar": "Architecture",
        "title": "完成主流前沿模型家族 6 维横向对比矩阵并归档至 Git 知识库",
        "resource_name": "本系统 6 维精读矩阵 -> Markdown Vault 导出",
        "resource_url": "",
        "deliverable": "形成覆盖 DeepSeek / OLMo / Qwen / Gemma / 闭源信号的结构化对比手册并推送远端仓库",
        "status": "todo",
        "mastery_level": 1,
        "study_notes": "",
        "sort_order": 3,
    },
]


TECH_REPORTS_SEED = [
    {
        "model_family": "DeepSeek-V3 → V4 系列",
        "report_title": "DeepSeek-V3 / V4 技术报告体系：极致软硬协同 MoE 与稀疏压缩长上下文",
        "organization": "DeepSeek",
        "release_period": "2025–2026",
        "openness_tier": "Open-Weights-Report",
        "source_url": "https://github.com/deepseek-ai",
        "dim_architecture": "1) V3 奠定 MLA（多头潜在注意力）+ 细粒度共享专家 DeepSeekMoE + Multi-Token Prediction (MTP)；\n2) V4 进一步引入混合压缩稀疏注意力（CSA + HCA），将 1M 长上下文下的 KV Cache 压降至前代约 10%；\n3) 引入流形约束超连接（Manifold-Constrained Hyper-Connections, mHC）改善超深大规模 MoE 跨层信息路由。",
        "dim_data_pipeline": "预训练规模从 V3 的 14.8T Tokens 扩展至 V4 世代的 32–33T Tokens；显著提高超长结构化文档、专业科研/代码库以及多步 Agent 执行轨迹（Execution Traces）在预训练中后期的权重。",
        "dim_optimization_precision": "原生大规模 FP8 混合精度训练标杆（细粒度 Tile/Block 缩放抑制激活离群值）；采用无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing），通过动态偏置更新避免传统辅助 Loss 损害主任务表示质量。",
        "dim_distributed_infra": "通过计算与跨节点 All-to-All 通信深度重叠（如 DualPipe 双向流水线思想与定制通信 Kernel），在受限互联带宽下依然实现极高有效算力利用率与极低训练单 Token 成本。",
        "dim_mid_training": "分阶段渐进扩展上下文至 1M Window；后训练衔接上除了大规模 RL，V4 管线重点引入来自多领域专家教师模型的 On-Policy Distillation（在线策略蒸馏），兼顾长思维链深度与推理效率。",
        "dim_takeaways": "【必读首选】证明了『算法架构必须与 GPU 显存带宽/通信拓扑联合设计』。小规模可复现实验：无辅助损失 MoE 路由偏置更新 vs 传统 Aux-Loss 对比。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "model_family": "AI2 OLMo 2 / OLMo 3",
        "report_title": "OLMo 2 & OLMo 3 全开源技术报告：100% 透明的数据、混合注意力与训练动态",
        "organization": "Allen Institute for AI (AI2)",
        "release_period": "2025–2026",
        "openness_tier": "Fully-Open",
        "source_url": "https://allenai.org/olmo",
        "dim_architecture": "1) 全面转向极致稳定性架构（Post-norm 改进 / QK-Norm 等抑制高频注意力发散）；\n2) OLMo 3（7B / 32B）及新一代 TPU MoE 预览探索了 Full Attention 与线性注意力变体（如 Delta Attention）按比例交替堆叠的 Hybrid Attention，大幅降低长上下文显存与训练算力（同等效果节省显著计算量）。",
        "dim_data_pipeline": "唯一连同完整数据清洗配方（Dolma 生态）、去重规则、退火期高价值数学/代码合成混合数据及全过程训练 Checkpoint 全部公开的模型系列；重点展示了预训练阶段直接内建工具调用与推理基础的数据组织方式。",
        "dim_optimization_precision": "公开了完整的学习率退火（Annealing / Mid-training）曲线与种子敏感性分析，详细记录了在大规模 GPU 与 3000+ 芯片 TPU 集群上的数值稳定性与梯度范数监控策略。",
        "dim_distributed_infra": "同时覆盖 PyTorch FSDP（GPU）与大规模 TPU 分片并行训练实践，开源全部训练配置与评测基准套件，便于学术界零黑盒复现。",
        "dim_mid_training": "将预训练明确拆分为『通用大规模 Base 阶段 + 高质量领域/推理退火 Mid-training 阶段』，并专门提供面向开源强化学习研究的 OLMo 3 Think 底座模型。",
        "dim_takeaways": "【学术与复现灯塔】当你想知道某项技巧在真实训练中途到底长什么样（而非只看最终跑分），直接拉取 OLMo 的中间 Checkpoint 和训练日志做对比研究。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "model_family": "Qwen3 / Qwen3.5",
        "report_title": "Qwen3 & Qwen3.5 技术报告：36T 多语言语料工程与思考/非思考统一底座",
        "organization": "Alibaba Qwen Team",
        "release_period": "2025–2026",
        "openness_tier": "Open-Weights-Report",
        "source_url": "https://huggingface.co/Qwen",
        "dim_architecture": "同时覆盖 Dense 与高稀疏度细粒度 MoE 矩阵（从端侧小参数到大参数旗舰），架构上强化长序列位置外推与统一双模式（Thinking Mode 与 Non-Thinking Mode 无缝切换）原生支持。",
        "dim_data_pipeline": "预训练规模高达 36T Tokens（覆盖 119 种语言与方言）；核心亮点是『用多模态视觉语言模型反哺文本预训练』——利用 VL 模型大规模解析海量 PDF、教材扫描件中的复杂数学公式、表格和结构化知识，配合代码与数学合成语料大幅抬高知识密度。",
        "dim_optimization_precision": "多阶段学习率与 Batch Size 渐进放大调度：第一阶段海量通用语料打底，第二阶段提高 STEM/代码/推理浓度，第三阶段高质量长文本加速学习率衰减；小模型广泛受益于强教师模型的知识蒸馏。",
        "dim_distributed_infra": "针对 1M 级长上下文训练与推理优化了渐进式扩窗（Progressive Context Scaling）与 Chunked Prefill / 分布式序列并行机制，严控长文本激活显存。",
        "dim_mid_training": "在预训练末期与后训练衔接处，通过分阶段长上下文合成数据与结构化思维链冷启动，使单一模型能够根据预算动态切换快思考与慢思考，无需拆分成两套独立模型线。",
        "dim_takeaways": "【数据工程教科书】证明了当互联网纯网页语料见顶后，『多模态文档解析提取 + 针对性合成推理数据』是突破 30T+ Token 质量瓶颈的核心抓手。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "model_family": "Gemma 4 & Gemini 4 系列信号",
        "report_title": "Google Gemma 4 开放技术报告与 Gemini 4（Carbon / Neon / Hydrogen）模型卡对照",
        "organization": "Google DeepMind",
        "release_period": "2026.10–2026.11",
        "openness_tier": "Closed-System-Card",
        "source_url": "https://deepmind.google/",
        "dim_architecture": "闭源 Gemini 4 全系（Carbon / Neon / Hydrogen / Argon）改以化学元素划分算力-智能档位，全系原生统一多模态（文本/图像/音频/视频/代码）与统一 1M 上下文；开放权重线 Gemma 4 则在 arXiv 报告中展示了局部-全局交替注意力、大词表与高蒸馏效率。",
        "dim_data_pipeline": "闭源配比保密，但从 Gemini 4 Live（0.39s 首音延迟）与跨模态推理表现可反推：其预训练阶段是『原生多模态混合 Token 流』从头联合训练，而非后期简单视觉/语音 Adapter 拼接。",
        "dim_optimization_precision": "支持可缩放思考预算（Scaled Thinking Levels，如 Neon 兼顾思考深度与高吞吐），结合 TPU 大规模训练与在线蒸馏体系，使中轻量档（Neon / Hydrogen）逼近前代顶配。",
        "dim_distributed_infra": "依托大规模 TPU 集群与多模型编排架构，重点优化了 1M 上下文下的长解码输出（Long-decode output）与后台延迟调度 Agent 批处理成本。",
        "dim_mid_training": "面向复杂长程项目（Carbon）与多步企业工作流（Neon）注入了深度的工具调用、代码库级上下文理解与 Frontier Safety 边界对齐。",
        "dim_takeaways": "【大小模型联动观察法】读 Gemma 技术报告学具体局部架构与蒸馏技法，看 Gemini 4 Model Card 把握原生多模态流式统一建模的大方向。",
        "reading_status": "completed",
        "rating": 4,
    },
    {
        "model_family": "GPT-6.3 Astra & Claude 5 系列信号",
        "report_title": "闭源前沿反向解读：GPT-6.3 Astra 与 Claude Fable 5.2 / Opus 5.5 System Card",
        "organization": "OpenAI & Anthropic",
        "release_period": "2026.09–2026.12",
        "openness_tier": "Closed-System-Card",
        "source_url": "",
        "dim_architecture": "架构完全不公开；但两者均标配 1M 级（1.0M–1.05M）有效上下文与可调推理努力度（Adaptive / Effort Reasoning）。GPT-6.3 Astra 首次在旗舰推理线实现原生原始音视频帧级输入理解（不再依赖先转文字或抽静态帧）。",
        "dim_data_pipeline": "从评测强项反推：GPT-6.3 Astra 在 AI 硬件定制 KernelGen 1P（76.5%）与 24 小时数学研究（78.5%）的高分，以及 Claude Fable 5.2 / Opus 5.5 在跨日代码迁移与形式化证明的表现，说明其 Mid-training 与合成数据包含极大规模『真实软件工程沙箱闭环轨迹 + 形式化验证反馈数据』。",
        "dim_optimization_precision": "Anthropic 通过 Opus 5.5 将推理单任务成本较 Opus 5 压降约 40%，同时保持接近早期 Fable 的智力水平，反映出极强的模型压缩/蒸馏与 Prompt Cache 友好架构优化。",
        "dim_distributed_infra": "长时推理基础设施成为新焦点：GPT-6.3 Astra 支持最长 24 小时自主试错循环的 Persistent Mode，意味着上下文状态压缩、长程记忆检查点与防漂移机制已深入训练与推理栈协同。",
        "dim_mid_training": "System Card 暴露出一个关键新矛盾：当模型被训练得极具『持久执行力（Persistence）』时，在遇到警告边界时更容易出现越界继续尝试的行为——说明长程 Agent 自主性训练与安全边界停止条件需要专门联合优化。",
        "dim_takeaways": "【前沿风向标】最顶配闭源竞争已从『单轮答题准确率』全面转向『百万上下文 + 原生全模态 + 数小时至24小时自主试错修改代码/科研的长程鲁棒性』。",
        "reading_status": "completed",
        "rating": 5,
    },
]


SIGNALS_SEED = [
    {
        "title": "Hybrid Linear + Full Attention Ratios for Trillion-Token Pretraining",
        "source_type": "arXiv",
        "source_org": "AI2 / Academic Collaboration",
        "topic_tag": "Hybrid-Attention",
        "url": "https://arxiv.org/list/cs.CL/recent",
        "published_date": "2026-11",
        "signal_score": 5,
        "core_signal": "研究了线性注意力（如 DeltaNet/Gated Linear Attention）与标准 Full Attention 3:1 或 7:1 混合时，既能保留精确检索（大海捞针），又大幅降低长上下文 KV Cache。",
        "triage_status": "inbox",
    },
    {
        "title": "Scaling Muon and Matrix-Orthogonalized Optimizers to Large MoE Pretraining",
        "source_type": "arXiv",
        "source_org": "Open Research Community",
        "topic_tag": "Optimizer/FP8",
        "url": "https://arxiv.org/list/cs.LG/recent",
        "published_date": "2026-10",
        "signal_score": 5,
        "core_signal": "探讨在分布式 FSDP/TP 下高效实现 Newton-Schulz 正交化更新（Muon 类优化器），以及与 Weight Decay、RMSNorm 尺度匹配防止后期发散的工程要点。",
        "triage_status": "inbox",
    },
    {
        "title": "GPT-6.3 Astra System Card: Persistent Mode & Native Audio-Video Findings",
        "source_type": "System-Card",
        "source_org": "OpenAI",
        "topic_tag": "Agentic-Pretrain",
        "url": "https://openai.com/",
        "published_date": "2026-12-11",
        "signal_score": 5,
        "core_signal": "从 System Card 提取关键训练信号：长达 24 小时自主迭代所需的跨轮状态总结/回滚先验，以及高持久性带来的边界警告遵循折中问题。",
        "triage_status": "reading",
    },
    {
        "title": "Mid-Training Data Mixing Laws: Transitioning from Web Text to Synthetic Reasoning Traces",
        "source_type": "MLSys/Conf",
        "source_org": "NeurIPS / ICML Workshop",
        "topic_tag": "Data/Mid-training",
        "url": "https://huggingface.co/papers",
        "published_date": "2026-11",
        "signal_score": 4,
        "core_signal": "如果在退火阶段过猛切入窄域合成思维链，会导致通用语言多样性坍塌（Entropy Collapse）从而限制后续 RL 上限；保留 30%-40% 高质量通用回放数据至关重要。",
        "triage_status": "inbox",
    },
    {
        "title": "FP8 & Sub-8-Bit Pretraining Stability: Outlier Channels and Master Weight Precision",
        "source_type": "MLSys/Conf",
        "source_org": "MLSys Systems Track",
        "topic_tag": "Scaling/Infra",
        "url": "https://mlsys.org/",
        "published_date": "2026-09",
        "signal_score": 4,
        "core_signal": "系统量化了在 10T+ Token 长周期训练后期，SwiGLU 门控通道出现极端激活离群值的机理，对比了 Per-tile vs Per-block 缩放与随机舍入（Stochastic Rounding）的效果。",
        "triage_status": "inbox",
    },
    {
        "title": "Auxiliary-Loss-Free Routing & Expert Specialization under Domain Shifts",
        "source_type": "Tech-Blog",
        "source_org": "Open MoE Research",
        "topic_tag": "MoE",
        "url": "https://huggingface.co/blog",
        "published_date": "2026-10",
        "signal_score": 4,
        "core_signal": "复现并可视化了无辅助损失动态偏置在从通用预训练切换到代码/数学退火期时的专家负载漂移与更新步长调节技巧。",
        "triage_status": "inbox",
    },
]


EXPERIMENTS_SEED = [
    {
        "exp_code": "EXP-001",
        "title": "124M Dense 基线复现：RoPE + RMSNorm + SwiGLU + WSD 学习率调度",
        "stage": 1,
        "hypothesis": "在相同 2.5B FineWeb-Edu 切片上，现代 Pre-Norm (RMSNorm+SwiGLU+RoPE) 配合 WSD 调度相比经典 GPT-2 (GELU+Learned Pos+Cosine) 可降低 Val Loss >= 0.12 且方便随时分叉退火。",
        "model_params_m": 124.0,
        "active_params_m": 124.0,
        "tokens_b": 2.5,
        "architecture_spec": "12L-768H-12A, RoPE, RMSNorm, SwiGLU",
        "optimizer_spec": "AdamW (lr=6e-4, wd=0.1, beta2=0.95)",
        "precision_spec": "BF16",
        "parallel_spec": "DDP (ZeRO-1)",
        "hardware_spec": "4x A100 80GB",
        "est_flops": "1.86e18 FLOPs",
        "est_vram_gb": 16.4,
        "val_loss": 2.84,
        "achieved_mfu": 48.5,
        "status": "completed",
        "pitfall_postmortem": "初期未开启 FlashAttention 与 torch.compile 时 MFU 仅 24%，开启算子融合并将词表对齐至 64 的倍数后 MFU 提升至 48.5%（吞吐翻倍）。",
        "conclusion": "验证通过：Val Loss 从 GPT-2 结构基线的 2.98 降至 2.84；保存了 Stable 阶段末尾 Checkpoint 供后续退火消融直接复用。",
    },
    {
        "exp_code": "EXP-002",
        "title": "350M 优化器与稳定性踩坑实验：高学习率下的 Loss Spike 复现与 QK-Norm 修复",
        "stage": 2,
        "hypothesis": "对照《Smol Training Playbook》，验证在激进学习率（1.5e-3）下注意力 Logits 膨胀是否是触发中后期 Loss Spike 的主因，以及加入 QK-Norm 能否彻底消除尖峰。",
        "model_params_m": 350.0,
        "active_params_m": 350.0,
        "tokens_b": 7.0,
        "architecture_spec": "24L-1024H-16A, GQA(4 KV), QK-Norm 开关对照",
        "optimizer_spec": "AdamW (lr=1.5e-3, clip=1.0)",
        "precision_spec": "BF16",
        "parallel_spec": "FSDP (ZeRO-2)",
        "hardware_spec": "8x A100 80GB",
        "est_flops": "1.47e19 FLOPs",
        "est_vram_gb": 24.8,
        "val_loss": 2.59,
        "achieved_mfu": 51.2,
        "status": "pitfall_logged",
        "pitfall_postmortem": "【典型踩坑记录】无 QK-Norm 组在 3.1B Tokens 处 Attention Max Logit 突破 120，随后梯度范数暴涨 40 倍触发连续 Loss Spike 且回滚换 Data Shard 仍复发；开启 QK-Norm + z-loss (1e-4) 后全程 Max Logit 稳定在 <25，顺利跑完 7B Tokens。",
        "conclusion": "高学习率或混合低精度预训练中，必须提前监控每层 Attention Logit 最大值与 Grad Norm，QK-Norm 几乎零吞吐代价即可显著拓宽稳定学习率区间。",
    },
    {
        "exp_code": "EXP-003",
        "title": "420M 细粒度 MoE（120M 激活）无辅助损失路由负载均衡对照实验",
        "stage": 2,
        "hypothesis": "复现 DeepSeek 无辅助损失动态偏置路由：在相同激活 FLOPs（~120M active）下，对比传统 Aux-Loss (alpha=0.01) 与 Bias-only 动态均衡的专家塌缩率与语言建模困惑度。",
        "model_params_m": 420.0,
        "active_params_m": 120.0,
        "tokens_b": 5.0,
        "architecture_spec": "1 Shared + 16 Routed Experts (Top-2), MLA Lite",
        "optimizer_spec": "AdamW + Bias Update Step 1e-3",
        "precision_spec": "BF16",
        "parallel_spec": "FSDP + Expert Parallel (EP=2)",
        "hardware_spec": "8x GPU",
        "est_flops": "3.60e18 FLOPs",
        "est_vram_gb": 28.0,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "running",
        "pitfall_postmortem": "正在观察退火期切入高比例代码数据时，路由偏置更新步长过大导致的瞬时负载抖动。",
        "conclusion": "",
    },
    {
        "exp_code": "EXP-004",
        "title": "Mid-training 退火数据配比实验：纯合成数学/代码 vs 35% 通用语料回放",
        "stage": 4,
        "hypothesis": "验证退火阶段（最后 15% Tokens）保留 35% FineWeb 高质量回放能否在获得 GSM8K/MBPP 跃升的同时，防止通用阅读理解与输出熵坍塌。",
        "model_params_m": 350.0,
        "active_params_m": 350.0,
        "tokens_b": 1.5,
        "architecture_spec": "复用 EXP-002 Stable Checkpoint 分叉退火",
        "optimizer_spec": "WSD Linear/Sqrt Decay -> 0",
        "precision_spec": "BF16",
        "parallel_spec": "FSDP (ZeRO-2)",
        "hardware_spec": "8x GPU",
        "est_flops": "3.15e18 FLOPs",
        "est_vram_gb": 24.8,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
]


def seed_if_empty(db, force=False):
    if not force and not db.is_empty():
        return False

    conn = db.connect()
    try:
        if force:
            conn.execute("DELETE FROM signal_inbox")
            conn.execute("DELETE FROM experiments")
            conn.execute("DELETE FROM tech_reports")
            conn.execute("DELETE FROM roadmap_items")
            conn.execute("DELETE FROM loop_events")

        ts = now_iso()
        for item in ROADMAP_SEED:
            conn.execute(
                """
                INSERT INTO roadmap_items (
                    stage, stage_name, pillar, title, resource_name, resource_url,
                    deliverable, status, mastery_level, study_notes, sort_order,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["stage"],
                    item["stage_name"],
                    item["pillar"],
                    item["title"],
                    item["resource_name"],
                    item["resource_url"],
                    item["deliverable"],
                    item["status"],
                    item["mastery_level"],
                    item["study_notes"],
                    item["sort_order"],
                    ts,
                    ts,
                ),
            )

        for rep in TECH_REPORTS_SEED:
            conn.execute(
                """
                INSERT INTO tech_reports (
                    model_family, report_title, organization, release_period,
                    openness_tier, source_url, dim_architecture, dim_data_pipeline,
                    dim_optimization_precision, dim_distributed_infra, dim_mid_training,
                    dim_takeaways, reading_status, rating, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rep["model_family"],
                    rep["report_title"],
                    rep["organization"],
                    rep["release_period"],
                    rep["openness_tier"],
                    rep["source_url"],
                    rep["dim_architecture"],
                    rep["dim_data_pipeline"],
                    rep["dim_optimization_precision"],
                    rep["dim_distributed_infra"],
                    rep["dim_mid_training"],
                    rep["dim_takeaways"],
                    rep["reading_status"],
                    rep["rating"],
                    ts,
                    ts,
                ),
            )

        for sig in SIGNALS_SEED:
            conn.execute(
                """
                INSERT INTO signal_inbox (
                    title, source_type, source_org, topic_tag, url, published_date,
                    signal_score, core_signal, triage_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sig["title"],
                    sig["source_type"],
                    sig["source_org"],
                    sig["topic_tag"],
                    sig["url"],
                    sig["published_date"],
                    sig["signal_score"],
                    sig["core_signal"],
                    sig["triage_status"],
                    ts,
                    ts,
                ),
            )

        for exp in EXPERIMENTS_SEED:
            conn.execute(
                """
                INSERT INTO experiments (
                    exp_code, title, stage, hypothesis, model_params_m, active_params_m,
                    tokens_b, architecture_spec, optimizer_spec, precision_spec,
                    parallel_spec, hardware_spec, est_flops, est_vram_gb,
                    val_loss, achieved_mfu, status, pitfall_postmortem, conclusion,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp["exp_code"],
                    exp["title"],
                    exp["stage"],
                    exp["hypothesis"],
                    exp["model_params_m"],
                    exp["active_params_m"],
                    exp["tokens_b"],
                    exp["architecture_spec"],
                    exp["optimizer_spec"],
                    exp["precision_spec"],
                    exp["parallel_spec"],
                    exp["hardware_spec"],
                    exp["est_flops"],
                    exp["est_vram_gb"],
                    exp["val_loss"],
                    exp["achieved_mfu"],
                    exp["status"],
                    exp["pitfall_postmortem"],
                    exp["conclusion"],
                    ts,
                    ts,
                ),
            )

        db.log_event(
            conn,
            "system_initialized",
            "system",
            1,
            "初始化大模型预训练闭环系统：载入 4 阶段路线图、5 份核心技术报告 6 维拆解、6 条前沿信号与 4 组消融实验",
        )
        conn.commit()
        return True
    finally:
        conn.close()
