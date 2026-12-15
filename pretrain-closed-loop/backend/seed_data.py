# -*- coding: utf-8 -*-
"""
Authoritative Full-Stack LLM Seed Data across 3 Complete Lifecycle Tracks:
  Track 1 (pretrain)   : 预训练与 Mid-training
  Track 2 (posttrain)  : 后训练与强化学习 (SFT -> DPO -> GRPO RLVR -> Agentic RL & 蒸馏)
  Track 3 (eval_infer) : 补齐拼图 —— 科学评测防污染、高效推理系统 (vLLM/KV量化) 与 Agent 沙箱安全
"""

import json
import os
from backend.db import BASE_DIR, DEFAULT_DB_PATH, now_iso


# =====================================================================
# Track 1: Pre-training & Mid-training (预训练闭环)
# =====================================================================
PRETRAIN_ROADMAP = [
    {
        "track": "pretrain",
        "stage": 1,
        "stage_name": "预训练 · 阶段 1：理论与极简代码打底",
        "pillar": "Optimization",
        "title": "【单卡破冰 · 第1周】在单张 H20/P800 上用梯度累积 + BF16 跑通 30M 模型完整预训练",
        "resource_name": "本仓库 starter-kit/pretrain.py + TinyStories / FineWeb-Edu",
        "resource_url": "https://github.com/karpathy/nanoGPT",
        "deliverable": "显存控制在 4GB 内，15-25 分钟跑完 300M Tokens，记录第一条真实 Val Loss 曲线并手算实测 MFU",
        "status": "in_progress",
        "mastery_level": 1,
        "study_notes": "单卡核心技巧：开启 FlashAttention + BF16 混合精度，用 Gradient Accumulation 等效模拟多卡大 Global Batch。",
        "sort_order": 0,
    },
    {
        "track": "pretrain",
        "stage": 1,
        "stage_name": "预训练 · 阶段 1：理论与极简代码打底",
        "pillar": "Architecture",
        "title": "手写 BPE Tokenizer 与现代 Transformer 核心组件（RoPE / RMSNorm / SwiGLU / GQA）",
        "resource_name": "Stanford CS336 Assignments 1-2 & starter-kit/prepare_data.py",
        "resource_url": "https://stanford-cs336.github.io/",
        "deliverable": "不依赖 HuggingFace 封装，独立实现字节级 BPE 与 Pre-Norm Transformer 前向/反向并对齐数值精度",
        "status": "in_progress",
        "mastery_level": 1,
        "study_notes": "重点理清词表大小（32k vs 128k+）对压缩率、多语言效率及 Embedding 显存开销的权衡。",
        "sort_order": 1,
    },
    {
        "track": "pretrain",
        "stage": 1,
        "stage_name": "预训练 · 阶段 1：理论与极简代码打底",
        "pillar": "Optimization",
        "title": "精确推导预训练显存账本、训练 FLOPs（6ND）与 MFU（Model FLOPs Utilization）",
        "resource_name": "Stanford CS336 + Karpathy llm.c",
        "resource_url": "https://github.com/karpathy/llm.c",
        "deliverable": "建立参数权重、梯度、AdamW 优化器状态与激活值显存核算表，跑通 124M 模型训练循环",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "BF16 混合精度下静态显存约 16 Bytes/Param（权重2 + 梯度2 + FP32主权重4 + Adam m/v 8）。",
        "sort_order": 2,
    },
    {
        "track": "pretrain",
        "stage": 1,
        "stage_name": "预训练 · 阶段 1：理论与极简代码打底",
        "pillar": "Infra",
        "title": "走读工业级预训练代码骨架：torchtitan 与 OLMo 训练循环拆解",
        "resource_name": "PyTorch torchtitan & AI2 OLMo GitHub",
        "resource_url": "https://github.com/pytorch/torchtitan",
        "deliverable": "绘制从 DataLoader Checkpoint 恢复、梯度裁剪到异步指标记录的完整工程流程图",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 3,
    },
    {
        "track": "pretrain",
        "stage": 2,
        "stage_name": "预训练 · 阶段 2：数据工程与炼丹消融直觉",
        "pillar": "Data",
        "title": "掌握万亿级网页语料清洗管线：URL过滤、文本提取、MinHash 去重与质量分类器",
        "resource_name": "Hugging Face FineWeb & FineWeb-Edu 技术报告",
        "resource_url": "https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1",
        "deliverable": "使用小规模 CommonCrawl 切片复现启发式过滤 + 教育质量打分筛选对比实验",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
    {
        "track": "pretrain",
        "stage": 2,
        "stage_name": "预训练 · 阶段 2：数据工程与炼丹消融直觉",
        "pillar": "Optimization",
        "title": "精读《The Smol Training Playbook》：Loss Spike 诊断、WSD 调度与小规模消融陷阱",
        "resource_name": "Hugging Face - The Smol Training Playbook",
        "resource_url": "https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook",
        "deliverable": "整理『小模型消融结论在放大时失效的 5 种典型场景』及 QK-Norm / Z-loss 稳定训练清单",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "pretrain",
        "stage": 2,
        "stage_name": "预训练 · 阶段 2：数据工程与炼丹消融直觉",
        "pillar": "Optimization",
        "title": "完成优化器与架构微型消融实验：AdamW vs Muon、Dense vs 细粒度 MoE",
        "resource_name": "Muon Optimizer Papers & starter-kit/pretrain.py --optimizer muon",
        "resource_url": "https://arxiv.org/",
        "deliverable": "在 60M-85M 规模完成相同 Token 预算下的收敛速度、最终 Val Loss 与吞吐对比报告",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 3,
    },
    {
        "track": "pretrain",
        "stage": 3,
        "stage_name": "预训练 · 阶段 3：超大规模分布式并行系统",
        "pillar": "Infra",
        "title": "吃透 5D 并行机制：DP(ZeRO/FSDP) + TP + PP + CP(长序列) + EP(专家并行)",
        "resource_name": "Hugging Face - The Ultra-Scale Playbook",
        "resource_url": "https://huggingface.co/spaces/nanotron/ultrascale-playbook",
        "deliverable": "根据节点内 NVLink 带宽与跨节点 IB/RoCE 带宽，能独立推算给定模型规模的最优并行切分方案",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
    {
        "track": "pretrain",
        "stage": 3,
        "stage_name": "预训练 · 阶段 3：超大规模分布式并行系统",
        "pillar": "Infra",
        "title": "吃透多卡集合通信内核：五大原语字节量手推、Ring vs Tree、NVLink/RDMA 拓扑、计算通信重叠与 NCCL 死锁排障",
        "resource_name": "NVIDIA NCCL Docs + PyTorch DDP Bucketing / FSDP Prefetch & starter-kit/dist_parallel_lab.py",
        "resource_url": "https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html",
        "deliverable": "独立手推 All-Reduce=RS+AG 与 FSDP 1.5x 通信量公式，读懂 nvidia-smi topo -m，跑通梯度分桶重叠模拟并掌握 NCCL 慢卡/死锁三板斧",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "pretrain",
        "stage": 3,
        "stage_name": "预训练 · 阶段 3：超大规模分布式并行系统",
        "pillar": "Infra",
        "title": "深入 FP8 混合精度训练与通信计算重叠（H20 Hopper FP8 / 细粒度 Block Quantization）",
        "resource_name": "DeepSeek-V3 / V4 Technical Reports & TransformerEngine",
        "resource_url": "https://github.com/deepseek-ai",
        "deliverable": "梳理哪些算子（Embedding、Output Head、Norm、MoE Gating）必须保持高精度以防数值发散",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 3,
    },
    {
        "track": "pretrain",
        "stage": 4,
        "stage_name": "预训练 · 阶段 4：Mid-training 与前沿闭环沉淀",
        "pillar": "Mid-training",
        "title": "研究 Mid-training（退火/中期训练）范式：长上下文渐进扩窗与『Pre-training for RL』打底",
        "resource_name": "OLMo 3 + Qwen3 + DeepSeek-V4 Mid-training 章节",
        "resource_url": "https://allenai.org/olmo",
        "deliverable": "总结如何在预训练末期保留输出高熵探索能力并注入合成推理先验，为后训练 GRPO 铺路",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
]


# =====================================================================
# Track 2: Post-training & RL (后训练与强化学习闭环)
# =====================================================================
POSTTRAIN_ROADMAP = [
    {
        "track": "posttrain",
        "stage": 1,
        "stage_name": "后训练 · 阶段 1：SFT 指令微调与长思维链冷启动",
        "pillar": "Alignment & SFT",
        "title": "掌握现代 SFT 核心细节：Chat Template、Assistant Loss Masking、Sequence Packing 与熵坍塌控制",
        "resource_name": "RLHF Book (Nathan Lambert) + AI2 TÜLU 3 SFT 章节",
        "resource_url": "https://rlhfbook.com/",
        "deliverable": "在单张 H20/P800 上跑通 Qwen3/OLMo SFT，验证不对 Prompt 算 Loss 与防过拟合 Early Stopping 策略",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "现代 SFT 铁律：少而极精，若 SFT 训得过久把策略熵压死，后续做 GRPO 强化学习将难以探索出新解题路径。",
        "sort_order": 1,
    },
    {
        "track": "posttrain",
        "stage": 1,
        "stage_name": "后训练 · 阶段 1：SFT 指令微调与长思维链冷启动",
        "pillar": "Data",
        "title": "拒绝采样（Rejection Sampling）与长思维链（Long-CoT）冷启动轨迹合成",
        "resource_name": "DeepSeek-R1 Cold-Start Data & Smol Training Playbook (Post-training)",
        "resource_url": "https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook",
        "deliverable": "构造数千条带 `<think>...</think>` 规范反思结构的冷启动数据，对比直接 RL 与冷启动后 RL 的可读性差异",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "posttrain",
        "stage": 2,
        "stage_name": "后训练 · 阶段 2：DPO / 在线偏好对齐与防坍塌",
        "pillar": "Alignment & SFT",
        "title": "吃透 DPO / SimPO 数学推导与 On-Policy 自采样偏好对构建（解决离线分布偏移）",
        "resource_name": "DPO 原论文 + TÜLU 3 Preference Tuning + HuggingFace TRL",
        "resource_url": "https://github.com/huggingface/trl",
        "deliverable": "对比离线开源偏好集 vs 模型自采样 Chosen/Rejected 对的胜率，并监控 Chosen 对数概率防止同时下降",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
    {
        "track": "posttrain",
        "stage": 3,
        "stage_name": "后训练 · 阶段 3：可验证奖励强化学习 (GRPO / DAPO / verl)",
        "pillar": "RLVR & Agentic",
        "title": "【核心皇冠技能】从零手写纯 PyTorch GRPO：组采样 Rollout、规则奖励、无 Critic 组内归一化优势与 KL 惩罚",
        "resource_name": "DeepSeekMath + DeepSeek-R1 + 本仓库 starter-kit/posttrain_grpo.py",
        "resource_url": "https://github.com/deepseek-ai/DeepSeek-R1",
        "deliverable": "单卡跑通 starter-kit/posttrain_grpo.py，亲眼观察数学/逻辑规则奖励从 0.2 爬升至 0.85+ 及输出长度自适应增长",
        "status": "in_progress",
        "mastery_level": 1,
        "study_notes": "H20 4.0 TB/s 超高显存带宽非常适合做 GRPO 的大批量自回归 Rollout 采样！",
        "sort_order": 1,
    },
    {
        "track": "posttrain",
        "stage": 3,
        "stage_name": "后训练 · 阶段 3：可验证奖励强化学习 (GRPO / DAPO / verl)",
        "pillar": "RLVR & Agentic",
        "title": "攻克 RLVR 四大翻车陷阱：精读《DAPO》掌握 Clip-Higher、动态采样过滤、Token-level Loss 与超长软惩罚",
        "resource_name": "DAPO Technical Report & verl 官方复现配方",
        "resource_url": "https://github.com/volcengine/verl",
        "deliverable": "掌握当一组 G 个回答全对或全错（std=0 梯度归零）以及策略熵过快掉零导致停止探索时的标准修复方案",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "posttrain",
        "stage": 3,
        "stage_name": "后训练 · 阶段 3：可验证奖励强化学习 (GRPO / DAPO / verl)",
        "pillar": "Infra",
        "title": "掌握工业级 RL 训推解耦框架：verl / OpenRLHF（vLLM/SGLang 异步生成 + FSDP 权重热同步）",
        "resource_name": "verl (Volcano Engine RL) & OpenRLHF 文档源码",
        "resource_url": "https://github.com/volcengine/verl",
        "deliverable": "在单张 96GB H20 上配置 vLLM 显存占比（如 gpu_memory_utilization=0.45）跑通 Qwen3-4B/8B GSM8K GRPO",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 3,
    },
    {
        "track": "posttrain",
        "stage": 4,
        "stage_name": "后训练 · 阶段 4：多步沙箱 Agentic RL 与在线策略蒸馏",
        "pillar": "RLVR & Agentic",
        "title": "多轮环境交互 Agentic RL 与在线策略蒸馏（On-Policy Distillation：小模型吸收旗舰推理力）",
        "resource_name": "Qwen3 Post-training / DeepSeek-V4 On-Policy Distillation / SWE-RL",
        "resource_url": "https://huggingface.co/Qwen",
        "deliverable": "设计一个带 Python 单元测试执行反馈的两轮『生成代码 -> 看报错 -> 修复』微缩 Agent RL 或在线蒸馏闭环",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
]


# =====================================================================
# Track 3: Missing Pieces — Evaluation, Inference Systems, Sandbox & Safety
# =====================================================================
EVAL_INFER_ROADMAP = [
    {
        "track": "eval_infer",
        "stage": 1,
        "stage_name": "评测与系统 · 阶段 1：科学评测基准构建与训练集去污染",
        "pillar": "Eval & Flywheel",
        "title": "构建防自欺评测标尺：Base评测(BPB/RULER大海捞针) vs 推理Agent评测(Pass@k / LiveCodeBench / SWE-bench) 与去污染",
        "resource_name": "EleutherAI lm-evaluation-harness & LiveCodeBench",
        "resource_url": "https://github.com/EleutherAI/lm-evaluation-harness",
        "deliverable": "实现 N-gram + MinHash 训练集去污染检查脚本，能区分真实泛化涨分与测试集泄漏刷榜",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "没有可信评测和去污染，一切预训练消融与后训练调参都是在噪声里猜硬币。",
        "sort_order": 1,
    },
    {
        "track": "eval_infer",
        "stage": 2,
        "stage_name": "评测与系统 · 阶段 2：高效推理引擎 (vLLM/SGLang/KV压缩/量化)",
        "pillar": "Inference & Serving",
        "title": "吃透现代推理引擎内核：PagedAttention、RadixAttention Prefix Cache 与 Continuous Batching",
        "resource_name": "vLLM & SGLang 架构论文与源码",
        "resource_url": "https://github.com/vllm-project/vllm",
        "deliverable": "在 H20 上实测开启 Prefix Caching 前后，GRPO 同一 Prompt 采样 G=16 条轨迹的吞吐提升倍数",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "GRPO 对同一道题并发生成 8-16 条回答，共享同一个长 Prompt 前缀，Prefix Caching 直接省掉重复 Prefill！",
        "sort_order": 1,
    },
    {
        "track": "eval_infer",
        "stage": 2,
        "stage_name": "评测与系统 · 阶段 2：高效推理引擎 (vLLM/SGLang/KV压缩/量化)",
        "pillar": "Inference & Serving",
        "title": "掌握模型量化与投机解码：FP8 / AWQ / GPTQ 权重量化、KV Cache 量化与 MTP 投机采样",
        "resource_name": "DeepSeek MTP Speculative Decoding & TensorRT-LLM / vLLM FP8",
        "resource_url": "https://github.com/sgl-project/sglang",
        "deliverable": "对比 BF16 vs W8A8-FP8 vs W4A16 在数学推理长思维链任务上的精度无损边界（特别注意长 CoT 对量化的敏感性）",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "eval_infer",
        "stage": 3,
        "stage_name": "评测与系统 · 阶段 3：代码/工具可验证沙箱与数据回流飞轮",
        "pillar": "Eval & Flywheel",
        "title": "搭建安全隔离的代码执行沙箱（Verifier Harness）与失败案例（Badcase）合成回流飞轮",
        "resource_name": "SandboxFusion / Docker Code Judge & MCP Tool Protocol",
        "resource_url": "https://github.com/bytedance/SandboxFusion",
        "deliverable": "实现高并发带超时与内存限制的 Python 判题器，为 RLVR 提供毫秒级无副作用的 0/1 奖励返回",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
    {
        "track": "eval_infer",
        "stage": 4,
        "stage_name": "评测与系统 · 阶段 4：安全对齐、红队防注入与可解释性",
        "pillar": "Safety & Interp",
        "title": "长程 Agent 安全边界控制、防间接提示词注入（Indirect Prompt Injection）与 SAE 可解释性入门",
        "resource_name": "Anthropic / OpenAI System Cards & Gemma Scope (Sparse Autoencoders)",
        "resource_url": "https://www.anthropic.com/research",
        "deliverable": "理解指令层级（Instruction Hierarchy）对齐训练，解决高自主性 Agent 忽略外部网页恶意注入与越界操作问题",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
]


# =====================================================================
# 6-Dimension Technical Reports (Pretrain + Posttrain + Eval/Inference)
# =====================================================================
PRETRAIN_REPORTS = [
    {
        "track": "pretrain",
        "model_family": "DeepSeek-V3 → V4 (预训练)",
        "report_title": "DeepSeek-V3 / V4 预训练体系：极致软硬协同 MoE 与稀疏压缩长上下文",
        "organization": "DeepSeek",
        "release_period": "2025–2026",
        "openness_tier": "Open-Weights-Report",
        "source_url": "https://github.com/deepseek-ai",
        "dim_architecture": "1) V3 奠定 MLA（多头潜在注意力）+ 细粒度共享专家 DeepSeekMoE + Multi-Token Prediction (MTP)；\n2) V4 引入混合压缩稀疏注意力（CSA + HCA），将 1M 长上下文 KV Cache 压降至前代约 10%，并加入流形约束超连接（mHC）。",
        "dim_data_pipeline": "预训练规模从 14.8T 扩展至 32–33T Tokens；大幅提高超长结构化文档、科研/代码库与多步 Agent 执行轨迹占比。",
        "dim_optimization_precision": "原生大规模 FP8 混合精度训练标杆（细粒度 Tile/Block 缩放）；采用无辅助损失负载均衡动态偏置更新，避免损害主损失。",
        "dim_distributed_infra": "计算与跨节点 All-to-All 通信深度重叠（DualPipe 思想与定制通信 Kernel），在受限互联带宽下维持极高有效吞吐。",
        "dim_mid_training": "分阶段渐进扩窗至 1M Context，并通过多专家教师 On-Policy Distillation 紧密衔接后训练推理阶段。",
        "dim_takeaways": "【预训练必读首选】证明了算法架构必须与显存带宽/通信拓扑联合设计。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "pretrain",
        "model_family": "AI2 OLMo 2 / OLMo 3 (预训练)",
        "report_title": "OLMo 2 & OLMo 3 全开源预训练报告：100% 透明数据、混合注意力与训练动态",
        "organization": "Allen Institute for AI (AI2)",
        "release_period": "2025–2026",
        "openness_tier": "Fully-Open",
        "source_url": "https://allenai.org/olmo",
        "dim_architecture": "采用 QK-Norm / 改进归一化架构彻底压制高频注意力发散；探索 Full Attention 与线性注意力按比例交替堆叠的 Hybrid Attention。",
        "dim_data_pipeline": "唯一连同完整数据清洗配方（Dolma）、退火期高质量合成混合数据及全过程训练 Checkpoint 全部公开的模型系列。",
        "dim_optimization_precision": "公开完整的学习率退火曲线、种子敏感性分析与梯度范数监控策略。",
        "dim_distributed_infra": "同时覆盖 PyTorch FSDP（GPU）与大规模 TPU 分片并行训练实践，零黑盒可复现。",
        "dim_mid_training": "明确拆分为『通用大规模 Base 阶段 + 高质量推理退火 Mid-training 阶段』，直接产出 OLMo 3 Think 底座。",
        "dim_takeaways": "【学术复现灯塔】研究训练中途动态时，直接拉取 OLMo 中间 Checkpoint 与日志做对照。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "pretrain",
        "model_family": "Qwen3 / Qwen3.5 (预训练)",
        "report_title": "Qwen3 & Qwen3.5 预训练报告：36T 多模态反哺语料工程与双模式底座",
        "organization": "Alibaba Qwen Team",
        "release_period": "2025–2026",
        "openness_tier": "Open-Weights-Report",
        "source_url": "https://huggingface.co/Qwen",
        "dim_architecture": "同时覆盖 Dense 与细粒度高稀疏 MoE，原生支持长序列外推与快慢思考统一建模。",
        "dim_data_pipeline": "36T Tokens 覆盖 119 语种；核心突破是用 VL 多模态模型大规模解析海量扫描 PDF/教材中的复杂公式与结构化知识反哺预训练。",
        "dim_optimization_precision": "三阶段课程调度：海量通用打底 -> 抬高 STEM/代码推理浓度 -> 高质量长文本退火衰减。",
        "dim_distributed_infra": "渐进式扩窗至 1M 上下文，结合 Chunked Prefill 与分布式序列并行严控激活显存。",
        "dim_mid_training": "预训练末期注入长上下文合成推理结构，为后训练快慢思考融合打好分布基础。",
        "dim_takeaways": "【数据工程教科书】多模态文档解析 + 合成推理数据是突破纯网页语料天花板的核心。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "pretrain",
        "model_family": "Gemini 4 / GPT-6.3 / Claude 5 信号",
        "report_title": "闭源三巨头 System/Model Card 反向解读：原生全模态与 24h 长程自主底座",
        "organization": "Google / OpenAI / Anthropic",
        "release_period": "2026.09–2026.12",
        "openness_tier": "Closed-System-Card",
        "source_url": "",
        "dim_architecture": "全系标配 1M 级有效上下文与可缩放推理努力度；GPT-6.3 Astra 与 Gemini 4 Live 实现原生原始音视频流式帧级输入理解。",
        "dim_data_pipeline": "从 KernelGen 1P、跨日代码重构与形式化证明高分反推：中后期注入了海量『真实工程沙箱闭环轨迹 + 验证器反馈数据』。",
        "dim_optimization_precision": "Claude Opus 5.5 成本较前代压降 40% 且维持近 Fable 性能，体现极强的在线蒸馏与 Prompt Cache 友好设计。",
        "dim_distributed_infra": "支持长达 24 小时自主试错循环（Persistent Mode），上下文状态压缩与防长程漂移深入训推全栈。",
        "dim_mid_training": "暴露出『高持久执行力（Persistence） vs 警告停止边界遵循』的新对齐张力。",
        "dim_takeaways": "【前沿风向标】竞争焦点已全面转向『百万上下文 + 原生全模态 + 多小时沙箱试错闭环鲁棒性』。",
        "reading_status": "completed",
        "rating": 5,
    },
]

POSTTRAIN_AND_EVAL_REPORTS = [
    {
        "track": "posttrain",
        "model_family": "DeepSeekMath → DeepSeek-R1",
        "report_title": "DeepSeek-R1 & GRPO 后训练体系：去 Critic 可验证强化学习与四阶段推理涌现",
        "organization": "DeepSeek",
        "release_period": "2025–2026",
        "openness_tier": "Open-Weights-Report",
        "source_url": "https://github.com/deepseek-ai/DeepSeek-R1",
        "dim_architecture": "提出并验证 GRPO（Group Relative Policy Optimization）：对同一 Prompt 采样 G 条输出，直接用组内奖励均值/标准差计算相对优势，彻底省掉与策略同等大小的 Critic 价值网络（显存立省近半）。",
        "dim_data_pipeline": "1) R1-Zero 证明纯规则奖励（准确性 + 格式奖励）即可涌现自我反思与长 CoT；\n2) R1 正式版采用数千条精修 Long-CoT 冷启动 -> 推理专项 RL -> 60万推理+20万通用拒绝采样 SFT -> 全场景二轮 RL。",
        "dim_optimization_precision": "严防神经网络 Reward Model 被钻空子（Reward Hacking），在数学/代码/逻辑上坚持客观规则/编译器判分；通过参考模型 Per-token KL 项或动态裁剪保持语言可读性防乱码混杂。",
        "dim_distributed_infra": "Rollout 自回归生成成为主要耗时瓶颈，需结合高吞吐推理引擎批量生成 G 条长思维链（长达 16K-32K Tokens）再切回训练态做策略梯度更新。",
        "dim_mid_training": "证明了『强推理大模型 RL 产出的轨迹蒸馏给小模型（1.5B–14B）』效果远超小模型自己从零硬跑 RL——这也是单卡玩家的黄金捷径！",
        "dim_takeaways": "【后训练必读第一篇】直接用本仓库 `starter-kit/posttrain_grpo.py` 在单张 H20 上跑通组内优势归一化闭环。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "posttrain",
        "model_family": "AI2 TÜLU 3 & OLMo 3-Think",
        "report_title": "TÜLU 3 & OLMo 3 后训练全透明报告：SFT → On-Policy DPO → RLVR 开源标准配方",
        "organization": "Allen Institute for AI (AI2)",
        "release_period": "2025–2026",
        "openness_tier": "Fully-Open",
        "source_url": "https://allenai.org/tulu",
        "dim_architecture": "系统确立现代通用模型三段式后训练标准管线：精调多技能 SFT -> 大规模偏好对齐 DPO -> 针对数学与精确指令遵循的 RLVR 收尾拔高。",
        "dim_data_pipeline": "100% 开源全部后训练混合数据集、启发式去污染工具与合成指令提示词；详细量化了通用对话、代码、数学、安全性与精确格式约束（IF-Eval）的配比折中。",
        "dim_optimization_precision": "给出了极宝贵的超参消融表（SFT 低学习率防遗忘、DPO beta 温度系数与长度归一化、RLVR 小步稳健更新不破坏通用聊天能力）。",
        "dim_distributed_infra": "开源 `open-instruct` 全套脚本，清晰展示如何将异步 vLLM 推理采样器与训练进程结合。",
        "dim_mid_training": "对比了同一基座在有/无 Mid-training 推理退火下接同一套后训练配方的巨大上限差距，把预训练和后训练真正串成了一条线。",
        "dim_takeaways": "【后训练开源百科全书】不知道 SFT/DPO 数据该怎么配、学习率设多少时，直接查 TÜLU 3 的消融表作为基线。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "posttrain",
        "model_family": "DAPO (Open-Source RLVR)",
        "report_title": "DAPO 技术报告：拆解大规模开源强化学习防熵崩与高效采样的四大核心工程技巧",
        "organization": "ByteDance Seed & Tsinghua AIR",
        "release_period": "2025–2026",
        "openness_tier": "Fully-Open",
        "source_url": "https://github.com/volcengine/verl",
        "dim_architecture": "在 GRPO 基础上针对长思维链 RL 训练中后期常见的『策略熵归零停止探索』与『梯度有效样本稀疏』做了四项关键手术级改进。",
        "dim_data_pipeline": "提出 Dynamic Sampling（动态过采样过滤）：当一组 G 个采样全部答对（accuracy=1）或全部答错（accuracy=0）时组内优势全为 0，自动丢弃并补采有区分度的题目，维持每步有效梯度密度。",
        "dim_optimization_precision": "1) Clip-Higher（解耦上下裁剪阈值 $\\epsilon_{\\text{high}} > \\epsilon_{\\text{low}}$），给低概率优质探索词留出涨概率空间，彻底解决熵崩；\n2) Token-level Policy Gradient Loss（按总 Token 而非样本均摊权重，让长推理链得到合理梯度）；\n3) 针对截断超长样本的软惩罚（Overlong Reward Shaping）避免污染正确推理前缀。",
        "dim_distributed_infra": "依托 `verl` 框架公开完整可复现脚本与训练监控曲线（熵曲线、平均回答长度曲线、奖励爬升曲线）。",
        "dim_mid_training": "详细展示了冷启动或 Base 直接起跳时，如何防止回答长度无意义暴涨或退化成刷格式骗分。",
        "dim_takeaways": "【RL 炼丹防翻车指南】自己跑 GRPO 一旦遇到 Reward 卡住不涨或 Entropy 掉到 0，按 DAPO 这四条逐一排查必见效。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "eval_infer",
        "model_family": "vLLM / SGLang & 科学评测体系",
        "report_title": "训推一体必修课：PagedAttention / RadixAttention 推理加速与无污染评测飞轮",
        "organization": "UC Berkeley / LMSYS / Open Eval Community",
        "release_period": "2025–2026",
        "openness_tier": "Fully-Open",
        "source_url": "https://github.com/vllm-project/vllm",
        "dim_architecture": "1) vLLM `PagedAttention` 将 KV Cache 按虚拟内存分页管理，消除显存碎片；\n2) SGLang `RadixAttention` 用基数树自动复用多请求共享前缀（对 GRPO 单题 G 次采样及多轮 Agent 历史复用极度友好）。",
        "dim_data_pipeline": "评测端从容易泄漏刷榜的静态题库（如早期 GSM8K/HumanEval）全面转向动态时间窗基准（LiveCodeBench）、百万上下文合成压力测试（RULER）与真实容器仓库修复（SWE-bench Verified / Terminal-Bench）。",
        "dim_optimization_precision": "推理与采样量化：Hopper H20 原生 FP8 (W8A8 + FP8 KV Cache) 在几乎不损长思维链准确率的前提下，将吞吐与最大并发 Batch 提升近一倍。",
        "dim_distributed_infra": "在单张 96GB H20 上，利用 4.0 TB/s 超高显存带宽 + Prefix Caching，可在几十秒内完成上百条长 CoT 采样，直接决定你每次借卡 3 小时能迭代多少步 RL。",
        "dim_mid_training": "评测坏例（Badcases）通过沙箱验证归类后，自动回流生成针对性 Mid-training / SFT / RL 题目，构成完整数据飞轮。",
        "dim_takeaways": "【补齐大模型全栈闭环的最后两块拼图】不会推理优化就跑不快 RL；不会去污染评测就分不清真突破与假过拟合。",
        "reading_status": "completed",
        "rating": 5,
    },
]


# =====================================================================
# High-Signal Tracking Inbox (Pretrain + Posttrain + Eval/Inference)
# =====================================================================
PRETRAIN_SIGNALS = [
    {
        "track": "pretrain",
        "title": "Hybrid Linear + Full Attention Ratios for Trillion-Token Pretraining",
        "source_type": "arXiv",
        "source_org": "AI2 / Academic Collaboration",
        "topic_tag": "Hybrid-Attention",
        "url": "https://arxiv.org/list/cs.CL/recent",
        "published_date": "2026-11",
        "signal_score": 5,
        "core_signal": "线性注意力与标准 Full Attention 按 3:1 或 7:1 交替混合时，兼顾大海捞针精确检索与极低长上下文 KV Cache。",
        "triage_status": "inbox",
    },
    {
        "track": "pretrain",
        "title": "Scaling Muon and Matrix-Orthogonalized Optimizers to Large MoE Pretraining",
        "source_type": "arXiv",
        "source_org": "Open Research Community",
        "topic_tag": "Optimizer/FP8",
        "url": "https://arxiv.org/list/cs.LG/recent",
        "published_date": "2026-10",
        "signal_score": 5,
        "core_signal": "在分布式环境下高效实现 Newton-Schulz 正交化更新（Muon），以及与 Weight Decay 和 RMSNorm 尺度匹配防发散要点。",
        "triage_status": "inbox",
    },
    {
        "track": "pretrain",
        "title": "Mid-Training Data Mixing Laws: Transitioning from Web Text to Synthetic Reasoning Traces",
        "source_type": "MLSys/Conf",
        "source_org": "NeurIPS / ICML Workshop",
        "topic_tag": "Data/Mid-training",
        "url": "https://huggingface.co/papers",
        "published_date": "2026-11",
        "signal_score": 4,
        "core_signal": "退火阶段若过猛切入窄域合成思维链会导致输出熵坍塌从而限制后续 RL 上限；保留 30%-40% 通用高质量回放至关重要。",
        "triage_status": "inbox",
    },
]

POSTTRAIN_AND_EVAL_SIGNALS = [
    {
        "track": "posttrain",
        "title": "On-Policy Distillation vs Pure RLVR for Sub-10B Reasoning Models",
        "source_type": "Open-Tech-Report",
        "source_org": "Qwen / DeepSeek Research Insights",
        "topic_tag": "RLVR & Distillation",
        "url": "https://huggingface.co/papers",
        "published_date": "2026-11",
        "signal_score": 5,
        "core_signal": "对于 1.5B-8B 规模模型，让学生模型自己采样轨迹并由强教师模型提供在线 Token 级分布监督，算力效率显著高于纯零起点 GRPO。",
        "triage_status": "inbox",
    },
    {
        "track": "posttrain",
        "title": "Unbiased Group Advantage & Length-Bias Mitigation in GRPO (Dr.GRPO / DAPO Variants)",
        "source_type": "arXiv",
        "source_org": "RLVR Community",
        "topic_tag": "GRPO / RLVR",
        "url": "https://arxiv.org/list/cs.LG/recent",
        "published_date": "2026-10",
        "signal_score": 5,
        "core_signal": "标准按样本长度求平均的 GRPO 容易鼓励模型把错误回答写得越来越长以稀释负优势，改用固定分母或 Token-level 归一化可消除长度投机。",
        "triage_status": "inbox",
    },
    {
        "track": "posttrain",
        "title": "GPT-6.3 Astra & Claude Opus 5.5 Multi-Hour Coding Agent Harness Design",
        "source_type": "System-Card",
        "source_org": "OpenAI / Anthropic",
        "topic_tag": "Agentic-RL",
        "url": "",
        "published_date": "2026-12",
        "signal_score": 5,
        "core_signal": "长程编程 Agent 后训练核心不仅在单步补全，而在于训练模型主动编写复现测试、压缩历史上下文状态以及遇到死胡同时果断回滚。",
        "triage_status": "reading",
    },
    {
        "track": "eval_infer",
        "title": "Co-locating vLLM / SGLang FP8 Rollout with FSDP BF16 Training on 96GB GPUs",
        "source_type": "MLSys/Conf",
        "source_org": "verl / SGLang Systems Team",
        "topic_tag": "Inference/Rollout",
        "url": "https://github.com/volcengine/verl",
        "published_date": "2026-11",
        "signal_score": 5,
        "core_signal": "在 H20 等高带宽 96GB 卡上，用 FP8 引擎跑 Rollout 采样、随后睡眠释放 KV Cache 切回 BF16 更新权重，可将单卡 GRPO 端到端速度提升 2x+。",
        "triage_status": "inbox",
    },
    {
        "track": "eval_infer",
        "title": "Subtle Benchmark Contamination: Paraphrased Test Leakage in Synthetic Post-Training Sets",
        "source_type": "Tech-Blog",
        "source_org": "Eval & Alignment Lab",
        "topic_tag": "Eval & Decontam",
        "url": "https://huggingface.co/blog",
        "published_date": "2026-09",
        "signal_score": 4,
        "core_signal": "仅做精确 N-gram 匹配已无法拦住大模型改写后的合成测试题泄漏，需结合语义 Embedding 相似度检索 + 最新时间窗评测集交叉验证。",
        "triage_status": "inbox",
    },
]


# =====================================================================
# Experiments (Pretrain Single-GPU + Posttrain Single-GPU + Eval/Inference)
# =====================================================================
PRETRAIN_EXPERIMENTS = [
    {
        "track": "pretrain",
        "exp_code": "SGPU-01",
        "title": "【预训练第1-2周】30M Mini-Llama 单卡破冰预训练（300M Tokens 快速闭环）",
        "stage": 1,
        "hypothesis": "在单张 H20/P800 上利用 BF16 + FlashAttention + 梯度累积，20 分钟内跑完 300M Tokens，打通分词、二进制分片、断点续训与 MFU 核算全链路。",
        "model_params_m": 28.8,
        "active_params_m": 28.8,
        "tokens_b": 0.3,
        "architecture_spec": "6L-384H-6A(2KV), RoPE, RMSNorm, SwiGLU",
        "optimizer_spec": "AdamW (lr=1e-3, WSD)",
        "precision_spec": "BF16",
        "parallel_spec": "Single-GPU + Grad Accum",
        "hardware_spec": "1x H20 / P800 (96GB)",
        "est_flops": "5.18e16 FLOPs",
        "est_vram_gb": 2.1,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
    {
        "track": "pretrain",
        "exp_code": "SGPU-02",
        "title": "【预训练第3周】60M 架构与防炸消融：经典 GPT-2 vs 现代架构 + QK-Norm 抑制 Loss Spike",
        "stage": 2,
        "hypothesis": "单卡固定 600M Tokens 预算，验证 RoPE+SwiGLU+RMSNorm 增益，并故意调高 lr=3e-3 触发 Attention Logit 爆炸，再用 `--qk-norm` 修复。",
        "model_params_m": 58.2,
        "active_params_m": 58.2,
        "tokens_b": 0.6,
        "architecture_spec": "11L-512H-8A, GPT-2 vs Modern + QK-Norm",
        "optimizer_spec": "AdamW (lr=1e-3 vs 3e-3 压力测试)",
        "precision_spec": "BF16",
        "parallel_spec": "Single-GPU + Grad Accum",
        "hardware_spec": "1x H20 / P800 (96GB)",
        "est_flops": "2.10e17 FLOPs",
        "est_vram_gb": 3.1,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
    {
        "track": "pretrain",
        "exp_code": "SGPU-03",
        "title": "【预训练第4周】85M 前沿配方复现：AdamW vs Muon 优化器 + WSD 退火期高质量数据注入",
        "stage": 2,
        "hypothesis": "单卡对比内置 Newton-Schulz Muon 与 AdamW 收敛速度，并在 WSD 最后 15% 退火期切入高质量数学/代码语料验证 Mid-training 增益。",
        "model_params_m": 86.8,
        "active_params_m": 86.8,
        "tokens_b": 1.0,
        "architecture_spec": "12L-640H-10A, GQA + QK-Norm",
        "optimizer_spec": "Muon vs AdamW + WSD",
        "precision_spec": "BF16",
        "parallel_spec": "Single-GPU",
        "hardware_spec": "1x P800 / H20 (96GB)",
        "est_flops": "5.21e17 FLOPs",
        "est_vram_gb": 5.3,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
]

POSTTRAIN_AND_EVAL_EXPERIMENTS = [
    {
        "track": "posttrain",
        "exp_code": "POST-01",
        "title": "【后训练破冰 · 单卡 H20】手写纯 PyTorch GRPO 可验证规则强化学习实验",
        "stage": 3,
        "hypothesis": "使用 `starter-kit/posttrain_grpo.py`，在不引入任何 Critic 价值网络的情况下，仅靠组内 G=8 相对奖励归一化 + `<think>...</think><answer>...</answer>` 格式与算术精确匹配奖励，使准确率显著跃升。",
        "model_params_m": 1500.0,
        "active_params_m": 1500.0,
        "tokens_b": 0.02,
        "architecture_spec": "1.5B Base / SFT Checkpoint (或极简推理沙箱模型)",
        "optimizer_spec": "GRPO (G=8, clip=0.2/0.28 Clip-Higher, kl_beta=0.01)",
        "precision_spec": "BF16",
        "parallel_spec": "Single H20 (Rollout + Policy Update 同卡)",
        "hardware_spec": "1x NVIDIA H20 96GB (4.0 TB/s)",
        "est_flops": "Rollout-Bound (~45 min)",
        "est_vram_gb": 18.5,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "重点观察两个指标：1) 若某道题 G=8 个回答全错（reward 全 0），优势为 0 无梯度，需开启难度课程或动态重采；2) 监控策略熵防止过早坍塌为单一模板。",
        "conclusion": "",
    },
    {
        "track": "posttrain",
        "exp_code": "POST-02",
        "title": "【后训练进阶 · 单卡 96GB】Qwen3-4B / OLMo-7B 精调 SFT vs On-Policy DPO 对齐实验",
        "stage": 2,
        "hypothesis": "利用 H20/P800 的 96GB 大显存直接跑 4B-7B 模型：对比『仅做 SFT』与『SFT 后用模型自采样 4 条回答构造偏好对跑 DPO』在指令格式遵循与幻觉率上的改善。",
        "model_params_m": 4000.0,
        "active_params_m": 4000.0,
        "tokens_b": 0.05,
        "architecture_spec": "Qwen3-4B-Base (LoRA r=32 vs 全参 Activation Checkpointing)",
        "optimizer_spec": "AdamW (lr=2e-5 SFT -> lr=5e-7 DPO beta=0.1)",
        "precision_spec": "BF16",
        "parallel_spec": "Single 96GB Card",
        "hardware_spec": "1x H20 / P800 96GB",
        "est_flops": "1.20e18 FLOPs",
        "est_vram_gb": 54.0,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
    {
        "track": "eval_infer",
        "exp_code": "EVAL-01",
        "title": "【评测与推理解锁】Pass@1 vs Pass@8 推理潜力评估、去污染审计与 H20 Prefix Cache 压测",
        "stage": 1,
        "hypothesis": "1) 对比强化学习前后 Pass@1 与 Pass@16 的变化（验证 RL 是提升了单次命中率还是拓宽了能力边界）；2) 在 H20 上实测开启 Prefix Caching 对同题多采样吞吐的加速比。",
        "model_params_m": 4000.0,
        "active_params_m": 4000.0,
        "tokens_b": 0.01,
        "architecture_spec": "vLLM / SGLang + lm-evaluation-harness",
        "optimizer_spec": "Eval & Serving Benchmark (BF16 vs FP8 KV Cache)",
        "precision_spec": "BF16 / FP8",
        "parallel_spec": "Single H20 96GB",
        "hardware_spec": "1x NVIDIA H20 96GB",
        "est_flops": "Memory-Bandwidth Bound (4.0 TB/s)",
        "est_vram_gb": 26.0,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
]


# =====================================================================
# Track 4: Frontier Panorama Extensions (高阶选修扩展：铺齐大模型最后四块版图)
# =====================================================================
FRONTIER_EXT_ROADMAP = [
    {
        "track": "frontier_ext",
        "stage": 1,
        "stage_name": "高阶选修 · 方向 1（横向）：原生多模态统一建模（视觉 · 语音 · 视频 · GUI）",
        "pillar": "Multimodal",
        "title": "从拼接式 VLM 到原生 Any-to-Any 全模态架构：动态分辨率 ViT/NaViT、音频 Codec Token 与混合流预训练",
        "resource_name": "Qwen2.5-VL / Qwen3-Omni 技术报告 & Gemini 4 Live 架构解析",
        "resource_url": "https://huggingface.co/Qwen",
        "deliverable": "理清『后期视觉 Adapter 拼接』与『从头原生图文音视频混合 Token 流预训练』在跨模态推理与实时语音延迟上的本质差异",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "主干通关后按需解锁：重点关注三维时空位置编码（M-RoPE）与屏幕 GUI Computer-Use 后训练。",
        "sort_order": 1,
    },
    {
        "track": "frontier_ext",
        "stage": 1,
        "stage_name": "高阶选修 · 方向 1（横向）：原生多模态统一建模（视觉 · 语音 · 视频 · GUI）",
        "pillar": "Multimodal",
        "title": "多模态强化学习与 GUI 视觉操作 Agent（防视觉幻觉与屏幕坐标级 Grounding RL）",
        "resource_name": "UI-TARS / Qwen-VL Computer-Use & Multimodal RLVR Papers",
        "resource_url": "https://arxiv.org/",
        "deliverable": "理解如何用边界框 IoU 与界面状态变化作为可验证规则奖励训练视觉 GUI 操作模型",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "frontier_ext",
        "stage": 2,
        "stage_name": "高阶选修 · 方向 2（向下）：AI 芯片微架构与 Triton/CUDA/XPU 融合算子",
        "pillar": "Kernels & Hardware",
        "title": "吃透 GPU / XPU 存储层次（HBM → L2 → 片上 SRAM）与 FlashAttention IO-Aware Tiling 物理本质",
        "resource_name": "FlashAttention-2/3 原论文 & Stanford CS336 Kernel 章节",
        "resource_url": "https://github.com/Dao-AILab/flash-attention",
        "deliverable": "能推算算术强度拐点（H20 ~37 FLOPs/Byte vs P800 ~144 FLOPs/Byte），判断任意算子是 Compute-Bound 还是 Memory-Bound",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "H20 算术强度拐点极低（37），天然吃满带宽；P800 拐点较高（144），需要更大 Tile / Batch 才能吃满 345 TF 算力！",
        "sort_order": 1,
    },
    {
        "track": "frontier_ext",
        "stage": 2,
        "stage_name": "高阶选修 · 方向 2（向下）：AI 芯片微架构与 Triton/CUDA/XPU 融合算子",
        "pillar": "Kernels & Hardware",
        "title": "使用 OpenAI Triton 手写大模型三大必考融合算子：Fused RMSNorm、Fused SwiGLU 与 Chunked Cross-Entropy",
        "resource_name": "Triton Tutorials & Liger-Kernel 开源算子库源码",
        "resource_url": "https://github.com/linkedin/Liger-Kernel",
        "deliverable": "在单张 H20 上用 Liger-Kernel / 自写 Triton 算子消除 15万大词表 Logits 峰值显存，实测显存节省 >40%",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "frontier_ext",
        "stage": 3,
        "stage_name": "高阶选修 · 方向 3（向上）：长程记忆工程、Agentic RAG 与测试时算力扩展",
        "pillar": "Memory & Agentic RAG",
        "title": "长程工作记忆压缩（Context Compaction）、外部记忆与强化学习驱动的 Agentic RAG（Search-R1）",
        "resource_name": "Search-R1 / DeepResearch Agent Papers & Anthropic Context Engineering Guide",
        "resource_url": "https://www.anthropic.com/engineering",
        "deliverable": "对比传统静态向量检索拼接 vs 模型在思维链中自主发出 `<search>` 多跳检索与冲突证据核验的准确率差异",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
    {
        "track": "frontier_ext",
        "stage": 3,
        "stage_name": "高阶选修 · 方向 3（向上）：长程记忆工程、Agentic RAG 与测试时算力扩展",
        "pillar": "Memory & Agentic RAG",
        "title": "测试时算力扩展（Test-Time Compute Scaling）：并行采样、过程奖励模型（PRM）与生成-验证协同",
        "resource_name": "Scaling LLM Test-Time Compute Optimally & Math-Shepherd / PRM800K",
        "resource_url": "https://arxiv.org/",
        "deliverable": "实验对比固定推理 FLOPs 预算下『小模型 Best-of-N + Verifier』与『大模型单次解码』的性价比交叉点",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
    {
        "track": "frontier_ext",
        "stage": 4,
        "stage_name": "高阶选修 · 方向 4（落地）：结构化剪枝蒸馏、极限低比特 QAT 与模型融合",
        "pillar": "Compression & Merging",
        "title": "从大模型裁剪出最强小模型：结构化宽度/深度剪枝 + 在线 Logits 蒸馏（NVIDIA Minitron 路线）",
        "resource_name": "NVIDIA Minitron Pruning & Distillation Technical Report",
        "resource_url": "https://arxiv.org/",
        "deliverable": "掌握重要性打分剪枝 + 少量 Token 蒸馏恢复法，理解为何比从零预训练同尺寸小模型省数倍算力",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 1,
    },
    {
        "track": "frontier_ext",
        "stage": 4,
        "stage_name": "高阶选修 · 方向 4（落地）：结构化剪枝蒸馏、极限低比特 QAT 与模型融合",
        "pillar": "Compression & Merging",
        "title": "量化感知训练（QAT 4-bit/2-bit）、端侧部署（Muse Glimmer / Gemma）与权重空间模型融合（Model Merging）",
        "resource_name": "MergeKit (TIES / DARE / SLERP) & TorchAO QAT 文档",
        "resource_url": "https://github.com/arcee-ai/mergekit",
        "deliverable": "用 MergeKit 将同一基座衍生出的『数学强化微调版』与『代码/通用微调版』在权重空间无训融合并测保留率",
        "status": "todo",
        "mastery_level": 0,
        "study_notes": "",
        "sort_order": 2,
    },
]

FRONTIER_EXT_REPORTS = [
    {
        "track": "frontier_ext",
        "model_family": "Qwen-Omni / Gemini 4 原生全模态",
        "report_title": "原生多模态统一架构：时空三维位置编码（M-RoPE）与端到端实时音视频流建模",
        "organization": "Alibaba Qwen & Google DeepMind",
        "release_period": "2025–2026",
        "openness_tier": "Open-Weights-Report",
        "source_url": "https://huggingface.co/Qwen",
        "dim_architecture": "采用原生动态分辨率视觉 Patch + 三维多模态旋转位置编码（M-RoPE），支持文本与流式语音双轨并发输出（Thinker-Talker 架构）。",
        "dim_data_pipeline": "覆盖原生视频帧+音轨同步对齐数据、高密度文档 OCR/图表解析以及桌面/手机 GUI 屏幕操作轨迹。",
        "dim_optimization_precision": "多阶段解冻与均衡调制：防止大比例视觉/音频连续特征冲垮文本骨干原本的严密逻辑推理能力。",
        "dim_distributed_infra": "针对异构模态编码器（ViT 算力密集 vs LLM 骨干自回归）负载不均，设计模态解耦流水线与动态序列打包。",
        "dim_mid_training": "多模态长上下文扩窗（支持小时级视频或百页图文财报）与跨模态思维链冷启动。",
        "dim_takeaways": "【横向多模态地图】理解现代大模型如何把『看屏幕、听语气、写代码』统一进同一套自回归预测。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "frontier_ext",
        "model_family": "FlashAttention-3 & Liger-Kernel",
        "report_title": "底层算子与硬件微架构必修：IO-Aware 分块计算、Hopper 异步流水线与大词表显存消除",
        "organization": "Dao-AILab / LinkedIn Systems",
        "release_period": "2024–2026",
        "openness_tier": "Fully-Open",
        "source_url": "https://github.com/linkedin/Liger-Kernel",
        "dim_architecture": "1) FlashAttention 利用在线 Softmax 在片上 SRAM 分块完成注意力，避免物化 O(N^2) 矩阵到 HBM；\n2) Liger-Kernel 用 Triton 实现 Fused Linear Cross-Entropy，彻底消灭 `[B*T, Vocab]` 巨型中间张量。",
        "dim_data_pipeline": "直接解锁单卡可跑的序列长度上限（单张 96G H20 可跑的长序列长度直接翻倍）。",
        "dim_optimization_precision": "归约求和（Softmax 指数和、RMSNorm 方差）必须在 FP32 累加器中进行，防止 BF16/FP8 下数值偏移。",
        "dim_distributed_infra": "结合 Roofline 模型解释为什么 H20 (4.0TB/s, 148TF) 和 昆仑芯 P800 (2.4TB/s, 345TF) 的最佳算子分块策略不同。",
        "dim_mid_training": "长上下文退火（64K–1M）与大词表训练时，Fused Cross-Entropy 是单机不 OOM 的关键算子。",
        "dim_takeaways": "【向下硬件地图】只需几百行可读的 Triton 代码，就能亲手摸到 GPU 显存与算力天花板。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "frontier_ext",
        "model_family": "Search-R1 & 长程记忆架构",
        "report_title": "向上复杂系统：强化学习驱动的多跳检索（Agentic RAG）与 24h 长程记忆压缩机制",
        "organization": "Open Agentic Research",
        "release_period": "2025–2026",
        "openness_tier": "Fully-Open",
        "source_url": "https://github.com/PeterGriffinJin/Search-R1",
        "dim_architecture": "将搜索引擎与长期记忆库视为 RL 环境的一部分：模型自主生成 `<search>`，并对外部返回片段做 Retrieved-Token Loss Masking。",
        "dim_data_pipeline": "使用多跳问答与调研任务，仅凭最终结论可验证奖励即可让模型涌现查询改写与冲突证据二次查证。",
        "dim_optimization_precision": "必须屏蔽外部检索返回 Token 的策略梯度，只对模型自身推理与搜索动作更新。",
        "dim_distributed_infra": "高并发异步检索缓存 + Rollout 暂停/恢复调度，避免外部 I/O 阻塞 GPU 推理批处理。",
        "dim_mid_training": "结合周期性上下文摘要压缩（Context Compaction），支撑长时跨百轮工具调用不爆窗口。",
        "dim_takeaways": "【向上应用架构地图】看清现代 DeepResearch 与长程 Coding Agent 如何把 RAG 和 RL 无缝融为一体。",
        "reading_status": "completed",
        "rating": 5,
    },
    {
        "track": "frontier_ext",
        "model_family": "NVIDIA Minitron & 压缩融合体系",
        "report_title": "落地裁剪与进化：结构化剪枝在线蒸馏、极限 QAT 低比特训练与权重空间融合",
        "organization": "NVIDIA / Open Compression Community",
        "release_period": "2025–2026",
        "openness_tier": "Open-Weights-Report",
        "source_url": "https://github.com/arcee-ai/mergekit",
        "dim_architecture": "对已训好大模型统计层、注意力头与 FFN 通道重要性，结构化裁剪出密集子网后用原模型做前向 KL 蒸馏。",
        "dim_data_pipeline": "仅需原预训练 1/10 到 1/20 的高质量退火语料即可超越同尺寸从零预训练小模型。",
        "dim_optimization_precision": "利用量化感知训练（QAT）弥补 4-bit/2-bit 在长思维链推理上的精度损失；用 DARE/TIES 在权重空间融合多领域微调专家。",
        "dim_distributed_infra": "教师模型用 FP8 高吞吐前向推理或缓存 Top-K Logits，大幅压低单卡蒸馏耗时。",
        "dim_mid_training": "工业界构建端侧高性价比小模型家族（1B/3B/4B）的最高效流水线。",
        "dim_takeaways": "【落地裁剪地图】算力受限时，『裁剪+蒸馏现成强模型』是生产高质量垂直小模型的降维打击手段。",
        "reading_status": "completed",
        "rating": 5,
    },
]

FRONTIER_EXT_SIGNALS = [
    {
        "track": "frontier_ext",
        "title": "Fused Linear Cross-Entropy & Triton Kernels for Large-Vocab Memory Elimination",
        "source_type": "Tech-Blog",
        "source_org": "Liger-Kernel / Triton Community",
        "topic_tag": "Triton-Kernels",
        "url": "https://github.com/linkedin/Liger-Kernel",
        "published_date": "2026-08",
        "signal_score": 5,
        "core_signal": "在 15万+ 大词表微调与 RL 中，把 lm_head 与 CrossEntropy 融合成单 Triton Kernel 可直接砍掉数 GB Logits 峰值显存。",
        "triage_status": "inbox",
    },
    {
        "track": "frontier_ext",
        "title": "Training Long-Horizon Agents to Self-Compact Context Windows via RL",
        "source_type": "arXiv",
        "source_org": "Agent Systems Lab",
        "topic_tag": "Memory & Agentic-RAG",
        "url": "https://arxiv.org/list/cs.CL/recent",
        "published_date": "2026-11",
        "signal_score": 5,
        "core_signal": "当多步任务逼近上下文阈值时，训练模型主动触发 `<compact_memory>` 输出高保真状态快照，显著提升长程成功率。",
        "triage_status": "inbox",
    },
]

FRONTIER_EXT_EXPERIMENTS = [
    {
        "track": "frontier_ext",
        "exp_code": "EXT-01",
        "title": "【选修 · 向下算子】在 H20 上用 Triton 体验 Fused RMSNorm / 融合交叉熵显存与带宽加速比",
        "stage": 2,
        "hypothesis": "利用 H20 4.0 TB/s 显存带宽，对比融合 Triton Kernel 与原生 PyTorch 在大词表下的显存下降幅度与吞吐提升。",
        "model_params_m": 1500.0,
        "active_params_m": 1500.0,
        "tokens_b": 0.01,
        "architecture_spec": "OpenAI Triton / Liger-Kernel vs Native PyTorch",
        "optimizer_spec": "Roofline Bandwidth Benchmark",
        "precision_spec": "BF16",
        "parallel_spec": "Single H20 96GB",
        "hardware_spec": "1x NVIDIA H20 96GB",
        "est_flops": "Memory-Bandwidth Roofline (~30 min)",
        "est_vram_gb": 12.0,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
    {
        "track": "frontier_ext",
        "exp_code": "EXT-02",
        "title": "【选修 · 向上系统】带外部检索 Token 掩码的微缩 Search-R1（Agentic RAG）多跳问答实验",
        "stage": 3,
        "hypothesis": "对比静态 Top-3 检索拼接与『模型自主生成 `<search>` + GRPO 奖励（屏蔽返回片段梯度）』在两跳推理题上的准确率。",
        "model_params_m": 1500.0,
        "active_params_m": 1500.0,
        "tokens_b": 0.02,
        "architecture_spec": "Qwen3-1.7B + Local Search Tool + GRPO",
        "optimizer_spec": "GRPO with Retrieved-Token Masking",
        "precision_spec": "BF16",
        "parallel_spec": "Single H20 96GB",
        "hardware_spec": "1x NVIDIA H20 96GB",
        "est_flops": "Tool-Interactive Rollout (~1.5h)",
        "est_vram_gb": 22.0,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "",
        "conclusion": "",
    },
]


EVAL_SCORECARDS_SEED = [
    {
        "model_name": "Mini-Qwen/Llama-1.5B (Stage-A Base)",
        "stage_tag": "Base-Pretrain",
        "linked_exp_code": "SGPU-01",
        "params_m": 1500.0,
        "val_loss": 2.28,
        "bpb": 0.942,
        "mc_acc_pct": 54.2,
        "niah_acc_pct": 88.0,
        "pass_at_1": 14.5,
        "pass_at_k": 42.0,
        "maj_at_k": 26.0,
        "format_compliance_pct": 18.0,
        "decontam_overlap_pct": 0.2,
        "badcase_notes": "【关键洞察】Base 模型单次贪心 Pass@1 仅 14.5%（常不按格式收尾），但 Pass@8 高达 42.0%！说明解题知识已在预训练底座内，缺的是指令格式与推理路径激发。",
        "eval_source": "seed-baseline",
    },
    {
        "model_name": "Mini-Qwen/Llama-1.5B (Stage-B Mid-train 退火)",
        "stage_tag": "Mid-Training",
        "linked_exp_code": "SGPU-03",
        "params_m": 1500.0,
        "val_loss": 2.15,
        "bpb": 0.889,
        "mc_acc_pct": 58.6,
        "niah_acc_pct": 96.5,
        "pass_at_1": 24.0,
        "pass_at_k": 56.5,
        "maj_at_k": 38.0,
        "format_compliance_pct": 31.0,
        "decontam_overlap_pct": 0.3,
        "badcase_notes": "WSD 最后 15% 退火注入高质量数学/代码与长文本后，BPB 显著下降且 Pass@8 上限从 42% 抬高到 56.5%（验证了 Pre-training for RL 的上限决定作用）。",
        "eval_source": "seed-baseline",
    },
    {
        "model_name": "Mini-Qwen/Llama-1.5B (Stage-C Cold-Start SFT)",
        "stage_tag": "SFT",
        "linked_exp_code": "POST-02",
        "params_m": 1500.0,
        "val_loss": 2.21,
        "bpb": 0.913,
        "mc_acc_pct": 57.9,
        "niah_acc_pct": 95.0,
        "pass_at_1": 43.5,
        "pass_at_k": 58.0,
        "maj_at_k": 49.5,
        "format_compliance_pct": 95.5,
        "decontam_overlap_pct": 0.4,
        "badcase_notes": "【对齐税观察】精调 SFT 让格式遵循率飙至 95.5%、Pass@1 翻倍，但通用 BPB 轻微回升 0.024（轻微遗忘），且长题第 3 步运算易算错数字。",
        "eval_source": "seed-baseline",
    },
    {
        "model_name": "Mini-Qwen/Llama-1.5B (Stage-D GRPO + Clip-Higher)",
        "stage_tag": "GRPO-RL",
        "linked_exp_code": "POST-01",
        "params_m": 1500.0,
        "val_loss": 2.19,
        "bpb": 0.905,
        "mc_acc_pct": 59.1,
        "niah_acc_pct": 96.0,
        "pass_at_1": 67.8,
        "pass_at_k": 78.5,
        "maj_at_k": 73.2,
        "format_compliance_pct": 99.1,
        "decontam_overlap_pct": 0.4,
        "badcase_notes": "【剩余 Badcase 待飞轮回流】算术与单函数代码题已极稳，但在涉及边界条件（空数组/负数溢出）的代码题上仍易漏判，下一轮需在沙箱判题器中增加边界测试样例。",
        "eval_source": "seed-baseline",
    },
]


SAMPLE_CURVES_BY_CODE = {
    "SGPU-01": [
        {"step": 100, "train_loss": 8.92, "grad_norm": 1.85, "max_attn_logit": 11.2, "mfu_pct": 44.1},
        {"step": 500, "train_loss": 5.64, "grad_norm": 1.12, "max_attn_logit": 14.5, "mfu_pct": 46.8},
        {"step": 1000, "train_loss": 4.21, "grad_norm": 0.89, "max_attn_logit": 16.0, "mfu_pct": 47.2},
        {"step": 2000, "train_loss": 3.45, "grad_norm": 0.74, "max_attn_logit": 17.8, "mfu_pct": 47.5},
        {"step": 3000, "train_loss": 3.12, "grad_norm": 0.68, "max_attn_logit": 18.4, "mfu_pct": 47.6},
        {"step": 3800, "train_loss": 2.98, "grad_norm": 0.64, "max_attn_logit": 18.9, "mfu_pct": 47.5},
        {"step": 4500, "train_loss": 2.71, "grad_norm": 0.51, "max_attn_logit": 17.6, "mfu_pct": 47.7},
    ],
    "SGPU-02": [
        {"step": 200, "train_loss": 6.40, "grad_norm": 1.40, "max_attn_logit": 21.0, "mfu_pct": 48.0},
        {"step": 800, "train_loss": 4.10, "grad_norm": 1.15, "max_attn_logit": 48.5, "mfu_pct": 48.4},
        {"step": 1400, "train_loss": 3.55, "grad_norm": 1.62, "max_attn_logit": 89.0, "mfu_pct": 48.2},
        {"step": 1800, "train_loss": 7.85, "grad_norm": 38.40, "max_attn_logit": 134.2, "mfu_pct": 47.9},
        {"step": 2200, "train_loss": 3.32, "grad_norm": 0.92, "max_attn_logit": 19.4, "mfu_pct": 48.5},
        {"step": 3200, "train_loss": 2.84, "grad_norm": 0.71, "max_attn_logit": 18.8, "mfu_pct": 48.6},
        {"step": 4000, "train_loss": 2.58, "grad_norm": 0.58, "max_attn_logit": 18.1, "mfu_pct": 48.7},
    ],
    "POST-01": [
        {"step": 10, "reward": 0.22, "exact_acc": 8.5, "entropy": 1.18, "avg_len": 24.0},
        {"step": 30, "reward": 0.41, "exact_acc": 22.0, "entropy": 0.95, "avg_len": 33.5},
        {"step": 60, "reward": 0.68, "exact_acc": 46.5, "entropy": 0.78, "avg_len": 44.0},
        {"step": 90, "reward": 0.92, "exact_acc": 67.0, "entropy": 0.64, "avg_len": 51.2},
        {"step": 120, "reward": 1.09, "exact_acc": 84.0, "entropy": 0.53, "avg_len": 54.8},
        {"step": 150, "reward": 1.18, "exact_acc": 92.5, "entropy": 0.48, "avg_len": 56.0},
    ],
    "MGPU-01": [
        {"step": 1, "vram_gb": 24.86, "opt_vram_gb": 16.76, "comm_ms": 232.8},
        {"step": 2, "vram_gb": 12.29, "opt_vram_gb": 4.19, "comm_ms": 232.8},
        {"step": 3, "vram_gb": 10.20, "opt_vram_gb": 4.19, "comm_ms": 232.8},
        {"step": 4, "vram_gb": 8.10, "opt_vram_gb": 4.19, "comm_ms": 349.2},
    ],
}

MULTI_GPU_RENTAL_EXPERIMENTS = [
    {
        "track": "pretrain",
        "exp_code": "MGPU-01",
        "title": "【多卡 15分钟低成本实验 · AutoDL 4×4090 约 ¥3】1.5B 模型 DDP(爆显存) vs ZeRO-1 vs FSDP(ZeRO-3) vs TP 显存与带宽实测",
        "stage": 3,
        "hypothesis": "验证 1.5B 模型在 4×RTX 4090 (24GB PCIe) 上跑纯 DDP 必爆显存 (~24.9GB)，开启 FSDP(ZeRO-3) 后单卡降至 ~8.1GB 轻松跑通，并实测 PCIe (~18GB/s) 与 NVLink (~300GB/s+) 的 All-Reduce 总线带宽差异。",
        "model_params_m": 1500.0,
        "active_params_m": 1500.0,
        "tokens_b": 0.01,
        "architecture_spec": "1.5B Modern Transformer + Megatron Column/Row TP",
        "optimizer_spec": "AdamW (DDP vs ZeroRedundancyOptimizer vs FSDP)",
        "precision_spec": "BF16",
        "parallel_spec": "4-GPU DDP / ZeRO-1 / FSDP(ZeRO-3) / TP=2",
        "hardware_spec": "按时租用 4x RTX 4090 24GB (AutoDL ~¥8/h, 实操 15min ~¥2-3)",
        "est_flops": "15 min 极速对比 (torchrun --nproc_per_node=4 dist_parallel_lab.py)",
        "est_vram_gb": 8.1,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "【租卡省钱与避坑】消费级 4x4090 走主板 PCIe 无 NVLink，跑 FSDP/ZeRO-2 性价比极高，但 TP=4 每层两次 All-Reduce 会受 PCIe 带宽限制；做完 15 分钟测试拿到回传数据后务必立刻切『无卡模式关机/销毁』防忘关扣费！",
        "conclusion": "曲线 step 1→4 依次对应 DDP(24.9G OOM) → ZeRO-1(12.3G) → ZeRO-2(10.2G) → FSDP ZeRO-3(8.1G) 的单卡显存阶梯跳水。",
    },
    {
        "track": "posttrain",
        "exp_code": "MGPU-02",
        "title": "【多卡 RL 架构实验 · AutoDL 4×4090 约 ¥5】verl 4 卡训推协同：TP=2 vLLM 采样 + FSDP=4 GRPO 策略更新实战",
        "stage": 3,
        "hypothesis": "在单张 24GB 4090 塞不下 7B GRPO 全流程时，租用 4×4090 (总计 96GB) 通过 verl HybridEngine (Rollout TP=2 + Actor FSDP=4 + Sleep Mode 释放 KV Cache) 跑通 3B/7B 数学 GRPO。",
        "model_params_m": 3000.0,
        "active_params_m": 3000.0,
        "tokens_b": 0.02,
        "architecture_spec": "Qwen2.5/Qwen3-3B + verl HybridEngine (vLLM + FSDP)",
        "optimizer_spec": "GRPO (G=8, Clip-Higher, Rollout TP=2, Actor FSDP=4)",
        "precision_spec": "BF16",
        "parallel_spec": "4-GPU Co-located HybridEngine (TP=2 Rollout / FSDP=4 Train)",
        "hardware_spec": "按时租用 4x RTX 4090 24GB (AutoDL ~¥8/h, 实操 30min ~¥4-5)",
        "est_flops": "30 min 多卡训推切换验证",
        "est_vram_gb": 17.8,
        "val_loss": None,
        "achieved_mfu": None,
        "status": "planned",
        "pitfall_postmortem": "vLLM `gpu_memory_utilization` 在同卡混部时不能设 0.9，需控制在 0.5~0.6 并开启 `enable_sleep_mode=True`，否则切换回 FSDP 反向传播时会触发 CUDA OOM。",
        "conclusion": "",
    },
]


def _insert_evals(conn, eval_list, ts):
    for ev in eval_list:
        conn.execute(
            """
            INSERT INTO eval_scorecards (
                model_name, stage_tag, linked_exp_code, params_m,
                val_loss, bpb, mc_acc_pct, niah_acc_pct,
                pass_at_1, pass_at_k, maj_at_k, format_compliance_pct,
                decontam_overlap_pct, badcase_notes, eval_source,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev["model_name"], ev["stage_tag"], ev["linked_exp_code"], ev["params_m"],
                ev["val_loss"], ev["bpb"], ev["mc_acc_pct"], ev["niah_acc_pct"],
                ev["pass_at_1"], ev["pass_at_k"], ev["maj_at_k"], ev["format_compliance_pct"],
                ev["decontam_overlap_pct"], ev["badcase_notes"], ev["eval_source"], ts, ts,
            ),
        )


def _insert_batch(conn, roadmap_list, reports_list, signals_list, exps_list, ts):
    for item in roadmap_list:
        conn.execute(
            """
            INSERT INTO roadmap_items (
                track, stage, stage_name, pillar, title, resource_name, resource_url,
                deliverable, status, mastery_level, study_notes, sort_order,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item["track"], item["stage"], item["stage_name"], item["pillar"],
                item["title"], item["resource_name"], item["resource_url"],
                item["deliverable"], item["status"], item["mastery_level"],
                item["study_notes"], item["sort_order"], ts, ts,
            ),
        )

    for rep in reports_list:
        conn.execute(
            """
            INSERT INTO tech_reports (
                track, model_family, report_title, organization, release_period,
                openness_tier, source_url, dim_architecture, dim_data_pipeline,
                dim_optimization_precision, dim_distributed_infra, dim_mid_training,
                dim_takeaways, reading_status, rating, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rep["track"], rep["model_family"], rep["report_title"], rep["organization"],
                rep["release_period"], rep["openness_tier"], rep["source_url"],
                rep["dim_architecture"], rep["dim_data_pipeline"],
                rep["dim_optimization_precision"], rep["dim_distributed_infra"],
                rep["dim_mid_training"], rep["dim_takeaways"],
                rep["reading_status"], rep["rating"], ts, ts,
            ),
        )

    for sig in signals_list:
        conn.execute(
            """
            INSERT INTO signal_inbox (
                track, title, source_type, source_org, topic_tag, url, published_date,
                signal_score, core_signal, triage_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sig["track"], sig["title"], sig["source_type"], sig["source_org"],
                sig["topic_tag"], sig["url"], sig["published_date"],
                sig["signal_score"], sig["core_signal"], sig["triage_status"], ts, ts,
            ),
        )

    for exp in exps_list:
        m_json = exp.get("metrics_json") or (
            json.dumps(SAMPLE_CURVES_BY_CODE[exp["exp_code"]])
            if exp["exp_code"] in SAMPLE_CURVES_BY_CODE else ""
        )
        conn.execute(
            """
            INSERT INTO experiments (
                track, exp_code, title, stage, hypothesis, model_params_m, active_params_m,
                tokens_b, architecture_spec, optimizer_spec, precision_spec,
                parallel_spec, hardware_spec, est_flops, est_vram_gb,
                val_loss, achieved_mfu, status, pitfall_postmortem, conclusion,
                metrics_json, created_at, updated_at
            ) VALUES (%s)
            """ % ", ".join(["?"] * 23),
            (
                exp["track"], exp["exp_code"], exp["title"], exp["stage"], exp["hypothesis"],
                exp["model_params_m"], exp["active_params_m"], exp["tokens_b"],
                exp["architecture_spec"], exp["optimizer_spec"], exp["precision_spec"],
                exp["parallel_spec"], exp["hardware_spec"], exp["est_flops"],
                exp["est_vram_gb"], exp["val_loss"], exp["achieved_mfu"],
                exp["status"], exp["pitfall_postmortem"], exp["conclusion"], m_json, ts, ts,
            ),
        )


def seed_if_empty(db, force=False):
    """
    Seeds fresh databases with all 4 complete LLM tracks, AND non-destructively upgrades
    existing databases by appending missing tracks (`posttrain`, `eval_infer`, `frontier_ext`).
    """
    ts = now_iso()

    if not force and db.is_empty() and os.path.abspath(db.db_path) == os.path.abspath(DEFAULT_DB_PATH):
        snap_file = os.path.join(BASE_DIR, "knowledge-vault", "db_snapshot.json")
        if os.path.isfile(snap_file):
            with open(snap_file, "r", encoding="utf-8") as sf:
                db.restore_snapshot(json.load(sf))
            return True

    if force or db.is_empty():
        conn = db.connect()
        try:
            if force:
                conn.execute("DELETE FROM eval_scorecards")
                conn.execute("DELETE FROM signal_inbox")
                conn.execute("DELETE FROM experiments")
                conn.execute("DELETE FROM tech_reports")
                conn.execute("DELETE FROM roadmap_items")
                conn.execute("DELETE FROM loop_events")

            _insert_batch(
                conn,
                PRETRAIN_ROADMAP + POSTTRAIN_ROADMAP + EVAL_INFER_ROADMAP + FRONTIER_EXT_ROADMAP,
                PRETRAIN_REPORTS + POSTTRAIN_AND_EVAL_REPORTS + FRONTIER_EXT_REPORTS,
                PRETRAIN_SIGNALS + POSTTRAIN_AND_EVAL_SIGNALS + FRONTIER_EXT_SIGNALS,
                PRETRAIN_EXPERIMENTS + POSTTRAIN_AND_EVAL_EXPERIMENTS + FRONTIER_EXT_EXPERIMENTS + MULTI_GPU_RENTAL_EXPERIMENTS,
                ts,
            )
            _insert_evals(conn, EVAL_SCORECARDS_SEED, ts)
            db.log_event(
                conn,
                "system_initialized",
                "system",
                1,
                "初始化大模型 100% 全景闭环地图：三大核心主干（预训练 · 后训练RL · 评测与推理）+ 第四大高阶选修版图（多模态 · 算子 · 记忆RAG · 压缩）",
            )
            conn.commit()
            return True
        finally:
            conn.close()

    upgraded = False
    if not db.has_track_data("posttrain"):
        conn = db.connect()
        try:
            _insert_batch(
                conn,
                POSTTRAIN_ROADMAP + EVAL_INFER_ROADMAP,
                POSTTRAIN_AND_EVAL_REPORTS,
                POSTTRAIN_AND_EVAL_SIGNALS,
                POSTTRAIN_AND_EVAL_EXPERIMENTS,
                ts,
            )
            conn.commit()
            upgraded = True
        finally:
            conn.close()

    if not db.has_track_data("frontier_ext"):
        conn = db.connect()
        try:
            _insert_batch(
                conn,
                FRONTIER_EXT_ROADMAP,
                FRONTIER_EXT_REPORTS,
                FRONTIER_EXT_SIGNALS,
                FRONTIER_EXT_EXPERIMENTS,
                ts,
            )
            db.log_event(
                conn,
                "full_map_completed",
                "system",
                4,
                "全景地图铺齐：已补充第四赛道【高阶选修：原生多模态 · 芯片与Triton算子 · 记忆与Agentic RAG · 剪枝压缩】，前1-2月优先死磕主干赛道 ①②③！",
            )
            conn.commit()
            upgraded = True
        finally:
            conn.close()

    if not db.has_evaluations():
        conn = db.connect()
        try:
            _insert_evals(conn, EVAL_SCORECARDS_SEED, ts)
            db.log_event(
                conn,
                "eval_leaderboard_added",
                "evaluation",
                4,
                "已启用训后多维测评成绩单与错题回流榜（覆盖 BPB、选项对数似然、Pass@1/Pass@8、Maj@8 与 13-gram 去污染核查）",
            )
            conn.commit()
            upgraded = True
        finally:
            conn.close()

    # Backfill multi-GPU collective communication roadmap item, MGPU-01/02 & sample curves if missing
    conn = db.connect()
    try:
        comm_rm_exists = conn.execute(
            "SELECT id FROM roadmap_items WHERE title LIKE '%集合通信内核%'"
        ).fetchone()
        if not comm_rm_exists:
            comm_items = [it for it in PRETRAIN_ROADMAP if "集合通信内核" in it["title"]]
            if comm_items:
                _insert_batch(conn, comm_items, [], [], [], ts)
                upgraded = True
        for mgpu_exp in MULTI_GPU_RENTAL_EXPERIMENTS:
            exists = conn.execute("SELECT id FROM experiments WHERE exp_code = ?", (mgpu_exp["exp_code"],)).fetchone()
            if not exists:
                _insert_batch(conn, [], [], [], [mgpu_exp], ts)
                upgraded = True
        for code, curve in SAMPLE_CURVES_BY_CODE.items():
            row = conn.execute("SELECT id, metrics_json FROM experiments WHERE exp_code = ?", (code,)).fetchone()
            if row and not row.get("metrics_json"):
                conn.execute("UPDATE experiments SET metrics_json = ? WHERE id = ?", (json.dumps(curve), row["id"]))
                upgraded = True
        conn.commit()
    finally:
        conn.close()

    return upgraded
