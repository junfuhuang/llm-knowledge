# 四阶段预训练系统学习路线图

## 阶段 1：理论与极简代码打底

- [-] **[Optimization]** 【单卡破冰 · 第1周】在单张 GPU 上用梯度累积 + BF16/FP16 跑通 30M 模型完整预训练 *(掌握度: 1/5)*
  - 核心资料：Karpathy nanoGPT + FineWeb-Edu sample-10BT / TinyStories (https://github.com/karpathy/nanoGPT)
  - 闭环产出标准：单卡显存控制在 6GB 内，30-60 分钟跑完 300M Tokens，记录第一条真实 Val Loss 曲线并手算实测 MFU
  - 学习笔记：单卡核心技巧：开启 torch.compile + FlashAttention + BF16 混合精度，用 Gradient Accumulation (如 micro_batch=8, accum_steps=8) 等效模拟多卡大 Global Batch。

- [-] **[Architecture]** 手写 BPE Tokenizer 与现代 Transformer 核心组件（RoPE / RMSNorm / SwiGLU / GQA） *(掌握度: 1/5)*
  - 核心资料：Stanford CS336 (Language Modeling from Scratch) Assignments 1-2 (https://stanford-cs336.github.io/)
  - 闭环产出标准：不依赖 HuggingFace 封装，独立实现字节级 BPE 与 Pre-Norm Transformer 前向/反向并对齐数值精度
  - 学习笔记：重点理清词表大小（32k vs 128k+）对压缩率、多语言效率及 Embedding 显存开销的权衡。

- [ ] **[Optimization]** 精确推导预训练显存账本、训练 FLOPs（6ND）与 MFU（Model FLOPs Utilization） *(掌握度: 0/5)*
  - 核心资料：Stanford CS336 + Karpathy nanoGPT / llm.c (https://github.com/karpathy/llm.c)
  - 闭环产出标准：建立参数权重、梯度、AdamW 优化器状态与激活值显存核算表，跑通 124M 模型完整训练循环
  - 学习笔记：BF16 混合精度下静态显存约 16 Bytes/Param（权重2 + 梯度2 + FP32主权重4 + Adam m/v 8），激活显存随 Batch*Seq*Hidden 增长。

- [ ] **[Infra]** 走读工业级预训练代码骨架：torchtitan 与 OLMo 训练循环拆解 *(掌握度: 0/5)*
  - 核心资料：PyTorch torchtitan & AI2 OLMo GitHub (https://github.com/pytorch/torchtitan)
  - 闭环产出标准：绘制从 DataLoader Checkpoint 恢复、梯度裁剪到异步指标记录的完整工程流程图

## 阶段 2：数据工程与炼丹消融直觉

- [ ] **[Data]** 掌握万亿级网页语料清洗管线：URL过滤、文本提取、MinHash 去重与质量分类器 *(掌握度: 0/5)*
  - 核心资料：Hugging Face FineWeb & FineWeb-Edu 技术报告 (https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)
  - 闭环产出标准：使用小规模 CommonCrawl 切片复现启发式过滤 + 教育质量打分筛选对比实验
  - 学习笔记：全局去重过度有时反而伤性能，按快照独立去重 + 模型打分过滤是 FineWeb 核心经验。

- [ ] **[Optimization]** 精读《The Smol Training Playbook》：Loss Spike 诊断、WSD 调度与小规模消融陷阱 *(掌握度: 0/5)*
  - 核心资料：Hugging Face - The Smol Training Playbook (https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
  - 闭环产出标准：整理『小模型消融结论在放大时失效的 5 种典型场景』及 QK-Norm / Z-loss 稳定训练清单
  - 学习笔记：Warmup-Stable-Decay (WSD) 无需提前锁死总 Token 数，极适合配合退火期注入高质量数据做消融。

- [ ] **[Optimization]** 完成优化器与架构微型消融实验：AdamW vs Muon、Dense vs 细粒度 MoE *(掌握度: 0/5)*
  - 核心资料：Muon Optimizer Papers & DeepSeekMoE Architecture (https://arxiv.org/)
  - 闭环产出标准：在 150M-350M 规模完成相同 Token 预算下的收敛速度、最终 Val Loss 与吞吐对比报告

- [ ] **[Data]** 多模态辅助数据清洗与合成预训练语料设计（PDF公式提取、合成教科书与代码改写） *(掌握度: 0/5)*
  - 核心资料：Qwen3 技术报告 & Cosmopedia / Nemotron-CC (https://huggingface.co/Qwen)
  - 闭环产出标准：设计一套针对理工科 PDF/代码的清洗+改写 Prompt 管线并评估下游 GSM8K/HumanEval 增益

## 阶段 3：超大规模分布式并行系统

- [ ] **[Infra]** 吃透 5D 并行机制：DP(ZeRO/FSDP) + TP + PP + CP(长序列) + EP(专家并行) *(掌握度: 0/5)*
  - 核心资料：Hugging Face - The Ultra-Scale Playbook (https://huggingface.co/spaces/nanotron/ultrascale-playbook)
  - 闭环产出标准：根据节点内 NVLink 带宽与跨节点 IB/RoCE 带宽，能独立推算给定模型规模的最优并行切分方案
  - 学习笔记：TP 尽量限制在单机 NVLink 域内；PP 注意 Bubble 率（1F1B / Zero-Bubble）；MoE 核心瓶颈在 All-to-All 通信重叠。

- [ ] **[Infra]** 深入 FP8 混合精度训练与通信计算重叠（DualPipe / 细粒度 Tile/Block Quantization） *(掌握度: 0/5)*
  - 核心资料：DeepSeek-V3 / V4 Technical Reports & TransformerEngine (https://github.com/deepseek-ai)
  - 闭环产出标准：梳理哪些算子（Embedding、Output Head、Norm、MoE Gating）必须保持高精度以防数值发散

- [ ] **[Architecture]** 超长上下文架构演进：MLA 潜在注意力、压缩稀疏注意力（CSA/HCA）与线性混合注意力 *(掌握度: 0/5)*
  - 核心资料：DeepSeek-V4 & AI2 OLMo 3 Hybrid Attention Reports (https://allenai.org/olmo)
  - 闭环产出标准：对比标准 GQA、MLA、Linear+Full Hybrid 在 128K-1M 上下文下的 KV Cache 占用与大海捞针表现

## 阶段 4：Mid-training 与前沿闭环沉淀

- [ ] **[Mid-training]** 研究 Mid-training（退火/中期训练）范式：长上下文渐进扩窗与推理/Agent 轨迹打底 *(掌握度: 0/5)*
  - 核心资料：OLMo 2/3 + Qwen3 + DeepSeek-V4 Mid-training 章节 (https://arxiv.org/)
  - 闭环产出标准：总结『Pre-training for RL』关键规律：如何在预训练末期为后续强化学习保留高熵探索能力与推理先验

- [ ] **[Mid-training]** 闭源三巨头 System Card / Model Card 反向信号研读法 *(掌握度: 0/5)*
  - 核心资料：GPT-6.3 Astra / Gemini 4 / Claude Fable 5.2 & Opus 5.5 System Cards
  - 闭环产出标准：从闭源系统卡评测项反推前沿演进方向（原生音视频预训练、24小时长时自主 Agent 记忆与状态保持）

- [ ] **[Architecture]** 完成主流前沿模型家族 6 维横向对比矩阵并归档至 Git 知识库 *(掌握度: 0/5)*
  - 核心资料：本系统 6 维精读矩阵 -> Markdown Vault 导出
  - 闭环产出标准：形成覆盖 DeepSeek / OLMo / Qwen / Gemma / 闭源信号的结构化对比手册并推送远端仓库
