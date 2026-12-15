# 大模型全栈系统学习路线图（预训练 · 后训练 · 评测与推理）

## 赛道：① 预训练 & Mid-training [核心主干]

### 阶段 1：理论与极简代码打底

- [-] **[Optimization]** 【单卡破冰 · 第1周】在单张 H20 / P800 上用 starter-kit 跑通 30M 模型完整预训练 *(掌握度: 1/5)*
  - 核心资料：本仓库 starter-kit/prepare_data.py & pretrain.py (https://github.com/karpathy/nanoGPT)
  - 闭环产出标准：单卡显存 ~2.1GB，H20 约 13 分钟 / P800 约 6 分钟跑完 300M Tokens，记录真实 Val Loss、实测 MFU 并验证断点续训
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

### 阶段 2：数据工程与炼丹消融直觉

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

### 阶段 3：超大规模分布式并行系统

- [ ] **[Infra]** 吃透 5D 并行机制：DP(ZeRO/FSDP) + TP + PP + CP(长序列) + EP(专家并行) *(掌握度: 0/5)*
  - 核心资料：Hugging Face - The Ultra-Scale Playbook (https://huggingface.co/spaces/nanotron/ultrascale-playbook)
  - 闭环产出标准：根据节点内 NVLink 带宽与跨节点 IB/RoCE 带宽，能独立推算给定模型规模的最优并行切分方案
  - 学习笔记：TP 尽量限制在单机 NVLink 域内；PP 注意 Bubble 率（1F1B / Zero-Bubble）；MoE 核心瓶颈在 All-to-All 通信重叠。

- [ ] **[Infra]** 深入 FP8 混合精度训练与通信计算重叠（DualPipe / 细粒度 Tile/Block Quantization） *(掌握度: 0/5)*
  - 核心资料：DeepSeek-V3 / V4 Technical Reports & TransformerEngine (https://github.com/deepseek-ai)
  - 闭环产出标准：梳理哪些算子（Embedding、Output Head、Norm、MoE Gating）必须保持高精度以防数值发散

### 预训练 · 阶段 3：超大规模分布式并行系统

- [ ] **[Infra]** 吃透多卡集合通信内核：五大原语字节量手推、Ring vs Tree、NVLink/RDMA 拓扑、计算通信重叠与 NCCL 死锁排障 *(掌握度: 0/5)*
  - 核心资料：NVIDIA NCCL Docs + PyTorch DDP Bucketing / FSDP Prefetch & starter-kit/dist_parallel_lab.py (https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
  - 闭环产出标准：独立手推 All-Reduce=RS+AG 与 FSDP 1.5x 通信量公式，读懂 nvidia-smi topo -m，跑通梯度分桶重叠模拟并掌握 NCCL 慢卡/死锁三板斧

### 阶段 3：超大规模分布式并行系统

- [ ] **[Architecture]** 超长上下文架构演进：MLA 潜在注意力、压缩稀疏注意力（CSA/HCA）与线性混合注意力 *(掌握度: 0/5)*
  - 核心资料：DeepSeek-V4 & AI2 OLMo 3 Hybrid Attention Reports (https://allenai.org/olmo)
  - 闭环产出标准：对比标准 GQA、MLA、Linear+Full Hybrid 在 128K-1M 上下文下的 KV Cache 占用与大海捞针表现

### 阶段 4：Mid-training 与前沿闭环沉淀

- [ ] **[Mid-training]** 研究 Mid-training（退火/中期训练）范式：长上下文渐进扩窗与推理/Agent 轨迹打底 *(掌握度: 0/5)*
  - 核心资料：OLMo 2/3 + Qwen3 + DeepSeek-V4 Mid-training 章节 (https://arxiv.org/)
  - 闭环产出标准：总结『Pre-training for RL』关键规律：如何在预训练末期为后续强化学习保留高熵探索能力与推理先验

- [ ] **[Mid-training]** 闭源三巨头 System Card / Model Card 反向信号研读法 *(掌握度: 0/5)*
  - 核心资料：GPT-6.3 Astra / Gemini 4 / Claude Fable 5.2 & Opus 5.5 System Cards
  - 闭环产出标准：从闭源系统卡评测项反推前沿演进方向（原生音视频预训练、24小时长时自主 Agent 记忆与状态保持）

- [ ] **[Architecture]** 完成主流前沿模型家族 6 维横向对比矩阵并归档至 Git 知识库 *(掌握度: 0/5)*
  - 核心资料：本系统 6 维精读矩阵 -> Markdown Vault 导出
  - 闭环产出标准：形成覆盖 DeepSeek / OLMo / Qwen / Gemma / 闭源信号的结构化对比手册并推送远端仓库

## 赛道：② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]

### 后训练 · 阶段 1：SFT 指令微调与长思维链冷启动

- [ ] **[Alignment & SFT]** 掌握现代 SFT 核心细节：Chat Template、Assistant Loss Masking、Sequence Packing 与熵坍塌控制 *(掌握度: 0/5)*
  - 核心资料：RLHF Book (Nathan Lambert) + AI2 TÜLU 3 SFT 章节 (https://rlhfbook.com/)
  - 闭环产出标准：在单张 H20/P800 上跑通 Qwen3/OLMo SFT，验证不对 Prompt 算 Loss 与防过拟合 Early Stopping 策略
  - 学习笔记：现代 SFT 铁律：少而极精，若 SFT 训得过久把策略熵压死，后续做 GRPO 强化学习将难以探索出新解题路径。

- [ ] **[Data]** 拒绝采样（Rejection Sampling）与长思维链（Long-CoT）冷启动轨迹合成 *(掌握度: 0/5)*
  - 核心资料：DeepSeek-R1 Cold-Start Data & Smol Training Playbook (Post-training) (https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
  - 闭环产出标准：构造数千条带 `<think>...</think>` 规范反思结构的冷启动数据，对比直接 RL 与冷启动后 RL 的可读性差异

### 后训练 · 阶段 2：DPO / 在线偏好对齐与防坍塌

- [ ] **[Alignment & SFT]** 吃透 DPO / SimPO 数学推导与 On-Policy 自采样偏好对构建（解决离线分布偏移） *(掌握度: 0/5)*
  - 核心资料：DPO 原论文 + TÜLU 3 Preference Tuning + HuggingFace TRL (https://github.com/huggingface/trl)
  - 闭环产出标准：对比离线开源偏好集 vs 模型自采样 Chosen/Rejected 对的胜率，并监控 Chosen 对数概率防止同时下降

### 后训练 · 阶段 3：可验证奖励强化学习 (GRPO / DAPO / verl)

- [-] **[RLVR & Agentic]** 【核心皇冠技能】从零手写纯 PyTorch GRPO：组采样 Rollout、规则奖励、无 Critic 组内归一化优势与 KL 惩罚 *(掌握度: 1/5)*
  - 核心资料：DeepSeekMath + DeepSeek-R1 + 本仓库 starter-kit/posttrain_grpo.py (https://github.com/deepseek-ai/DeepSeek-R1)
  - 闭环产出标准：单卡跑通 starter-kit/posttrain_grpo.py，亲眼观察数学/逻辑规则奖励从 0.2 爬升至 0.85+ 及输出长度自适应增长
  - 学习笔记：H20 4.0 TB/s 超高显存带宽非常适合做 GRPO 的大批量自回归 Rollout 采样！

- [ ] **[RLVR & Agentic]** 攻克 RLVR 四大翻车陷阱：精读《DAPO》掌握 Clip-Higher、动态采样过滤、Token-level Loss 与超长软惩罚 *(掌握度: 0/5)*
  - 核心资料：DAPO Technical Report & verl 官方复现配方 (https://github.com/volcengine/verl)
  - 闭环产出标准：掌握当一组 G 个回答全对或全错（std=0 梯度归零）以及策略熵过快掉零导致停止探索时的标准修复方案

- [ ] **[Infra]** 掌握工业级 RL 训推解耦框架：verl / OpenRLHF（vLLM/SGLang 异步生成 + FSDP 权重热同步） *(掌握度: 0/5)*
  - 核心资料：verl (Volcano Engine RL) & OpenRLHF 文档源码 (https://github.com/volcengine/verl)
  - 闭环产出标准：在单张 96GB H20 上配置 vLLM 显存占比（如 gpu_memory_utilization=0.45）跑通 Qwen3-4B/8B GSM8K GRPO

### 后训练 · 阶段 4：多步沙箱 Agentic RL 与在线策略蒸馏

- [ ] **[RLVR & Agentic]** 多轮环境交互 Agentic RL 与在线策略蒸馏（On-Policy Distillation：小模型吸收旗舰推理力） *(掌握度: 0/5)*
  - 核心资料：Qwen3 Post-training / DeepSeek-V4 On-Policy Distillation / SWE-RL (https://huggingface.co/Qwen)
  - 闭环产出标准：设计一个带 Python 单元测试执行反馈的两轮『生成代码 -> 看报错 -> 修复』微缩 Agent RL 或在线蒸馏闭环

## 赛道：③ 评测防污染 · 推理加速 · Agent沙箱 [核心主干]

### 评测与系统 · 阶段 1：科学评测基准构建与训练集去污染

- [ ] **[Eval & Flywheel]** 构建防自欺评测标尺：Base评测(BPB/RULER大海捞针) vs 推理Agent评测(Pass@k / LiveCodeBench / SWE-bench) 与去污染 *(掌握度: 0/5)*
  - 核心资料：EleutherAI lm-evaluation-harness & LiveCodeBench (https://github.com/EleutherAI/lm-evaluation-harness)
  - 闭环产出标准：实现 N-gram + MinHash 训练集去污染检查脚本，能区分真实泛化涨分与测试集泄漏刷榜
  - 学习笔记：没有可信评测和去污染，一切预训练消融与后训练调参都是在噪声里猜硬币。

### 评测与系统 · 阶段 2：高效推理引擎 (vLLM/SGLang/KV压缩/量化)

- [ ] **[Inference & Serving]** 吃透现代推理引擎内核：PagedAttention、RadixAttention Prefix Cache 与 Continuous Batching *(掌握度: 0/5)*
  - 核心资料：vLLM & SGLang 架构论文与源码 (https://github.com/vllm-project/vllm)
  - 闭环产出标准：在 H20 上实测开启 Prefix Caching 前后，GRPO 同一 Prompt 采样 G=16 条轨迹的吞吐提升倍数
  - 学习笔记：GRPO 对同一道题并发生成 8-16 条回答，共享同一个长 Prompt 前缀，Prefix Caching 直接省掉重复 Prefill！

- [ ] **[Inference & Serving]** 掌握模型量化与投机解码：FP8 / AWQ / GPTQ 权重量化、KV Cache 量化与 MTP 投机采样 *(掌握度: 0/5)*
  - 核心资料：DeepSeek MTP Speculative Decoding & TensorRT-LLM / vLLM FP8 (https://github.com/sgl-project/sglang)
  - 闭环产出标准：对比 BF16 vs W8A8-FP8 vs W4A16 在数学推理长思维链任务上的精度无损边界（特别注意长 CoT 对量化的敏感性）

### 评测与系统 · 阶段 3：代码/工具可验证沙箱与数据回流飞轮

- [ ] **[Eval & Flywheel]** 搭建安全隔离的代码执行沙箱（Verifier Harness）与失败案例（Badcase）合成回流飞轮 *(掌握度: 0/5)*
  - 核心资料：SandboxFusion / Docker Code Judge & MCP Tool Protocol (https://github.com/bytedance/SandboxFusion)
  - 闭环产出标准：实现高并发带超时与内存限制的 Python 判题器，为 RLVR 提供毫秒级无副作用的 0/1 奖励返回

### 评测与系统 · 阶段 4：安全对齐、红队防注入与可解释性

- [ ] **[Safety & Interp]** 长程 Agent 安全边界控制、防间接提示词注入（Indirect Prompt Injection）与 SAE 可解释性入门 *(掌握度: 0/5)*
  - 核心资料：Anthropic / OpenAI System Cards & Gemma Scope (Sparse Autoencoders) (https://www.anthropic.com/research)
  - 闭环产出标准：理解指令层级（Instruction Hierarchy）对齐训练，解决高自主性 Agent 忽略外部网页恶意注入与越界操作问题

## 赛道：④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩

### 高阶选修 · 方向 1（横向）：原生多模态统一建模（视觉 · 语音 · 视频 · GUI）

- [ ] **[Multimodal]** 从拼接式 VLM 到原生 Any-to-Any 全模态架构：动态分辨率 ViT/NaViT、音频 Codec Token 与混合流预训练 *(掌握度: 0/5)*
  - 核心资料：Qwen2.5-VL / Qwen3-Omni 技术报告 & Gemini 4 Live 架构解析 (https://huggingface.co/Qwen)
  - 闭环产出标准：理清『后期视觉 Adapter 拼接』与『从头原生图文音视频混合 Token 流预训练』在跨模态推理与实时语音延迟上的本质差异
  - 学习笔记：主干通关后按需解锁：重点关注三维时空位置编码（M-RoPE）与屏幕 GUI Computer-Use 后训练。

- [ ] **[Multimodal]** 多模态强化学习与 GUI 视觉操作 Agent（防视觉幻觉与屏幕坐标级 Grounding RL） *(掌握度: 0/5)*
  - 核心资料：UI-TARS / Qwen-VL Computer-Use & Multimodal RLVR Papers (https://arxiv.org/)
  - 闭环产出标准：理解如何用边界框 IoU 与界面状态变化作为可验证规则奖励训练视觉 GUI 操作模型

### 高阶选修 · 方向 2（向下）：AI 芯片微架构与 Triton/CUDA/XPU 融合算子

- [ ] **[Kernels & Hardware]** 吃透 GPU / XPU 存储层次（HBM → L2 → 片上 SRAM）与 FlashAttention IO-Aware Tiling 物理本质 *(掌握度: 0/5)*
  - 核心资料：FlashAttention-2/3 原论文 & Stanford CS336 Kernel 章节 (https://github.com/Dao-AILab/flash-attention)
  - 闭环产出标准：能推算算术强度拐点（H20 ~37 FLOPs/Byte vs P800 ~144 FLOPs/Byte），判断任意算子是 Compute-Bound 还是 Memory-Bound
  - 学习笔记：H20 算术强度拐点极低（37），天然吃满带宽；P800 拐点较高（144），需要更大 Tile / Batch 才能吃满 345 TF 算力！

- [ ] **[Kernels & Hardware]** 使用 OpenAI Triton 手写大模型三大必考融合算子：Fused RMSNorm、Fused SwiGLU 与 Chunked Cross-Entropy *(掌握度: 0/5)*
  - 核心资料：Triton Tutorials & Liger-Kernel 开源算子库源码 (https://github.com/linkedin/Liger-Kernel)
  - 闭环产出标准：在单张 H20 上用 Liger-Kernel / 自写 Triton 算子消除 15万大词表 Logits 峰值显存，实测显存节省 >40%

### 高阶选修 · 方向 3（向上）：长程记忆工程、Agentic RAG 与测试时算力扩展

- [ ] **[Memory & Agentic RAG]** 长程工作记忆压缩（Context Compaction）、外部记忆与强化学习驱动的 Agentic RAG（Search-R1） *(掌握度: 0/5)*
  - 核心资料：Search-R1 / DeepResearch Agent Papers & Anthropic Context Engineering Guide (https://www.anthropic.com/engineering)
  - 闭环产出标准：对比传统静态向量检索拼接 vs 模型在思维链中自主发出 `<search>` 多跳检索与冲突证据核验的准确率差异

- [ ] **[Memory & Agentic RAG]** 测试时算力扩展（Test-Time Compute Scaling）：并行采样、过程奖励模型（PRM）与生成-验证协同 *(掌握度: 0/5)*
  - 核心资料：Scaling LLM Test-Time Compute Optimally & Math-Shepherd / PRM800K (https://arxiv.org/)
  - 闭环产出标准：实验对比固定推理 FLOPs 预算下『小模型 Best-of-N + Verifier』与『大模型单次解码』的性价比交叉点

### 高阶选修 · 方向 4（落地）：结构化剪枝蒸馏、极限低比特 QAT 与模型融合

- [ ] **[Compression & Merging]** 从大模型裁剪出最强小模型：结构化宽度/深度剪枝 + 在线 Logits 蒸馏（NVIDIA Minitron 路线） *(掌握度: 0/5)*
  - 核心资料：NVIDIA Minitron Pruning & Distillation Technical Report (https://arxiv.org/)
  - 闭环产出标准：掌握重要性打分剪枝 + 少量 Token 蒸馏恢复法，理解为何比从零预训练同尺寸小模型省数倍算力

- [ ] **[Compression & Merging]** 量化感知训练（QAT 4-bit/2-bit）、端侧部署（Muse Glimmer / Gemma）与权重空间模型融合（Model Merging） *(掌握度: 0/5)*
  - 核心资料：MergeKit (TIES / DARE / SLERP) & TorchAO QAT 文档 (https://github.com/arcee-ai/mergekit)
  - 闭环产出标准：用 MergeKit 将同一基座衍生出的『数学强化微调版』与『代码/通用微调版』在权重空间无训融合并测保留率
