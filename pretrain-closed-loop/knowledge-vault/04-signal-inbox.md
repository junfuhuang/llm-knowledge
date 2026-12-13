# 高信噪比全栈前沿追踪管道归档

### [INBOX] Training Long-Horizon Agents to Self-Compact Context Windows via RL (`④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩` | `Memory & Agentic-RAG` | 信号分 5/5)
- **来源**：`arXiv` · Agent Systems Lab (2026-11) https://arxiv.org/list/cs.CL/recent
- **核心信号提炼**：当多步任务逼近上下文阈值时，训练模型主动触发 `<compact_memory>` 输出高保真状态快照，显著提升长程成功率。

### [INBOX] Fused Linear Cross-Entropy & Triton Kernels for Large-Vocab Memory Elimination (`④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩` | `Triton-Kernels` | 信号分 5/5)
- **来源**：`Tech-Blog` · Liger-Kernel / Triton Community (2026-08) https://github.com/linkedin/Liger-Kernel
- **核心信号提炼**：在 15万+ 大词表微调与 RL 中，把 lm_head 与 CrossEntropy 融合成单 Triton Kernel 可直接砍掉数 GB Logits 峰值显存。

### [INBOX] Co-locating vLLM / SGLang FP8 Rollout with FSDP BF16 Training on 96GB GPUs (`③ 评测防污染 · 推理加速 · Agent沙箱 [核心主干]` | `Inference/Rollout` | 信号分 5/5)
- **来源**：`MLSys/Conf` · verl / SGLang Systems Team (2026-11) https://github.com/volcengine/verl
- **核心信号提炼**：在 H20 等高带宽 96GB 卡上，用 FP8 引擎跑 Rollout 采样、随后睡眠释放 KV Cache 切回 BF16 更新权重，可将单卡 GRPO 端到端速度提升 2x+。

### [INBOX] Unbiased Group Advantage & Length-Bias Mitigation in GRPO (Dr.GRPO / DAPO Variants) (`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` | `GRPO / RLVR` | 信号分 5/5)
- **来源**：`arXiv` · RLVR Community (2026-10) https://arxiv.org/list/cs.LG/recent
- **核心信号提炼**：标准按样本长度求平均的 GRPO 容易鼓励模型把错误回答写得越来越长以稀释负优势，改用固定分母或 Token-level 归一化可消除长度投机。

### [INBOX] On-Policy Distillation vs Pure RLVR for Sub-10B Reasoning Models (`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` | `RLVR & Distillation` | 信号分 5/5)
- **来源**：`Open-Tech-Report` · Qwen / DeepSeek Research Insights (2026-11) https://huggingface.co/papers
- **核心信号提炼**：对于 1.5B-8B 规模模型，让学生模型自己采样轨迹并由强教师模型提供在线 Token 级分布监督，算力效率显著高于纯零起点 GRPO。

### [INBOX] Scaling Muon and Matrix-Orthogonalized Optimizers to Large MoE Pretraining (`① 预训练 & Mid-training [核心主干]` | `Optimizer/FP8` | 信号分 5/5)
- **来源**：`arXiv` · Open Research Community (2026-10) https://arxiv.org/list/cs.LG/recent
- **核心信号提炼**：探讨在分布式 FSDP/TP 下高效实现 Newton-Schulz 正交化更新（Muon 类优化器），以及与 Weight Decay、RMSNorm 尺度匹配防止后期发散的工程要点。

### [INBOX] Hybrid Linear + Full Attention Ratios for Trillion-Token Pretraining (`① 预训练 & Mid-training [核心主干]` | `Hybrid-Attention` | 信号分 5/5)
- **来源**：`arXiv` · AI2 / Academic Collaboration (2026-11) https://arxiv.org/list/cs.CL/recent
- **核心信号提炼**：研究了线性注意力（如 DeltaNet/Gated Linear Attention）与标准 Full Attention 3:1 或 7:1 混合时，既能保留精确检索（大海捞针），又大幅降低长上下文 KV Cache。

### [INBOX] Subtle Benchmark Contamination: Paraphrased Test Leakage in Synthetic Post-Training Sets (`③ 评测防污染 · 推理加速 · Agent沙箱 [核心主干]` | `Eval & Decontam` | 信号分 4/5)
- **来源**：`Tech-Blog` · Eval & Alignment Lab (2026-09) https://huggingface.co/blog
- **核心信号提炼**：仅做精确 N-gram 匹配已无法拦住大模型改写后的合成测试题泄漏，需结合语义 Embedding 相似度检索 + 最新时间窗评测集交叉验证。

### [INBOX] Auxiliary-Loss-Free Routing & Expert Specialization under Domain Shifts (`① 预训练 & Mid-training [核心主干]` | `MoE` | 信号分 4/5)
- **来源**：`Tech-Blog` · Open MoE Research (2026-10) https://huggingface.co/blog
- **核心信号提炼**：复现并可视化了无辅助损失动态偏置在从通用预训练切换到代码/数学退火期时的专家负载漂移与更新步长调节技巧。

### [INBOX] FP8 & Sub-8-Bit Pretraining Stability: Outlier Channels and Master Weight Precision (`① 预训练 & Mid-training [核心主干]` | `Scaling/Infra` | 信号分 4/5)
- **来源**：`MLSys/Conf` · MLSys Systems Track (2026-09) https://mlsys.org/
- **核心信号提炼**：系统量化了在 10T+ Token 长周期训练后期，SwiGLU 门控通道出现极端激活离群值的机理，对比了 Per-tile vs Per-block 缩放与随机舍入（Stochastic Rounding）的效果。

### [INBOX] Mid-Training Data Mixing Laws: Transitioning from Web Text to Synthetic Reasoning Traces (`① 预训练 & Mid-training [核心主干]` | `Data/Mid-training` | 信号分 4/5)
- **来源**：`MLSys/Conf` · NeurIPS / ICML Workshop (2026-11) https://huggingface.co/papers
- **核心信号提炼**：如果在退火阶段过猛切入窄域合成思维链，会导致通用语言多样性坍塌（Entropy Collapse）从而限制后续 RL 上限；保留 30%-40% 高质量通用回放数据至关重要。

### [READING] GPT-6.3 Astra & Claude Opus 5.5 Multi-Hour Coding Agent Harness Design (`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` | `Agentic-RL` | 信号分 5/5)
- **来源**：`System-Card` · OpenAI / Anthropic (2026-12) 
- **核心信号提炼**：长程编程 Agent 后训练核心不仅在单步补全，而在于训练模型主动编写复现测试、压缩历史上下文状态以及遇到死胡同时果断回滚。

### [READING] GPT-6.3 Astra System Card: Persistent Mode & Native Audio-Video Findings (`① 预训练 & Mid-training [核心主干]` | `Agentic-Pretrain` | 信号分 5/5)
- **来源**：`System-Card` · OpenAI (2026-12-11) https://openai.com/
- **核心信号提炼**：从 System Card 提取关键训练信号：长达 24 小时自主迭代所需的跨轮状态总结/回滚先验，以及高持久性带来的边界警告遵循折中问题。
