# 高信噪比前沿追踪管道归档

### [INBOX] Scaling Muon and Matrix-Orthogonalized Optimizers to Large MoE Pretraining (`Optimizer/FP8` | 信号分 5/5)
- **来源**：`arXiv` · Open Research Community (2026-10) https://arxiv.org/list/cs.LG/recent
- **核心信号提炼**：探讨在分布式 FSDP/TP 下高效实现 Newton-Schulz 正交化更新（Muon 类优化器），以及与 Weight Decay、RMSNorm 尺度匹配防止后期发散的工程要点。

### [INBOX] Hybrid Linear + Full Attention Ratios for Trillion-Token Pretraining (`Hybrid-Attention` | 信号分 5/5)
- **来源**：`arXiv` · AI2 / Academic Collaboration (2026-11) https://arxiv.org/list/cs.CL/recent
- **核心信号提炼**：研究了线性注意力（如 DeltaNet/Gated Linear Attention）与标准 Full Attention 3:1 或 7:1 混合时，既能保留精确检索（大海捞针），又大幅降低长上下文 KV Cache。

### [INBOX] Auxiliary-Loss-Free Routing & Expert Specialization under Domain Shifts (`MoE` | 信号分 4/5)
- **来源**：`Tech-Blog` · Open MoE Research (2026-10) https://huggingface.co/blog
- **核心信号提炼**：复现并可视化了无辅助损失动态偏置在从通用预训练切换到代码/数学退火期时的专家负载漂移与更新步长调节技巧。

### [INBOX] FP8 & Sub-8-Bit Pretraining Stability: Outlier Channels and Master Weight Precision (`Scaling/Infra` | 信号分 4/5)
- **来源**：`MLSys/Conf` · MLSys Systems Track (2026-09) https://mlsys.org/
- **核心信号提炼**：系统量化了在 10T+ Token 长周期训练后期，SwiGLU 门控通道出现极端激活离群值的机理，对比了 Per-tile vs Per-block 缩放与随机舍入（Stochastic Rounding）的效果。

### [INBOX] Mid-Training Data Mixing Laws: Transitioning from Web Text to Synthetic Reasoning Traces (`Data/Mid-training` | 信号分 4/5)
- **来源**：`MLSys/Conf` · NeurIPS / ICML Workshop (2026-11) https://huggingface.co/papers
- **核心信号提炼**：如果在退火阶段过猛切入窄域合成思维链，会导致通用语言多样性坍塌（Entropy Collapse）从而限制后续 RL 上限；保留 30%-40% 高质量通用回放数据至关重要。

### [READING] GPT-6.3 Astra System Card: Persistent Mode & Native Audio-Video Findings (`Agentic-Pretrain` | 信号分 5/5)
- **来源**：`System-Card` · OpenAI (2026-12-11) https://openai.com/
- **核心信号提炼**：从 System Card 提取关键训练信号：长达 24 小时自主迭代所需的跨轮状态总结/回滚先验，以及高持久性带来的边界警告遵循折中问题。
