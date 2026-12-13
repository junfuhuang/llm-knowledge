# LLM Knowledge & Research Hub

系统化学习、拆解与实验验证大语言模型（LLM）核心技术的知识与工程仓库。

## 核心子项目

### 1. [pretrain-closed-loop](./pretrain-closed-loop) — 大模型预训练系统学习与研究闭环工作台
面向「体系化打底 → 前沿技术报告 6 维横向拆解 → 高信噪比持续追踪 → 单卡/按需借卡（H20 / 昆仑芯 P800）小规模炼丹实验 → Git Markdown 结构化沉淀」的全栈闭环系统：

- **[系统说明与启动指南](./pretrain-closed-loop/README.md)**：Python 零依赖多线程 REST 后端 + SQLite 数据库 + 无外部 CDN 前端工作台
- **[结构化知识沉淀库 (Knowledge Vault)](./pretrain-closed-loop/knowledge-vault/README.md)**：由 SQLite 自动导出的四阶段学习路线图、6 维前沿模型横向对比大表、实验与 Loss Spike 复盘日志
- **[H20 / P800 按需借卡单文件预训练实战套件](./pretrain-closed-loop/starter-kit/README.md)**：含手写 Byte-Level BPE 分词器、`6ND` 借卡时间核算器、现代 Transformer (`RoPE/RMSNorm/SwiGLU/GQA/QK-Norm`)、`Muon` 优化器、`WSD` 退火与 15 分钟防回收原子断点续训
