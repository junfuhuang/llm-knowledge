# LLM Knowledge & Full-Lifecycle Research Hub

系统化学习、拆解与实验验证大语言模型（LLM）全栈核心技术的知识与工程仓库。

## 核心工程系统

### [pretrain-closed-loop](./pretrain-closed-loop) — 大模型 100% 全景闭环学习与研究工作台

采用 **「三大核心主干（优先死磕） + 第四大高阶扩展版图（零盲区备查）」** 架构的全栈闭环工作台（Python 零外部依赖多线程 REST 后端 + SQLite 数据库 + 无外部 CDN 前端工作台 + Git Markdown 自动导出）：

1. **核心主干 ①：预训练 & Mid-training**（分词器、现代 Attention/MoE、万亿数据清洗、Muon/FP8、5D 并行、Mid-training 退火）
2. **核心主干 ②：后训练 & 强化学习**（Loss-Masked SFT 冷启动、On-Policy DPO、GRPO/DAPO 可验证强化学习、`verl` 训推解耦、Agentic RL 与在线蒸馏）
3. **核心主干 ③：科学评测 · 高效推理 · Agent 沙箱**（去污染防刷榜评测、`vLLM/SGLang` PagedAttention & Prefix Cache、FP8/低比特量化、代码执行沙箱与防注入安全）
4. **高阶选修 ④：全景进阶版图**（横向：原生多模态音视频/GUI ｜ 向下：GPU/XPU 微架构与 Triton 融合算子 ｜ 向上：记忆压缩与 Agentic RAG ｜ 落地：Minitron 剪枝蒸馏与模型融合）

#### 快速入口
- **[系统架构与启动指南](./pretrain-closed-loop/README.md)**（`./start.sh 8080` 一键启动工作台）
- **[结构化 Markdown 知识沉淀库 (Knowledge Vault)](./pretrain-closed-loop/knowledge-vault/README.md)**（路线图、13 篇前沿报告 6 维横向对比大表、实验与踩坑账本）
- **[H20 / 昆仑芯 P800 按需借卡单文件实战套件 (Starter Kit)](./pretrain-closed-loop/starter-kit/README.md)**：
  - [`prepare_data.py`](./pretrain-closed-loop/starter-kit/prepare_data.py)：零依赖手写 Byte-Level BPE 分词器与二进制语料分片打包
  - [`pretrain.py`](./pretrain-closed-loop/starter-kit/pretrain.py)：现代预训练主程序（含 `RoPE/RMSNorm/SwiGLU/GQA/QK-Norm`、内置 `Muon`、`WSD` 退火、15 分钟防回收断点续训与 `metrics.jsonl` 曲线同步）
  - [`posttrain_grpo.py`](./pretrain-closed-loop/starter-kit/posttrain_grpo.py)：从零手写纯 PyTorch 后训练主程序（`Assistant-Only SFT 冷启动` + `GRPO / DAPO Clip-Higher 可验证强化学习`）
  - [`evaluate.py`](./pretrain-closed-loop/starter-kit/evaluate.py)：大模型全栈科学评测与 13-gram 去污染打分套件（`PPL/BPC` + `Pass@k` + `LLM-as-a-Judge 去位置偏置` + Badcase 自动回流工作台）
  - [`bench_serving.py`](./pretrain-closed-loop/starter-kit/bench_serving.py)：流式推理服务并发压测与 Prefix-Cache 加速比探针（实测 `TTFT`、`TPOT`、`tok/s` 与冷热缓存命中比）
  - [`dist_parallel_lab.py`](./pretrain-closed-loop/starter-kit/dist_parallel_lab.py)：15 分钟低成本多卡分布式并行实验室（无卡 4 进程 Ring `Reduce-Scatter/All-Gather` & `Megatron-TP` 对拍 + 按时租卡 `4×4090` `torchrun` `DDP/ZeRO-1/FSDP` 显存与 `PCIe/NVLink` 带宽实测）
