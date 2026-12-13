# LLM Pre-training Closed-Loop Workbench（大模型预训练系统学习与研究闭环系统）

基于「**体系化课程打底 → 一线开源技术报告 6 维精读 → 高信噪比持续追踪 → 小规模炼丹消融与算力推演 → Git Markdown 结构化沉淀**」四线闭环方案构建的全栈学习与研究工作台。

## 一、闭环系统架构

```text
pretrain-closed-loop/
├── start.sh                    # 一键启动脚本 (默认监听 0.0.0.0:8080)
├── backend/
│   ├── schema.sql              # SQLite 关系型数据库表结构（含外键关联与索引）
│   ├── db.py                   # SQLite 数据访问层与闭环晋升事务
│   ├── seed_data.py            # 预置 CS336/HF Playbooks 4阶段路线图、DeepSeek/OLMo/Qwen/闭源信号 6维拆解、实验模板
│   ├── exporter.py             # SQLite -> Git Markdown 知识库归档引擎
│   └── server.py               # 多线程 RESTful API + 静态资源服务器（Python 3.6+ 零外部依赖）
├── frontend/
│   ├── index.html              # 交互式闭环研究工作台单页界面（零外部 CDN 依赖，内网秒开）
│   ├── styles.css              # 高对比研究型深色主题样式
│   └── app.js                  # 五大功能模块交互逻辑与横向对比矩阵
├── data/
│   └── pretrain_hub.db         # SQLite 持久化数据库文件（首次启动自动创建并初始化种子数据）
├── knowledge-vault/            # 一键从数据库导出的结构化 Markdown 知识沉淀目录（可直接 Git 提交推送）
└── tests/
    └── test_closed_loop.py     # 端到端闭环自动化测试脚本
```

## 二、五大核心模块与闭环流转机制

1. **闭环总览仪表盘 (`00`)**
   - 实时聚合 SQLite 中五大环节的数据指标、四阶段完成率、五大核心支柱（`Architecture` / `Data` / `Optimization` / `Infra` / `Mid-training`）掌握度以及闭环审计日志流（`loop_events`）。
2. **四阶段系统打底路线图 (`01`)**
   - 预置 **Stanford CS336**、**FineWeb**、**The Smol Training Playbook**、**The Ultra-Scale Playbook**、`llm.c`/`torchtitan` 等 13 个结构化通关节点，支持状态切换、掌握度评分与复盘笔记持久化。
3. **前沿技术报告 6 维精读与横向对比矩阵 (`02`)**
   - 强制将每份报告拆解为统一 6 个维度：**架构创新 / 数据工程 / 优化器与低精度稳定性 / 分布式系统与 MFU / Mid-training 与后训练衔接 / 小规模复现启发**。
   - 预置 **DeepSeek-V3→V4**、**AI2 OLMo 2/3**、**Qwen3/3.5**、**Gemma 4 & Gemini 4 Model Card**、**GPT-6.3 Astra & Claude Fable 5.2 / Opus 5.5 System Card 反向解读**，支持勾选任意多个模型一键生成**横向对比矩阵**。
4. **高信噪比前沿追踪管道 (`03`)**
   - 针对 `arXiv`、`MLSys/顶会`、`技术博客` 与 `闭源 System Card` 建立分拣池，支持一键**「晋升为 6 维精读卡片」**或**「转化为小规模消融实验计划」**，打通“看到论文 → 拆解实验”的闭环。
5. **炼丹消融实验室 & 预训练算力显存推演器 (`04`)**
   - 内置基于 CS336 与 Ultra-Scale Playbook 的 **`6·N_active·D` 算力、ZeRO-0/1/2/3 单卡显存账本与 Chinchilla/过训练区间推演器**（支持 Dense 与 MoE、BF16 与 FP8、AdamW 与 Muon），推演结果可一键保存为数据库实验计划，并记录真实 `Val Loss`、`MFU` 与 `Loss Spike 踩坑复盘`。
6. **Git Markdown 归档导出 (`knowledge-vault/`)**
   - 点击侧边栏**「导出 Markdown 知识库 (Git)」**（或调用 `POST /api/export`），系统自动将 SQLite 中的路线图、6 维横向对比大表、单篇精读报告、实验踩坑日志导出为标准 Markdown 文档，随时执行 `git add / commit / push` 同步到 GitHub。

## 三、启动与测试方式

### 1. 启动服务

```bash
cd /data/workspace/llm-knowledge/pretrain-closed-loop
chmod +x start.sh
./start.sh 8080
```

浏览器访问：`http://127.0.0.1:8080`（若为远程开发机，可通过 IDE 端口转发访问 `8080` 端口）。

### 2. 运行端到端自动化验证

```bash
python3 tests/test_closed_loop.py
```
