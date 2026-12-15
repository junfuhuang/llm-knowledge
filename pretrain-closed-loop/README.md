# LLM Full-Lifecycle Closed-Loop Workbench（大模型全生命周期学习与研究闭环工作台）

基于「**四赛道全景地图（预训练 + 后训练 + 评测推理沙箱 + 高阶选修） → 分屏中文精讲与源码走读 → 一线报告 6 维精读 → 单卡实验与 SVG 曲线诊断 → 科学评测打分与 Badcase 飞轮 → Git Markdown & JSON 无损双向同步**」构建的全栈学习与研究闭环系统。

## 一、闭环系统架构

```text
pretrain-closed-loop/
├── start.sh                    # 一键启动脚本 (默认监听 0.0.0.0:8080)
├── ensure_running.sh           # 幂等后台自启守护脚本（登录环境自动拉起）
├── backend/
│   ├── schema.sql              # SQLite 关系型数据库表结构（含评测成绩单与训练曲线列）
│   ├── db.py                   # SQLite 数据访问层、闭环飞轮事务与 JSON 快照无损导出/恢复
│   ├── seed_data.py            # 四大赛道 34 节点路线图、13 篇报告 6 维拆解、单卡实验曲线与成绩单种子
│   ├── tutorials.py            # 100% 全覆盖公式级中文精讲与允许源码行号走读引擎
│   ├── exporter.py             # SQLite -> Git Markdown 知识库 + db_snapshot.json 归档引擎
│   └── server.py               # 多线程 RESTful API + 静态资源服务器（Python 3.6+ 零外部依赖）
├── frontend/
│   ├── index.html              # 交互式闭环研究工作台单页界面（零外部 CDN 依赖，内网秒开）
│   ├── styles.css              # 高对比研究型深色主题样式
│   └── app.js                  # 六大功能模块、分屏精讲、纯 SVG 曲线看板与横向对比矩阵
├── starter-kit/                # H20 / 昆仑芯 P800 按需借卡五件套（预训练/后训练/评测/流式压测）
├── data/
│   └── pretrain_hub.db         # SQLite 持久化数据库（若新环境为空自动从 db_snapshot.json 无损恢复）
├── knowledge-vault/            # 一键导出的结构化 Markdown 知识库 + db_snapshot.json 全量备份
└── tests/
    └── test_closed_loop.py     # 11 项全生命周期端到端自动化验证脚本
```

## 二、六大核心模块与闭环流转机制

1. **四赛道全景总览与专注死磕作战台 (`00`)**
   - 统揽 `① 预训练 & Mid-train`、`② 后训练 & RL`、`③ 评测 · 推理 · 沙箱`、`④ 高阶选修` 四大赛道完成率、领域掌握度与闭环审计日志流，点击任意赛道自动进入单赛道无干扰死磕作战台。
2. **打底路线图与分屏中文精讲 (`01`)**
   - 34 个通关节点 100% 配备**「📖 开始学习 / 源码精讲」**分屏阅读器：左侧公式级中文推导与自检清单，右侧实时联动行号走读 `starter-kit` 真实源码。
3. **前沿技术报告 6 维精读与横向对比矩阵 (`02`)**
   - 预置 13 篇前沿模型报告 6 维拆解，支持勾选任意多篇一键生成横向对比矩阵。
4. **高信噪比前沿追踪与 Badcase 回流管道 (`03`)**
   - 支持论文信号与评测 Badcase 一键晋升为 6 维精读卡片或下一轮消融实验计划。
5. **单卡实验室、双模显存推演器与 SVG 训练曲线看板 (`04`)**
   - 内置**预训练 + 后训练 GRPO 双模算力显存推演器**，以及零外部依赖的**纯 SVG 多指标训练动态曲线看板**（自动诊断 `Loss Spike` 梯度爆炸与 RL `Entropy Collapse` 熵坍缩，支持粘贴导入 `metrics.jsonl`）。
6. **测评成绩单、演进对比榜与流式压测联动 (`05`)**
   - 对比 `Base → SFT → GRPO` 各阶段在 `Val Loss/BPC`、`GSM8K/MATH Pass@1`、`HumanEval`、`IFEval`、`13-gram 污染率` 与 `tok/s` 的演进增益，支持一键将错题转化为回流信号。
7. **Git Markdown 归档 + JSON 无损双向快照 (`knowledge-vault/`)**
   - 导出 Markdown 知识库时自动同步生成 `knowledge-vault/db_snapshot.json`，侧边栏支持一键下载 JSON 备份或从快照无损恢复全部学习进度、实验曲线与评测成绩单。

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
