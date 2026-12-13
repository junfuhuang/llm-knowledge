-- LLM Pre-training Closed-Loop Learning & Research System
-- Relational SQLite Schema

PRAGMA foreign_keys = ON;

-- 1. 四阶段系统打底路线图与任务表 (Curriculum Roadmap Milestones)
CREATE TABLE IF NOT EXISTS roadmap_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stage INTEGER NOT NULL CHECK (stage IN (1, 2, 3, 4)),
    stage_name TEXT NOT NULL,
    pillar TEXT NOT NULL, -- Architecture | Data | Optimization | Infra | Mid-training
    title TEXT NOT NULL,
    resource_name TEXT NOT NULL,
    resource_url TEXT DEFAULT '',
    deliverable TEXT NOT NULL, -- 该节点闭环产出标准
    status TEXT NOT NULL DEFAULT 'todo' CHECK (status IN ('todo', 'in_progress', 'done')),
    mastery_level INTEGER NOT NULL DEFAULT 0 CHECK (mastery_level BETWEEN 0 AND 5),
    study_notes TEXT DEFAULT '',
    sort_order INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 2. 技术报告与论文 6 维精读拆解表 (6-Dimension Technical Report Matrix)
CREATE TABLE IF NOT EXISTS tech_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_family TEXT NOT NULL,
    report_title TEXT NOT NULL,
    organization TEXT NOT NULL,
    release_period TEXT NOT NULL,
    openness_tier TEXT NOT NULL, -- Fully-Open | Open-Weights-Report | Closed-System-Card
    source_url TEXT DEFAULT '',
    -- 统一 6 维精读拆解字段
    dim_architecture TEXT NOT NULL DEFAULT '',           -- 1. 架构与注意力/MoE设计
    dim_data_pipeline TEXT NOT NULL DEFAULT '',          -- 2. 数据规模、清洗、合成与配比
    dim_optimization_precision TEXT NOT NULL DEFAULT '', -- 3. 优化器、学习率调度、低精度与稳定性
    dim_distributed_infra TEXT NOT NULL DEFAULT '',      -- 4. 分布式并行、KV压缩、通信重叠与MFU
    dim_mid_training TEXT NOT NULL DEFAULT '',           -- 5. Mid-training、长上下文扩展与后训练衔接
    dim_takeaways TEXT NOT NULL DEFAULT '',              -- 6. 核心评测结论与小规模可复现启发
    reading_status TEXT NOT NULL DEFAULT 'completed' CHECK (reading_status IN ('draft', 'in_progress', 'completed')),
    rating INTEGER NOT NULL DEFAULT 5 CHECK (rating BETWEEN 1 AND 5),
    origin_signal_id INTEGER DEFAULT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 3. 小规模预训练与消融实验室记录表 (Ablation & Scaling Experiments)
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_code TEXT NOT NULL,
    title TEXT NOT NULL,
    stage INTEGER NOT NULL DEFAULT 2 CHECK (stage IN (1, 2, 3, 4)),
    hypothesis TEXT NOT NULL,
    model_params_m REAL NOT NULL DEFAULT 124.0,     -- 总参数量 (Millions)
    active_params_m REAL NOT NULL DEFAULT 124.0,    -- 激活参数量 (Millions, 兼容 MoE)
    tokens_b REAL NOT NULL DEFAULT 2.5,             -- 训练 Token 量 (Billions)
    architecture_spec TEXT NOT NULL DEFAULT '',     -- 例如 Dense RoPE SwiGLU / Hybrid Linear+Full / MoE
    optimizer_spec TEXT NOT NULL DEFAULT 'AdamW',   -- 例如 AdamW / Muon
    precision_spec TEXT NOT NULL DEFAULT 'BF16',    -- BF16 / FP8-Hybrid / FP16
    parallel_spec TEXT NOT NULL DEFAULT 'Single/DDP', -- DDP / FSDP / ZeRO-2 / TP+PP
    hardware_spec TEXT NOT NULL DEFAULT '8x GPU',
    est_flops TEXT DEFAULT '',
    est_vram_gb REAL DEFAULT 0.0,
    val_loss REAL DEFAULT NULL,
    achieved_mfu REAL DEFAULT NULL,
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'running', 'completed', 'pitfall_logged')),
    pitfall_postmortem TEXT DEFAULT '',             -- Loss Spike / 梯度爆炸 / 通信瓶颈等踩坑复盘
    conclusion TEXT DEFAULT '',
    related_report_id INTEGER DEFAULT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (related_report_id) REFERENCES tech_reports(id) ON DELETE SET NULL
);

-- 4. 高信噪比前沿追踪管道 (Signal Inbox / Continuous Tracking Pipeline)
CREATE TABLE IF NOT EXISTS signal_inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL, -- arXiv | Open-Tech-Report | System-Card | MLSys/Conf | Tech-Blog
    source_org TEXT NOT NULL,
    topic_tag TEXT NOT NULL, -- MoE | Hybrid-Attention | Optimizer/FP8 | Data/Mid-training | Scaling/Infra | Agentic-Pretrain
    url TEXT DEFAULT '',
    published_date TEXT DEFAULT '',
    signal_score INTEGER NOT NULL DEFAULT 4 CHECK (signal_score BETWEEN 1 AND 5),
    core_signal TEXT NOT NULL, -- 一句话核心信号提炼（或从闭源 System Card 反推的预训练信号）
    triage_status TEXT NOT NULL DEFAULT 'inbox' CHECK (triage_status IN ('inbox', 'reading', 'promoted', 'archived')),
    linked_report_id INTEGER DEFAULT NULL,
    linked_exp_id INTEGER DEFAULT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (linked_report_id) REFERENCES tech_reports(id) ON DELETE SET NULL,
    FOREIGN KEY (linked_exp_id) REFERENCES experiments(id) ON DELETE SET NULL
);

-- 5. 闭环流转与复盘活动日志表 (Closed-Loop Activity & Sync Audit Log)
CREATE TABLE IF NOT EXISTS loop_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL, -- signal_captured | promoted_to_report | promoted_to_exp | milestone_done | exp_completed | vault_exported
    entity_type TEXT NOT NULL,
    entity_id INTEGER DEFAULT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_roadmap_stage ON roadmap_items(stage, sort_order);
CREATE INDEX IF NOT EXISTS idx_signal_status ON signal_inbox(triage_status, signal_score DESC);
CREATE INDEX IF NOT EXISTS idx_reports_family ON tech_reports(model_family);
CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status, stage);
