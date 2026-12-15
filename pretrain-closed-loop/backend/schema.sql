-- LLM Full-Lifecycle Closed-Loop Learning & Research System
-- Tracks: pretrain (预训练) | posttrain (后训练与RL) | eval_infer (评测·推理·Agent沙箱)

PRAGMA foreign_keys = ON;

-- 1. 全栈分赛道四阶段路线图与任务表 (Curriculum Roadmap Milestones)
CREATE TABLE IF NOT EXISTS roadmap_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track TEXT NOT NULL DEFAULT 'pretrain' CHECK (track IN ('pretrain', 'posttrain', 'eval_infer', 'frontier_ext')),
    stage INTEGER NOT NULL CHECK (stage IN (1, 2, 3, 4)),
    stage_name TEXT NOT NULL,
    pillar TEXT NOT NULL,
    title TEXT NOT NULL,
    resource_name TEXT NOT NULL,
    resource_url TEXT DEFAULT '',
    deliverable TEXT NOT NULL,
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
    track TEXT NOT NULL DEFAULT 'pretrain' CHECK (track IN ('pretrain', 'posttrain', 'eval_infer', 'frontier_ext')),
    model_family TEXT NOT NULL,
    report_title TEXT NOT NULL,
    organization TEXT NOT NULL,
    release_period TEXT NOT NULL,
    openness_tier TEXT NOT NULL, -- Fully-Open | Open-Weights-Report | Closed-System-Card
    source_url TEXT DEFAULT '',
    -- 统一 6 维精读拆解字段（自适应预训练 / 后训练 / 评测推理核心维度）
    dim_architecture TEXT NOT NULL DEFAULT '',           -- 1. 架构 / 算法范式 (如 Attention/MoE 或 GRPO/DPO/PagedAttention)
    dim_data_pipeline TEXT NOT NULL DEFAULT '',          -- 2. 数据与奖励信号工程 (语料配比 / SFT轨迹 / 可验证Reward规则)
    dim_optimization_precision TEXT NOT NULL DEFAULT '', -- 3. 优化、稳定性与防坍塌 (LR/FP8 或 KL/Clip-Higher/防Reward Hacking)
    dim_distributed_infra TEXT NOT NULL DEFAULT '',      -- 4. 训练-推理解耦系统与吞吐 (5D并行 或 vLLM+FSDP Rollout解耦/量化)
    dim_mid_training TEXT NOT NULL DEFAULT '',           -- 5. 跨阶段衔接与在线蒸馏 (Mid-training / Cold-Start -> RL -> 蒸馏)
    dim_takeaways TEXT NOT NULL DEFAULT '',              -- 6. 核心评测结论与单卡(H20/P800)可复现启发
    reading_status TEXT NOT NULL DEFAULT 'completed' CHECK (reading_status IN ('draft', 'in_progress', 'completed')),
    rating INTEGER NOT NULL DEFAULT 5 CHECK (rating BETWEEN 1 AND 5),
    origin_signal_id INTEGER DEFAULT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 3. 小规模训练、强化学习与评测实验记录表 (Ablation, RLVR & Eval Experiments)
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track TEXT NOT NULL DEFAULT 'pretrain' CHECK (track IN ('pretrain', 'posttrain', 'eval_infer', 'frontier_ext')),
    exp_code TEXT NOT NULL,
    title TEXT NOT NULL,
    stage INTEGER NOT NULL DEFAULT 2 CHECK (stage IN (1, 2, 3, 4)),
    hypothesis TEXT NOT NULL,
    model_params_m REAL NOT NULL DEFAULT 124.0,
    active_params_m REAL NOT NULL DEFAULT 124.0,
    tokens_b REAL NOT NULL DEFAULT 2.5,
    architecture_spec TEXT NOT NULL DEFAULT '',
    optimizer_spec TEXT NOT NULL DEFAULT 'AdamW',
    precision_spec TEXT NOT NULL DEFAULT 'BF16',
    parallel_spec TEXT NOT NULL DEFAULT 'Single/DDP',
    hardware_spec TEXT NOT NULL DEFAULT '1x H20 / P800',
    est_flops TEXT DEFAULT '',
    est_vram_gb REAL DEFAULT 0.0,
    val_loss REAL DEFAULT NULL,
    achieved_mfu REAL DEFAULT NULL,
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'running', 'completed', 'pitfall_logged')),
    pitfall_postmortem TEXT DEFAULT '',
    conclusion TEXT DEFAULT '',
    metrics_json TEXT DEFAULT '',               -- JSON array of step-by-step training dynamics (loss/grad_norm/max_logit/reward/entropy)
    related_report_id INTEGER DEFAULT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (related_report_id) REFERENCES tech_reports(id) ON DELETE SET NULL
);

-- 4. 高信噪比前沿追踪管道 (Signal Inbox / Continuous Tracking Pipeline)
CREATE TABLE IF NOT EXISTS signal_inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track TEXT NOT NULL DEFAULT 'pretrain' CHECK (track IN ('pretrain', 'posttrain', 'eval_infer', 'frontier_ext')),
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_org TEXT NOT NULL,
    topic_tag TEXT NOT NULL,
    url TEXT DEFAULT '',
    published_date TEXT DEFAULT '',
    signal_score INTEGER NOT NULL DEFAULT 4 CHECK (signal_score BETWEEN 1 AND 5),
    core_signal TEXT NOT NULL,
    triage_status TEXT NOT NULL DEFAULT 'inbox' CHECK (triage_status IN ('inbox', 'reading', 'promoted', 'archived')),
    linked_report_id INTEGER DEFAULT NULL,
    linked_exp_id INTEGER DEFAULT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (linked_report_id) REFERENCES tech_reports(id) ON DELETE SET NULL,
    FOREIGN KEY (linked_exp_id) REFERENCES experiments(id) ON DELETE SET NULL
);

-- 5. 模型训后多维测评成绩单与演进对比表 (Post-Training & Base Model Evaluation Scorecards)
CREATE TABLE IF NOT EXISTS eval_scorecards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    stage_tag TEXT NOT NULL DEFAULT 'Base-Pretrain', -- Base-Pretrain | Mid-Training | SFT | DPO | GRPO-RL
    linked_exp_code TEXT DEFAULT '',
    params_m REAL NOT NULL DEFAULT 124.0,
    val_loss REAL DEFAULT NULL,
    bpb REAL DEFAULT NULL,                      -- Bits-Per-Byte (跨词表公平无偏指标)
    mc_acc_pct REAL DEFAULT NULL,               -- Base 选项对数似然准确率 (MMLU/HellaSwag 范式)
    niah_acc_pct REAL DEFAULT NULL,             -- 长上下文大海捞针检索率
    pass_at_1 REAL DEFAULT NULL,                -- 单次贪心/采样正确率 Pass@1 (%)
    pass_at_k REAL DEFAULT NULL,                -- 多采样无偏潜力上限 Pass@8 (%)
    maj_at_k REAL DEFAULT NULL,                 -- 多数投票自洽准确率 Maj@8 (%)
    format_compliance_pct REAL DEFAULT NULL,    -- 指令/思维链格式遵循率 (%)
    decontam_overlap_pct REAL DEFAULT 0.0,      -- 13-gram 训练语料污染重叠率 (%)
    badcase_notes TEXT DEFAULT '',              -- 对齐税与典型错题抽样（可一键回流转化为新实验/信号）
    eval_source TEXT DEFAULT 'manual',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 6. 闭环流转与复盘活动日志表 (Closed-Loop Activity & Sync Audit Log)
CREATE TABLE IF NOT EXISTS loop_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id INTEGER DEFAULT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_roadmap_track_stage ON roadmap_items(track, stage, sort_order);
CREATE INDEX IF NOT EXISTS idx_signal_track_status ON signal_inbox(track, triage_status, signal_score DESC);
CREATE INDEX IF NOT EXISTS idx_reports_track ON tech_reports(track, model_family);
CREATE INDEX IF NOT EXISTS idx_experiments_track_status ON experiments(track, status, stage);
