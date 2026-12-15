# -*- coding: utf-8 -*-
"""
SQLite Database Layer & Full-Lifecycle Closed-Loop Workflow Operations.
Supports 3 core tracks:
  - pretrain   : 预训练与 Mid-training
  - posttrain  : 后训练 (SFT / DPO / GRPO RLVR / Agentic RL / 蒸馏)
  - eval_infer : 科学评测防污染、高效推理引擎与 Agent 沙箱系统
Includes non-destructive in-place schema migration for existing SQLite databases.
"""

import os
import sqlite3
import threading
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "pretrain_hub.db")

_DB_LOCK = threading.RLock()

TRACK_LABELS = {
    "pretrain": "① 预训练 & Mid-training [核心主干]",
    "posttrain": "② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]",
    "eval_infer": "③ 评测防污染 · 推理加速 · Agent沙箱 [核心主干]",
    "frontier_ext": "④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩",
}


def now_iso():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _dict_factory(cursor, row):
    result = {}
    for idx, col in enumerate(cursor.description):
        result[col[0]] = row[idx]
    return result


class PretrainDatabase(object):
    def __init__(self, db_path=None):
        self.db_path = db_path or os.environ.get("PRETRAIN_DB_PATH") or DEFAULT_DB_PATH
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
        self.init_schema()

    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = _dict_factory
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _migrate_existing_tables(self, conn):
        """Non-destructively add new columns to existing SQLite tables before running DDL."""
        for tbl in ("roadmap_items", "tech_reports", "experiments", "signal_inbox"):
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
            ).fetchone()
            if not exists:
                continue
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(%s)" % tbl).fetchall()]
            if "track" not in cols:
                conn.execute(
                    "ALTER TABLE %s ADD COLUMN track TEXT NOT NULL DEFAULT 'pretrain'" % tbl
                )
            if tbl == "experiments" and "metrics_json" not in cols:
                conn.execute(
                    "ALTER TABLE experiments ADD COLUMN metrics_json TEXT NOT NULL DEFAULT ''"
                )

    def init_schema(self):
        with _DB_LOCK:
            with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
                schema_sql = f.read()
            conn = self.connect()
            try:
                self._migrate_existing_tables(conn)
                conn.executescript(schema_sql)
                conn.commit()
            finally:
                conn.close()

    def is_empty(self):
        conn = self.connect()
        try:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM roadmap_items").fetchone()
            return (row["cnt"] == 0)
        finally:
            conn.close()

    def has_track_data(self, track):
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM roadmap_items WHERE track = ?", (track,)
            ).fetchone()
            return (row["cnt"] or 0) > 0
        finally:
            conn.close()

    def log_event(self, conn, event_type, entity_type, entity_id, summary):
        conn.execute(
            """
            INSERT INTO loop_events (event_type, entity_type, entity_id, summary, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_type, entity_type, entity_id, summary, now_iso()),
        )

    # ---------------- Dashboard & Closed-Loop Metrics ----------------
    def get_dashboard(self, track=None):
        conn = self.connect()
        try:
            all_roadmap_rows = conn.execute(
                "SELECT id, track, stage, stage_name, pillar, title, resource_name, resource_url, deliverable, status, mastery_level FROM roadmap_items ORDER BY stage ASC, sort_order ASC, id ASC"
            ).fetchall()

            tracks_summary = {}
            for trk, label in TRACK_LABELS.items():
                t_rows = [r for r in all_roadmap_rows if r["track"] == trk]
                t_done = sum(1 for r in t_rows if r["status"] == "done")
                t_in_prog = sum(1 for r in t_rows if r["status"] == "in_progress")
                rep_cnt = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM tech_reports WHERE track = ?", (trk,)
                ).fetchone()["cnt"]
                exp_cnt = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM experiments WHERE track = ?", (trk,)
                ).fetchone()["cnt"]
                tracks_summary[trk] = {
                    "track": trk,
                    "label": label,
                    "roadmap_total": len(t_rows),
                    "roadmap_done": t_done,
                    "roadmap_in_progress": t_in_prog,
                    "progress_pct": round((t_done * 100.0 / len(t_rows)), 1) if t_rows else 0.0,
                    "reports_count": rep_cnt,
                    "experiments_count": exp_cnt,
                }

            roadmap_rows = [r for r in all_roadmap_rows if (not track or r["track"] == track)]
            total_tasks = len(roadmap_rows)
            done_tasks = sum(1 for r in roadmap_rows if r["status"] == "done")
            in_prog_tasks = sum(1 for r in roadmap_rows if r["status"] == "in_progress")

            # Next actionable items for focused track mode
            next_actions = [r for r in roadmap_rows if r["status"] in ("in_progress", "todo")][:4]

            stages_summary = {}
            default_stage_titles = {
                1: "Stage 1 · 基础原理与冷启动打底 (Pretrain手写组件 / SFT指令微调 / 评测基准)",
                2: "Stage 2 · 数据与对齐核心 (FineWeb&消融 / DPO偏好对齐 / 推理引擎KV优化)",
                3: "Stage 3 · 规模化与强化学习核心 (5D分布式并行 / GRPO可验证RL / Agent沙箱)",
                4: "Stage 4 · 前沿融合与闭环飞轮 (Mid-training / Agentic RL&在线蒸馏 / 安全红队)",
            }
            for s in (1, 2, 3, 4):
                s_rows = [r for r in roadmap_rows if r["stage"] == s]
                s_done = sum(1 for r in s_rows if r["status"] == "done")
                s_title = (
                    (s_rows[0]["stage_name"] if s_rows else self._default_stage_name(track, s))
                    if track else default_stage_titles[s]
                )
                stages_summary[str(s)] = {
                    "stage": s,
                    "stage_name": s_title,
                    "total": len(s_rows),
                    "done": s_done,
                    "progress_pct": round((s_done * 100.0 / len(s_rows)), 1) if s_rows else 0.0,
                }

            where_trk = "WHERE track = ?" if track else ""
            trk_params = (track,) if track else ()

            pillar_rows = conn.execute(
                """
                SELECT pillar, COUNT(*) AS total,
                       SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done,
                       AVG(mastery_level) AS avg_mastery
                FROM roadmap_items
                %s
                GROUP BY pillar
                ORDER BY total DESC, pillar ASC
                """ % where_trk,
                trk_params,
            ).fetchall()
            pillar_stats = [
                {
                    "pillar": r["pillar"],
                    "total": r["total"],
                    "done": r["done"] or 0,
                    "avg_mastery": round(float(r["avg_mastery"] or 0.0), 2),
                }
                for r in pillar_rows
            ]

            sig_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN triage_status = 'inbox' THEN 1 ELSE 0 END) AS inbox,
                    SUM(CASE WHEN triage_status = 'reading' THEN 1 ELSE 0 END) AS reading,
                    SUM(CASE WHEN triage_status = 'promoted' THEN 1 ELSE 0 END) AS promoted
                FROM signal_inbox %s
                """ % where_trk,
                trk_params,
            ).fetchone()

            rep_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN reading_status = 'completed' THEN 1 ELSE 0 END) AS completed,
                    SUM(CASE WHEN reading_status != 'completed' THEN 1 ELSE 0 END) AS drafts
                FROM tech_reports %s
                """ % where_trk,
                trk_params,
            ).fetchone()

            exp_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
                    SUM(CASE WHEN status = 'pitfall_logged' THEN 1 ELSE 0 END) AS pitfalls,
                    SUM(CASE WHEN status = 'planned' THEN 1 ELSE 0 END) AS planned
                FROM experiments %s
                """ % where_trk,
                trk_params,
            ).fetchone()

            eval_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    MAX(pass_at_1) AS best_pass1,
                    MIN(bpb) AS best_bpb
                FROM eval_scorecards
                """
            ).fetchone()

            next_exps = conn.execute(
                """
                SELECT id, track, exp_code, title, hardware_spec, est_vram_gb, status
                FROM experiments %s
                ORDER BY
                    CASE WHEN exp_code LIKE 'SGPU-%%' OR exp_code LIKE 'POST-%%' OR exp_code LIKE 'EVAL-%%' OR exp_code LIKE 'EXT-%%' THEN 0 ELSE 1 END ASC,
                    CASE status WHEN 'running' THEN 0 WHEN 'planned' THEN 1 ELSE 2 END ASC,
                    stage ASC, id ASC
                LIMIT 3
                """ % where_trk,
                trk_params,
            ).fetchall()

            recent_events = conn.execute(
                "SELECT * FROM loop_events ORDER BY id DESC LIMIT 14"
            ).fetchall()

            return {
                "active_track": track or "",
                "tracks": tracks_summary,
                "next_actions": next_actions,
                "next_experiments": next_exps,
                "roadmap": {
                    "total": total_tasks,
                    "done": done_tasks,
                    "in_progress": in_prog_tasks,
                    "progress_pct": round((done_tasks * 100.0 / total_tasks), 1) if total_tasks else 0.0,
                    "stages": stages_summary,
                    "pillars": pillar_stats,
                },
                "signals": {
                    "total": sig_counts["total"] or 0,
                    "inbox": sig_counts["inbox"] or 0,
                    "reading": sig_counts["reading"] or 0,
                    "promoted": sig_counts["promoted"] or 0,
                },
                "reports": {
                    "total": rep_counts["total"] or 0,
                    "completed": rep_counts["completed"] or 0,
                    "drafts": rep_counts["drafts"] or 0,
                },
                "experiments": {
                    "total": exp_counts["total"] or 0,
                    "completed": exp_counts["completed"] or 0,
                    "running": exp_counts["running"] or 0,
                    "pitfalls": exp_counts["pitfalls"] or 0,
                    "planned": exp_counts["planned"] or 0,
                },
                "evaluations": {
                    "total": eval_counts["total"] or 0,
                    "best_pass1": eval_counts["best_pass1"],
                    "best_bpb": eval_counts["best_bpb"],
                },
                "recent_events": recent_events,
            }
        finally:
            conn.close()

    # ---------------- 1. Roadmap CRUD ----------------
    def list_roadmap(self, track=None, stage=None, pillar=None, status=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM roadmap_items WHERE 1=1"
            params = []
            if track:
                sql += " AND track = ?"
                params.append(track)
            if stage:
                sql += " AND stage = ?"
                params.append(int(stage))
            if pillar:
                sql += " AND pillar = ?"
                params.append(pillar)
            if status:
                sql += " AND status = ?"
                params.append(status)
            sql += " ORDER BY CASE track WHEN 'pretrain' THEN 0 WHEN 'posttrain' THEN 1 WHEN 'eval_infer' THEN 2 ELSE 3 END, stage ASC, sort_order ASC, id ASC"
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    def _default_stage_name(self, track, stage):
        names = {
            ("pretrain", 1): "预训练 · 阶段 1：理论与极简代码打底",
            ("pretrain", 2): "预训练 · 阶段 2：数据工程与炼丹消融直觉",
            ("pretrain", 3): "预训练 · 阶段 3：超大规模分布式并行系统",
            ("pretrain", 4): "预训练 · 阶段 4：Mid-training 与前沿闭环沉淀",
            ("posttrain", 1): "后训练 · 阶段 1：SFT 指令微调与长思维链冷启动",
            ("posttrain", 2): "后训练 · 阶段 2：DPO / 在线偏好对齐与防坍塌",
            ("posttrain", 3): "后训练 · 阶段 3：可验证奖励强化学习 (GRPO / DAPO / verl)",
            ("posttrain", 4): "后训练 · 阶段 4：多步沙箱 Agentic RL 与在线策略蒸馏",
            ("eval_infer", 1): "评测与系统 · 阶段 1：科学评测基准构建与训练集去污染",
            ("eval_infer", 2): "评测与系统 · 阶段 2：高效推理引擎 (vLLM/SGLang/KV压缩/量化)",
            ("eval_infer", 3): "评测与系统 · 阶段 3：代码/工具可验证沙箱与数据回流飞轮",
            ("eval_infer", 4): "评测与系统 · 阶段 4：安全对齐、红队防注入与可解释性",
            ("frontier_ext", 1): "高阶选修 · 方向 1（横向）：原生多模态统一建模（视觉 · 语音 · 视频 · GUI）",
            ("frontier_ext", 2): "高阶选修 · 方向 2（向下）：AI 芯片微架构与 Triton/CUDA/XPU 融合算子",
            ("frontier_ext", 3): "高阶选修 · 方向 3（向上）：长程记忆工程、Agentic RAG 与测试时算力扩展",
            ("frontier_ext", 4): "高阶选修 · 方向 4（落地）：结构化剪枝蒸馏、极限低比特 QAT 与模型融合",
        }
        return names.get((track, stage), "%s · 阶段 %d" % (TRACK_LABELS.get(track, track), stage))

    def create_roadmap_item(self, payload):
        ts = now_iso()
        track = payload.get("track", "pretrain")
        stage = int(payload.get("stage", 1))
        stage_name = payload.get("stage_name") or self._default_stage_name(track, stage)
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO roadmap_items (
                        track, stage, stage_name, pillar, title, resource_name, resource_url,
                        deliverable, status, mastery_level, study_notes, sort_order,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track,
                        stage,
                        stage_name,
                        payload.get("pillar", "Architecture"),
                        payload["title"].strip(),
                        payload.get("resource_name", "自定义学习任务").strip(),
                        payload.get("resource_url", "").strip(),
                        payload.get("deliverable", "输出结构化复盘笔记或验证代码").strip(),
                        payload.get("status", "todo"),
                        int(payload.get("mastery_level", 0)),
                        payload.get("study_notes", ""),
                        int(payload.get("sort_order", 99)),
                        ts,
                        ts,
                    ),
                )
                item_id = cur.lastrowid
                self.log_event(conn, "milestone_created", "roadmap", item_id, "新增[%s]路线节点：%s" % (track, payload["title"]))
                conn.commit()
                return conn.execute("SELECT * FROM roadmap_items WHERE id = ?", (item_id,)).fetchone()
            finally:
                conn.close()

    def update_roadmap_item(self, item_id, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                existing = conn.execute("SELECT * FROM roadmap_items WHERE id = ?", (item_id,)).fetchone()
                if not existing:
                    return None
                new_status = payload.get("status", existing["status"])
                new_mastery = int(payload.get("mastery_level", existing["mastery_level"]))
                if new_status == "done" and new_mastery == 0 and "mastery_level" not in payload:
                    new_mastery = 4
                new_track = payload.get("track", existing["track"])
                new_stage = int(payload.get("stage", existing["stage"]))
                new_stage_name = payload.get("stage_name") or (
                    self._default_stage_name(new_track, new_stage)
                    if (new_track != existing["track"] or new_stage != existing["stage"])
                    else existing["stage_name"]
                )
                conn.execute(
                    """
                    UPDATE roadmap_items
                    SET track = ?, stage = ?, stage_name = ?, title = ?, pillar = ?,
                        resource_name = ?, resource_url = ?, deliverable = ?, status = ?,
                        mastery_level = ?, study_notes = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_track,
                        new_stage,
                        new_stage_name,
                        payload.get("title", existing["title"]),
                        payload.get("pillar", existing["pillar"]),
                        payload.get("resource_name", existing["resource_name"]),
                        payload.get("resource_url", existing["resource_url"]),
                        payload.get("deliverable", existing["deliverable"]),
                        new_status,
                        new_mastery,
                        payload.get("study_notes", existing["study_notes"]),
                        ts,
                        item_id,
                    ),
                )
                if existing["status"] != "done" and new_status == "done":
                    self.log_event(conn, "milestone_done", "roadmap", item_id, "完成学习里程碑：%s" % existing["title"])
                conn.commit()
                return conn.execute("SELECT * FROM roadmap_items WHERE id = ?", (item_id,)).fetchone()
            finally:
                conn.close()

    def get_roadmap_item(self, item_id):
        conn = self.connect()
        try:
            return conn.execute("SELECT * FROM roadmap_items WHERE id = ?", (item_id,)).fetchone()
        finally:
            conn.close()

    def delete_roadmap_item(self, item_id):
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute("DELETE FROM roadmap_items WHERE id = ?", (item_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ---------------- 2. Tech Reports (6-Dimension Matrix) CRUD ----------------
    def list_reports(self, track=None, openness_tier=None, query=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM tech_reports WHERE 1=1"
            params = []
            if track:
                sql += " AND track = ?"
                params.append(track)
            if openness_tier:
                sql += " AND openness_tier = ?"
                params.append(openness_tier)
            if query:
                like_q = "%%%s%%" % query
                sql += " AND (model_family LIKE ? OR report_title LIKE ? OR dim_architecture LIKE ? OR dim_data_pipeline LIKE ? OR dim_takeaways LIKE ?)"
                params.extend([like_q, like_q, like_q, like_q, like_q])
            sql += " ORDER BY CASE track WHEN 'pretrain' THEN 0 WHEN 'posttrain' THEN 1 WHEN 'eval_infer' THEN 2 ELSE 3 END, id ASC"
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    def get_report(self, report_id):
        conn = self.connect()
        try:
            return conn.execute("SELECT * FROM tech_reports WHERE id = ?", (report_id,)).fetchone()
        finally:
            conn.close()

    def create_report(self, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO tech_reports (
                        track, model_family, report_title, organization, release_period,
                        openness_tier, source_url, dim_architecture, dim_data_pipeline,
                        dim_optimization_precision, dim_distributed_infra, dim_mid_training,
                        dim_takeaways, reading_status, rating, origin_signal_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload.get("track", "pretrain"),
                        payload["model_family"].strip(),
                        payload["report_title"].strip(),
                        payload.get("organization", "").strip(),
                        payload.get("release_period", "2026").strip(),
                        payload.get("openness_tier", "Open-Weights-Report"),
                        payload.get("source_url", "").strip(),
                        payload.get("dim_architecture", ""),
                        payload.get("dim_data_pipeline", ""),
                        payload.get("dim_optimization_precision", ""),
                        payload.get("dim_distributed_infra", ""),
                        payload.get("dim_mid_training", ""),
                        payload.get("dim_takeaways", ""),
                        payload.get("reading_status", "completed"),
                        int(payload.get("rating", 5)),
                        payload.get("origin_signal_id"),
                        ts,
                        ts,
                    ),
                )
                rep_id = cur.lastrowid
                self.log_event(conn, "report_created", "report", rep_id, "沉淀 6 维技术报告拆解：%s" % payload["report_title"])
                conn.commit()
                return conn.execute("SELECT * FROM tech_reports WHERE id = ?", (rep_id,)).fetchone()
            finally:
                conn.close()

    def update_report(self, report_id, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                existing = conn.execute("SELECT * FROM tech_reports WHERE id = ?", (report_id,)).fetchone()
                if not existing:
                    return None
                conn.execute(
                    """
                    UPDATE tech_reports
                    SET track = ?, model_family = ?, report_title = ?, organization = ?, release_period = ?,
                        openness_tier = ?, source_url = ?, dim_architecture = ?, dim_data_pipeline = ?,
                        dim_optimization_precision = ?, dim_distributed_infra = ?, dim_mid_training = ?,
                        dim_takeaways = ?, reading_status = ?, rating = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        payload.get("track", existing["track"]),
                        payload.get("model_family", existing["model_family"]),
                        payload.get("report_title", existing["report_title"]),
                        payload.get("organization", existing["organization"]),
                        payload.get("release_period", existing["release_period"]),
                        payload.get("openness_tier", existing["openness_tier"]),
                        payload.get("source_url", existing["source_url"]),
                        payload.get("dim_architecture", existing["dim_architecture"]),
                        payload.get("dim_data_pipeline", existing["dim_data_pipeline"]),
                        payload.get("dim_optimization_precision", existing["dim_optimization_precision"]),
                        payload.get("dim_distributed_infra", existing["dim_distributed_infra"]),
                        payload.get("dim_mid_training", existing["dim_mid_training"]),
                        payload.get("dim_takeaways", existing["dim_takeaways"]),
                        payload.get("reading_status", existing["reading_status"]),
                        int(payload.get("rating", existing["rating"])),
                        ts,
                        report_id,
                    ),
                )
                self.log_event(conn, "report_updated", "report", report_id, "更新 6 维精读卡片：%s" % payload.get("report_title", existing["report_title"]))
                conn.commit()
                return conn.execute("SELECT * FROM tech_reports WHERE id = ?", (report_id,)).fetchone()
            finally:
                conn.close()

    def delete_report(self, report_id):
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute("DELETE FROM tech_reports WHERE id = ?", (report_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ---------------- 3. Signal Inbox & Closed-Loop Promotion ----------------
    def list_signals(self, track=None, triage_status=None, topic_tag=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM signal_inbox WHERE 1=1"
            params = []
            if track:
                sql += " AND track = ?"
                params.append(track)
            if triage_status:
                sql += " AND triage_status = ?"
                params.append(triage_status)
            if topic_tag:
                sql += " AND topic_tag = ?"
                params.append(topic_tag)
            sql += " ORDER BY CASE triage_status WHEN 'inbox' THEN 0 WHEN 'reading' THEN 1 WHEN 'promoted' THEN 2 ELSE 3 END, signal_score DESC, id DESC"
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    def create_signal(self, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO signal_inbox (
                        track, title, source_type, source_org, topic_tag, url, published_date,
                        signal_score, core_signal, triage_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload.get("track", "pretrain"),
                        payload["title"].strip(),
                        payload.get("source_type", "arXiv"),
                        payload.get("source_org", "Research Community").strip(),
                        payload.get("topic_tag", "MoE"),
                        payload.get("url", "").strip(),
                        payload.get("published_date", ts[:10]),
                        int(payload.get("signal_score", 4)),
                        payload.get("core_signal", "").strip(),
                        payload.get("triage_status", "inbox"),
                        ts,
                        ts,
                    ),
                )
                sig_id = cur.lastrowid
                self.log_event(conn, "signal_captured", "signal", sig_id, "捕获前沿追踪信号：%s" % payload["title"])
                conn.commit()
                return conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone()
            finally:
                conn.close()

    # ---------------- 6. Full JSON Snapshot Export & 100% Lossless Restore ----------------
    def dump_snapshot(self):
        conn = self.connect()
        try:
            return {
                "snapshot_version": 2,
                "exported_at": now_iso(),
                "roadmap_items": conn.execute("SELECT * FROM roadmap_items ORDER BY id ASC").fetchall(),
                "tech_reports": conn.execute("SELECT * FROM tech_reports ORDER BY id ASC").fetchall(),
                "experiments": conn.execute("SELECT * FROM experiments ORDER BY id ASC").fetchall(),
                "signal_inbox": conn.execute("SELECT * FROM signal_inbox ORDER BY id ASC").fetchall(),
                "eval_scorecards": conn.execute("SELECT * FROM eval_scorecards ORDER BY id ASC").fetchall(),
            }
        finally:
            conn.close()

    def _insert_rows_generic(self, conn, table_name, rows):
        if not rows:
            return
        valid_cols = [c["name"] for c in conn.execute("PRAGMA table_info(%s)" % table_name).fetchall()]
        for row in rows:
            cols = [c for c in valid_cols if c in row]
            placeholders = ", ".join(["?"] * len(cols))
            sql = "INSERT INTO %s (%s) VALUES (%s)" % (table_name, ", ".join(cols), placeholders)
            conn.execute(sql, tuple(row[c] for c in cols))

    def restore_snapshot(self, snap):
        if not isinstance(snap, dict) or "roadmap_items" not in snap:
            raise ValueError("Invalid snapshot JSON format")
        with _DB_LOCK:
            conn = self.connect()
            try:
                conn.execute("PRAGMA foreign_keys = OFF;")
                for tbl in ("eval_scorecards", "signal_inbox", "experiments", "tech_reports", "roadmap_items"):
                    conn.execute("DELETE FROM %s" % tbl)

                for tbl in ("roadmap_items", "tech_reports", "experiments", "signal_inbox", "eval_scorecards"):
                    self._insert_rows_generic(conn, tbl, snap.get(tbl, []))

                conn.execute("PRAGMA foreign_keys = ON;")
                self.log_event(
                    conn,
                    "snapshot_restored",
                    "system",
                    len(snap.get("roadmap_items", [])),
                    "已从 JSON 全量快照 100%% 无损恢复数据库（路线 %d 项 / 报告 %d 篇 / 实验 %d 组 / 成绩单 %d 份）" % (
                        len(snap.get("roadmap_items", [])),
                        len(snap.get("tech_reports", [])),
                        len(snap.get("experiments", [])),
                        len(snap.get("eval_scorecards", [])),
                    ),
                )
                conn.commit()
                return self.get_dashboard()
            finally:
                conn.close()

    def update_signal(self, sig_id, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                existing = conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone()
                if not existing:
                    return None
                conn.execute(
                    """
                    UPDATE signal_inbox
                    SET track = ?, title = ?, source_type = ?, source_org = ?, topic_tag = ?,
                        url = ?, published_date = ?, signal_score = ?, core_signal = ?,
                        triage_status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        payload.get("track", existing.get("track", "pretrain")),
                        payload.get("title", existing["title"]),
                        payload.get("source_type", existing["source_type"]),
                        payload.get("source_org", existing["source_org"]),
                        payload.get("topic_tag", existing["topic_tag"]),
                        payload.get("url", existing["url"]),
                        payload.get("published_date", existing["published_date"]),
                        int(payload.get("signal_score", existing["signal_score"])),
                        payload.get("core_signal", existing["core_signal"]),
                        payload.get("triage_status", existing["triage_status"]),
                        ts,
                        sig_id,
                    ),
                )
                conn.commit()
                return conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone()
            finally:
                conn.close()

    # ---------------- 6. Full JSON Snapshot Export & 100% Lossless Restore ----------------
    def dump_snapshot(self):
        conn = self.connect()
        try:
            return {
                "snapshot_version": 2,
                "exported_at": now_iso(),
                "roadmap_items": conn.execute("SELECT * FROM roadmap_items ORDER BY id ASC").fetchall(),
                "tech_reports": conn.execute("SELECT * FROM tech_reports ORDER BY id ASC").fetchall(),
                "experiments": conn.execute("SELECT * FROM experiments ORDER BY id ASC").fetchall(),
                "signal_inbox": conn.execute("SELECT * FROM signal_inbox ORDER BY id ASC").fetchall(),
                "eval_scorecards": conn.execute("SELECT * FROM eval_scorecards ORDER BY id ASC").fetchall(),
            }
        finally:
            conn.close()

    def _insert_rows_generic(self, conn, table_name, rows):
        if not rows:
            return
        valid_cols = [c["name"] for c in conn.execute("PRAGMA table_info(%s)" % table_name).fetchall()]
        for row in rows:
            cols = [c for c in valid_cols if c in row]
            placeholders = ", ".join(["?"] * len(cols))
            sql = "INSERT INTO %s (%s) VALUES (%s)" % (table_name, ", ".join(cols), placeholders)
            conn.execute(sql, tuple(row[c] for c in cols))

    def restore_snapshot(self, snap):
        if not isinstance(snap, dict) or "roadmap_items" not in snap:
            raise ValueError("Invalid snapshot JSON format")
        with _DB_LOCK:
            conn = self.connect()
            try:
                conn.execute("PRAGMA foreign_keys = OFF;")
                for tbl in ("eval_scorecards", "signal_inbox", "experiments", "tech_reports", "roadmap_items"):
                    conn.execute("DELETE FROM %s" % tbl)

                for tbl in ("roadmap_items", "tech_reports", "experiments", "signal_inbox", "eval_scorecards"):
                    self._insert_rows_generic(conn, tbl, snap.get(tbl, []))

                conn.execute("PRAGMA foreign_keys = ON;")
                self.log_event(
                    conn,
                    "snapshot_restored",
                    "system",
                    len(snap.get("roadmap_items", [])),
                    "已从 JSON 全量快照 100%% 无损恢复数据库（路线 %d 项 / 报告 %d 篇 / 实验 %d 组 / 成绩单 %d 份）" % (
                        len(snap.get("roadmap_items", [])),
                        len(snap.get("tech_reports", [])),
                        len(snap.get("experiments", [])),
                        len(snap.get("eval_scorecards", [])),
                    ),
                )
                conn.commit()
                return self.get_dashboard()
            finally:
                conn.close()

    def promote_signal_to_report(self, sig_id):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                sig = conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone()
                if not sig:
                    return None
                tier_map = {
                    "System-Card": "Closed-System-Card",
                    "Open-Tech-Report": "Open-Weights-Report",
                }
                openness = tier_map.get(sig["source_type"], "Fully-Open")
                trk = sig.get("track", "pretrain")
                cur = conn.execute(
                    """
                    INSERT INTO tech_reports (
                        track, model_family, report_title, organization, release_period,
                        openness_tier, source_url, dim_architecture, dim_data_pipeline,
                        dim_optimization_precision, dim_distributed_infra, dim_mid_training,
                        dim_takeaways, reading_status, rating, origin_signal_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trk,
                        sig["source_org"] + " / " + sig["topic_tag"],
                        sig["title"],
                        sig["source_org"],
                        sig["published_date"] or ts[:7],
                        openness,
                        sig["url"],
                        "【待精读拆解 - 方向：%s】\n核心线索：%s" % (sig["topic_tag"], sig["core_signal"]),
                        "【待拆解】记录数据构造、轨迹清洗或可验证奖励函数设计。",
                        "【待拆解】记录损失函数、优化超参、KL/Clip 稳定性与防坍塌技巧。",
                        "【待拆解】记录训练/推理引擎协同（如 vLLM+FSDP 或并行分片）与吞吐指标。",
                        "【待拆解】记录冷启动衔接、多阶段过渡或在线蒸馏机制。",
                        "来自追踪管道自动晋升：%s" % sig["core_signal"],
                        "in_progress",
                        sig["signal_score"],
                        sig_id,
                        ts,
                        ts,
                    ),
                )
                rep_id = cur.lastrowid
                conn.execute(
                    "UPDATE signal_inbox SET triage_status = 'promoted', linked_report_id = ?, updated_at = ? WHERE id = ?",
                    (rep_id, ts, sig_id),
                )
                self.log_event(
                    conn,
                    "promoted_to_report",
                    "report",
                    rep_id,
                    "闭环晋升：追踪信号《%s》已转为 6 维精读卡片 #%d" % (sig["title"], rep_id),
                )
                conn.commit()
                return {
                    "signal": conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone(),
                    "report": conn.execute("SELECT * FROM tech_reports WHERE id = ?", (rep_id,)).fetchone(),
                }
            finally:
                conn.close()

    def promote_signal_to_experiment(self, sig_id):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                sig = conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone()
                if not sig:
                    return None
                trk = sig.get("track", "pretrain")
                cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM experiments").fetchone()
                prefix = (
                    "POST" if trk == "posttrain"
                    else ("EVAL" if trk == "eval_infer" else ("EXT" if trk == "frontier_ext" else "EXP"))
                )
                exp_code = "%s-%03d" % (prefix, (cnt_row["cnt"] or 0) + 1)
                is_post = (trk in ("posttrain", "eval_infer"))
                cur = conn.execute(
                    """
                    INSERT INTO experiments (
                        track, exp_code, title, stage, hypothesis, model_params_m, active_params_m,
                        tokens_b, architecture_spec, optimizer_spec, precision_spec,
                        parallel_spec, hardware_spec, est_flops, est_vram_gb,
                        status, pitfall_postmortem, conclusion, related_report_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trk,
                        exp_code,
                        "单卡验证实验：%s" % sig["title"],
                        2,
                        "基于前沿信号（%s）在单张 H20/P800 上设计对照验证：%s" % (sig["topic_tag"], sig["core_signal"]),
                        1500.0 if is_post else 150.0,
                        1500.0 if is_post else 150.0,
                        0.05 if is_post else 3.0,
                        "Qwen3/OLMo Base (%s)" % sig["topic_tag"] if is_post else "150M Transformer (%s)" % sig["topic_tag"],
                        "GRPO / AdamW" if is_post else "AdamW / Muon",
                        "BF16",
                        "Single H20/P800 (96GB)",
                        "1x H20 96GB",
                        "Rollout + Update",
                        22.0 if is_post else 14.5,
                        "planned",
                        "",
                        "",
                        sig["linked_report_id"],
                        ts,
                        ts,
                    ),
                )
                exp_id = cur.lastrowid
                conn.execute(
                    "UPDATE signal_inbox SET triage_status = 'promoted', linked_exp_id = ?, updated_at = ? WHERE id = ?",
                    (exp_id, ts, sig_id),
                )
                self.log_event(
                    conn,
                    "promoted_to_exp",
                    "experiment",
                    exp_id,
                    "闭环转化：信号《%s》已生成实验计划 %s" % (sig["title"], exp_code),
                )
                conn.commit()
                return {
                    "signal": conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone(),
                    "experiment": conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone(),
                }
            finally:
                conn.close()

    def delete_signal(self, sig_id):
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute("DELETE FROM signal_inbox WHERE id = ?", (sig_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ---------------- 4. Ablation & RL Experiments CRUD ----------------
    def list_experiments(self, track=None, status=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM experiments WHERE 1=1"
            params = []
            if track:
                sql += " AND track = ?"
                params.append(track)
            if status:
                sql += " AND status = ?"
                params.append(status)
            sql += " ORDER BY id DESC"
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    def create_experiment(self, payload):
        ts = now_iso()
        trk = payload.get("track", "pretrain")
        with _DB_LOCK:
            conn = self.connect()
            try:
                cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM experiments").fetchone()
                prefix = (
                    "POST" if trk == "posttrain"
                    else ("EVAL" if trk == "eval_infer" else ("EXT" if trk == "frontier_ext" else "EXP"))
                )
                exp_code = payload.get("exp_code") or ("%s-%03d" % (prefix, (cnt_row["cnt"] or 0) + 1))
                val_loss = payload.get("val_loss")
                val_loss = float(val_loss) if val_loss not in (None, "") else None
                achieved_mfu = payload.get("achieved_mfu")
                achieved_mfu = float(achieved_mfu) if achieved_mfu not in (None, "") else None

                cur = conn.execute(
                    """
                    INSERT INTO experiments (
                        track, exp_code, title, stage, hypothesis, model_params_m, active_params_m,
                        tokens_b, architecture_spec, optimizer_spec, precision_spec,
                        parallel_spec, hardware_spec, est_flops, est_vram_gb,
                        val_loss, achieved_mfu, status, pitfall_postmortem, conclusion,
                        metrics_json, related_report_id, created_at, updated_at
                    ) VALUES (%s)
                    """ % ", ".join(["?"] * 24),
                    (
                        trk,
                        exp_code,
                        payload["title"].strip(),
                        int(payload.get("stage", 2)),
                        payload.get("hypothesis", "").strip(),
                        float(payload.get("model_params_m", 124.0)),
                        float(payload.get("active_params_m", payload.get("model_params_m", 124.0))),
                        float(payload.get("tokens_b", 2.5)),
                        payload.get("architecture_spec", "Dense Transformer"),
                        payload.get("optimizer_spec", "AdamW"),
                        payload.get("precision_spec", "BF16"),
                        payload.get("parallel_spec", "Single-GPU"),
                        payload.get("hardware_spec", "1x H20 96GB"),
                        payload.get("est_flops", ""),
                        float(payload.get("est_vram_gb", 0.0)),
                        val_loss,
                        achieved_mfu,
                        payload.get("status", "planned"),
                        payload.get("pitfall_postmortem", ""),
                        payload.get("conclusion", ""),
                        payload.get("metrics_json", ""),
                        payload.get("related_report_id"),
                        ts,
                        ts,
                    ),
                )
                exp_id = cur.lastrowid
                self.log_event(conn, "exp_created", "experiment", exp_id, "创建[%s]实验 %s：%s" % (trk, exp_code, payload["title"]))
                conn.commit()
                return conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
            finally:
                conn.close()

    def update_experiment(self, exp_id, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                existing = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
                if not existing:
                    return None
                val_loss = payload.get("val_loss", existing["val_loss"])
                val_loss = float(val_loss) if val_loss not in (None, "") else None
                achieved_mfu = payload.get("achieved_mfu", existing["achieved_mfu"])
                achieved_mfu = float(achieved_mfu) if achieved_mfu not in (None, "") else None
                new_status = payload.get("status", existing["status"])

                conn.execute(
                    """
                    UPDATE experiments
                    SET track = ?, title = ?, stage = ?, hypothesis = ?, model_params_m = ?, active_params_m = ?,
                        tokens_b = ?, architecture_spec = ?, optimizer_spec = ?, precision_spec = ?,
                        parallel_spec = ?, hardware_spec = ?, est_flops = ?, est_vram_gb = ?,
                        val_loss = ?, achieved_mfu = ?, status = ?, pitfall_postmortem = ?,
                        conclusion = ?, metrics_json = ?, related_report_id = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        payload.get("track", existing.get("track", "pretrain")),
                        payload.get("title", existing["title"]),
                        int(payload.get("stage", existing["stage"])),
                        payload.get("hypothesis", existing["hypothesis"]),
                        float(payload.get("model_params_m", existing["model_params_m"])),
                        float(payload.get("active_params_m", existing["active_params_m"])),
                        float(payload.get("tokens_b", existing["tokens_b"])),
                        payload.get("architecture_spec", existing["architecture_spec"]),
                        payload.get("optimizer_spec", existing["optimizer_spec"]),
                        payload.get("precision_spec", existing["precision_spec"]),
                        payload.get("parallel_spec", existing["parallel_spec"]),
                        payload.get("hardware_spec", existing["hardware_spec"]),
                        payload.get("est_flops", existing["est_flops"]),
                        float(payload.get("est_vram_gb", existing["est_vram_gb"])),
                        val_loss,
                        achieved_mfu,
                        new_status,
                        payload.get("pitfall_postmortem", existing["pitfall_postmortem"]),
                        payload.get("conclusion", existing["conclusion"]),
                        payload.get("metrics_json", existing.get("metrics_json", "")),
                        payload.get("related_report_id", existing["related_report_id"]),
                        ts,
                        exp_id,
                    ),
                )
                if existing["status"] != new_status and new_status in ("completed", "pitfall_logged"):
                    self.log_event(
                        conn,
                        "exp_completed",
                        "experiment",
                        exp_id,
                        "实验 %s 状态更新为 [%s]：%s" % (existing["exp_code"], new_status, existing["title"]),
                    )
                conn.commit()
                return conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
            finally:
                conn.close()

    def delete_experiment(self, exp_id):
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ---------------- 5. Model Evaluation Scorecards & Badcase Flywheel ----------------
    def has_evaluations(self):
        conn = self.connect()
        try:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM eval_scorecards").fetchone()
            return (row["cnt"] or 0) > 0
        finally:
            conn.close()

    def list_evaluations(self, stage_tag=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM eval_scorecards WHERE 1=1"
            params = []
            if stage_tag:
                sql += " AND stage_tag = ?"
                params.append(stage_tag)
            sql += " ORDER BY id ASC"
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    @staticmethod
    def _opt_float(val):
        if val in (None, ""):
            return None
        return float(val)

    def create_evaluation(self, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO eval_scorecards (
                        model_name, stage_tag, linked_exp_code, params_m,
                        val_loss, bpb, mc_acc_pct, niah_acc_pct,
                        pass_at_1, pass_at_k, maj_at_k, format_compliance_pct,
                        decontam_overlap_pct, badcase_notes, eval_source,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["model_name"].strip(),
                        payload.get("stage_tag", "Base-Pretrain"),
                        payload.get("linked_exp_code", "").strip(),
                        float(payload.get("params_m", 124.0)),
                        self._opt_float(payload.get("val_loss")),
                        self._opt_float(payload.get("bpb")),
                        self._opt_float(payload.get("mc_acc_pct")),
                        self._opt_float(payload.get("niah_acc_pct")),
                        self._opt_float(payload.get("pass_at_1")),
                        self._opt_float(payload.get("pass_at_k")),
                        self._opt_float(payload.get("maj_at_k")),
                        self._opt_float(payload.get("format_compliance_pct")),
                        float(payload.get("decontam_overlap_pct") or 0.0),
                        payload.get("badcase_notes", ""),
                        payload.get("eval_source", "manual"),
                        ts,
                        ts,
                    ),
                )
                ev_id = cur.lastrowid
                self.log_event(
                    conn,
                    "eval_logged",
                    "evaluation",
                    ev_id,
                    "录入模型测评成绩单：%s [%s]" % (payload["model_name"], payload.get("stage_tag", "")),
                )
                conn.commit()
                return conn.execute("SELECT * FROM eval_scorecards WHERE id = ?", (ev_id,)).fetchone()
            finally:
                conn.close()

    def update_evaluation(self, eval_id, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                existing = conn.execute("SELECT * FROM eval_scorecards WHERE id = ?", (eval_id,)).fetchone()
                if not existing:
                    return None
                conn.execute(
                    """
                    UPDATE eval_scorecards
                    SET model_name = ?, stage_tag = ?, linked_exp_code = ?, params_m = ?,
                        val_loss = ?, bpb = ?, mc_acc_pct = ?, niah_acc_pct = ?,
                        pass_at_1 = ?, pass_at_k = ?, maj_at_k = ?, format_compliance_pct = ?,
                        decontam_overlap_pct = ?, badcase_notes = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        payload.get("model_name", existing["model_name"]),
                        payload.get("stage_tag", existing["stage_tag"]),
                        payload.get("linked_exp_code", existing["linked_exp_code"]),
                        float(payload.get("params_m", existing["params_m"])),
                        self._opt_float(payload.get("val_loss", existing["val_loss"])),
                        self._opt_float(payload.get("bpb", existing["bpb"])),
                        self._opt_float(payload.get("mc_acc_pct", existing["mc_acc_pct"])),
                        self._opt_float(payload.get("niah_acc_pct", existing["niah_acc_pct"])),
                        self._opt_float(payload.get("pass_at_1", existing["pass_at_1"])),
                        self._opt_float(payload.get("pass_at_k", existing["pass_at_k"])),
                        self._opt_float(payload.get("maj_at_k", existing["maj_at_k"])),
                        self._opt_float(payload.get("format_compliance_pct", existing["format_compliance_pct"])),
                        float(payload.get("decontam_overlap_pct", existing["decontam_overlap_pct"]) or 0.0),
                        payload.get("badcase_notes", existing["badcase_notes"]),
                        ts,
                        eval_id,
                    ),
                )
                conn.commit()
                return conn.execute("SELECT * FROM eval_scorecards WHERE id = ?", (eval_id,)).fetchone()
            finally:
                conn.close()

    def delete_evaluation(self, eval_id):
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute("DELETE FROM eval_scorecards WHERE id = ?", (eval_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def promote_badcase_to_signal(self, eval_id):
        """
        Data Flywheel Closed Loop:
        Turn badcase/alignment-tax findings from an evaluation scorecard back into a tracking/iteration signal!
        """
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                ev = conn.execute("SELECT * FROM eval_scorecards WHERE id = ?", (eval_id,)).fetchone()
                if not ev:
                    return None
                trk = "pretrain" if ev["stage_tag"] in ("Base-Pretrain", "Mid-Training") else "posttrain"
                note = ev["badcase_notes"] or "评测发现 Pass@1 与 Pass@8 仍有明显差距，需针对性补充退火/RL 数据"
                cur = conn.execute(
                    """
                    INSERT INTO signal_inbox (
                        track, title, source_type, source_org, topic_tag, url, published_date,
                        signal_score, core_signal, triage_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trk,
                        "【测评错题飞轮回流】%s (%s) 专项迭代线索" % (ev["model_name"], ev["stage_tag"]),
                        "Eval-Flywheel",
                        "Local Eval Scorecard #%d" % eval_id,
                        "Badcase-Flywheel",
                        "",
                        ts[:10],
                        5,
                        "来自测评成绩单 #%d (%s) 的问题诊断：%s" % (eval_id, ev["linked_exp_code"] or ev["stage_tag"], note),
                        "inbox",
                        ts,
                        ts,
                    ),
                )
                sig_id = cur.lastrowid
                self.log_event(
                    conn,
                    "badcase_flywheel",
                    "signal",
                    sig_id,
                    "数据飞轮闭环：模型《%s》的测评错题诊断已回流至追踪池 #%d 驱动下一轮迭代" % (ev["model_name"], sig_id),
                )
                conn.commit()
                return conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone()
            finally:
                conn.close()

    # ---------------- 6. Full JSON Snapshot Export & 100% Lossless Restore ----------------
    def dump_snapshot(self):
        conn = self.connect()
        try:
            return {
                "snapshot_version": 2,
                "exported_at": now_iso(),
                "roadmap_items": conn.execute("SELECT * FROM roadmap_items ORDER BY id ASC").fetchall(),
                "tech_reports": conn.execute("SELECT * FROM tech_reports ORDER BY id ASC").fetchall(),
                "experiments": conn.execute("SELECT * FROM experiments ORDER BY id ASC").fetchall(),
                "signal_inbox": conn.execute("SELECT * FROM signal_inbox ORDER BY id ASC").fetchall(),
                "eval_scorecards": conn.execute("SELECT * FROM eval_scorecards ORDER BY id ASC").fetchall(),
            }
        finally:
            conn.close()

    def _insert_rows_generic(self, conn, table_name, rows):
        if not rows:
            return
        valid_cols = [c["name"] for c in conn.execute("PRAGMA table_info(%s)" % table_name).fetchall()]
        for row in rows:
            cols = [c for c in valid_cols if c in row]
            placeholders = ", ".join(["?"] * len(cols))
            sql = "INSERT INTO %s (%s) VALUES (%s)" % (table_name, ", ".join(cols), placeholders)
            conn.execute(sql, tuple(row[c] for c in cols))

    def restore_snapshot(self, snap):
        if not isinstance(snap, dict) or "roadmap_items" not in snap:
            raise ValueError("Invalid snapshot JSON format")
        with _DB_LOCK:
            conn = self.connect()
            try:
                conn.execute("PRAGMA foreign_keys = OFF;")
                for tbl in ("eval_scorecards", "signal_inbox", "experiments", "tech_reports", "roadmap_items"):
                    conn.execute("DELETE FROM %s" % tbl)

                for tbl in ("roadmap_items", "tech_reports", "experiments", "signal_inbox", "eval_scorecards"):
                    self._insert_rows_generic(conn, tbl, snap.get(tbl, []))

                conn.execute("PRAGMA foreign_keys = ON;")
                self.log_event(
                    conn,
                    "snapshot_restored",
                    "system",
                    len(snap.get("roadmap_items", [])),
                    "已从 JSON 全量快照 100%% 无损恢复数据库（路线 %d 项 / 报告 %d 篇 / 实验 %d 组 / 成绩单 %d 份）" % (
                        len(snap.get("roadmap_items", [])),
                        len(snap.get("tech_reports", [])),
                        len(snap.get("experiments", [])),
                        len(snap.get("eval_scorecards", [])),
                    ),
                )
                conn.commit()
                return self.get_dashboard()
            finally:
                conn.close()
