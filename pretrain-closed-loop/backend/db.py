# -*- coding: utf-8 -*-
"""
SQLite Database Layer & Closed-Loop Workflow Operations.
Compatible with Python 3.6+ standard library (zero external dependencies).
"""

import os
import sqlite3
import threading
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "pretrain_hub.db")

_DB_LOCK = threading.RLock()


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

    def init_schema(self):
        with _DB_LOCK:
            with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
                schema_sql = f.read()
            conn = self.connect()
            try:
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

    def log_event(self, conn, event_type, entity_type, entity_id, summary):
        conn.execute(
            """
            INSERT INTO loop_events (event_type, entity_type, entity_id, summary, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_type, entity_type, entity_id, summary, now_iso()),
        )

    # ---------------- Dashboard & Closed-Loop Metrics ----------------
    def get_dashboard(self):
        conn = self.connect()
        try:
            roadmap_rows = conn.execute("SELECT stage, stage_name, pillar, status, mastery_level FROM roadmap_items").fetchall()
            total_tasks = len(roadmap_rows)
            done_tasks = sum(1 for r in roadmap_rows if r["status"] == "done")
            in_prog_tasks = sum(1 for r in roadmap_rows if r["status"] == "in_progress")

            stages_summary = {}
            for s in (1, 2, 3, 4):
                s_rows = [r for r in roadmap_rows if r["stage"] == s]
                s_done = sum(1 for r in s_rows if r["status"] == "done")
                s_name = s_rows[0]["stage_name"] if s_rows else "Stage %d" % s
                stages_summary[str(s)] = {
                    "stage": s,
                    "stage_name": s_name,
                    "total": len(s_rows),
                    "done": s_done,
                    "progress_pct": round((s_done * 100.0 / len(s_rows)), 1) if s_rows else 0.0,
                }

            pillars = ["Architecture", "Data", "Optimization", "Infra", "Mid-training"]
            pillar_stats = []
            for p in pillars:
                p_rows = [r for r in roadmap_rows if r["pillar"] == p]
                p_done = sum(1 for r in p_rows if r["status"] == "done")
                avg_mastery = (
                    round(sum(r["mastery_level"] for r in p_rows) / float(len(p_rows)), 2)
                    if p_rows else 0.0
                )
                pillar_stats.append({
                    "pillar": p,
                    "total": len(p_rows),
                    "done": p_done,
                    "avg_mastery": avg_mastery,
                })

            sig_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN triage_status = 'inbox' THEN 1 ELSE 0 END) AS inbox,
                    SUM(CASE WHEN triage_status = 'reading' THEN 1 ELSE 0 END) AS reading,
                    SUM(CASE WHEN triage_status = 'promoted' THEN 1 ELSE 0 END) AS promoted
                FROM signal_inbox
                """
            ).fetchone()

            rep_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN reading_status = 'completed' THEN 1 ELSE 0 END) AS completed,
                    SUM(CASE WHEN reading_status != 'completed' THEN 1 ELSE 0 END) AS drafts
                FROM tech_reports
                """
            ).fetchone()

            exp_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
                    SUM(CASE WHEN status = 'pitfall_logged' THEN 1 ELSE 0 END) AS pitfalls,
                    SUM(CASE WHEN status = 'planned' THEN 1 ELSE 0 END) AS planned
                FROM experiments
                """
            ).fetchone()

            recent_events = conn.execute(
                "SELECT * FROM loop_events ORDER BY id DESC LIMIT 12"
            ).fetchall()

            return {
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
                "recent_events": recent_events,
            }
        finally:
            conn.close()

    # ---------------- 1. Roadmap CRUD ----------------
    def list_roadmap(self, stage=None, pillar=None, status=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM roadmap_items WHERE 1=1"
            params = []
            if stage:
                sql += " AND stage = ?"
                params.append(int(stage))
            if pillar:
                sql += " AND pillar = ?"
                params.append(pillar)
            if status:
                sql += " AND status = ?"
                params.append(status)
            sql += " ORDER BY stage ASC, sort_order ASC, id ASC"
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    def create_roadmap_item(self, payload):
        ts = now_iso()
        stage = int(payload.get("stage", 1))
        stage_names = {
            1: "阶段 1：理论与极简代码打底",
            2: "阶段 2：数据工程与炼丹消融直觉",
            3: "阶段 3：超大规模分布式并行系统",
            4: "阶段 4：Mid-training 与前沿闭环沉淀",
        }
        stage_name = payload.get("stage_name") or stage_names.get(stage, "阶段 %d" % stage)
        with _DB_LOCK:
            conn = self.connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO roadmap_items (
                        stage, stage_name, pillar, title, resource_name, resource_url,
                        deliverable, status, mastery_level, study_notes, sort_order,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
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
                self.log_event(conn, "milestone_created", "roadmap", item_id, "新增路线图节点：%s" % payload["title"])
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
                conn.execute(
                    """
                    UPDATE roadmap_items
                    SET title = ?, pillar = ?, resource_name = ?, resource_url = ?,
                        deliverable = ?, status = ?, mastery_level = ?, study_notes = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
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
    def list_reports(self, openness_tier=None, query=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM tech_reports WHERE 1=1"
            params = []
            if openness_tier:
                sql += " AND openness_tier = ?"
                params.append(openness_tier)
            if query:
                like_q = "%%%s%%" % query
                sql += " AND (model_family LIKE ? OR report_title LIKE ? OR dim_architecture LIKE ? OR dim_data_pipeline LIKE ? OR dim_takeaways LIKE ?)"
                params.extend([like_q, like_q, like_q, like_q, like_q])
            sql += " ORDER BY id ASC"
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
                        model_family, report_title, organization, release_period,
                        openness_tier, source_url, dim_architecture, dim_data_pipeline,
                        dim_optimization_precision, dim_distributed_infra, dim_mid_training,
                        dim_takeaways, reading_status, rating, origin_signal_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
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
                    SET model_family = ?, report_title = ?, organization = ?, release_period = ?,
                        openness_tier = ?, source_url = ?, dim_architecture = ?, dim_data_pipeline = ?,
                        dim_optimization_precision = ?, dim_distributed_infra = ?, dim_mid_training = ?,
                        dim_takeaways = ?, reading_status = ?, rating = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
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
    def list_signals(self, triage_status=None, topic_tag=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM signal_inbox WHERE 1=1"
            params = []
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
                        title, source_type, source_org, topic_tag, url, published_date,
                        signal_score, core_signal, triage_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["title"].strip(),
                        payload.get("source_type", "arXiv"),
                        payload.get("source_org", "Research Community").strip(),
                        payload.get("topic_tag", "Architecture"),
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
                    SET title = ?, source_type = ?, source_org = ?, topic_tag = ?,
                        url = ?, published_date = ?, signal_score = ?, core_signal = ?,
                        triage_status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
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

    def promote_signal_to_report(self, sig_id):
        """
        Closed-loop transition 1:
        Promote a high-signal item from Tracking Inbox directly into a 6-Dimension Technical Report draft.
        """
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
                cur = conn.execute(
                    """
                    INSERT INTO tech_reports (
                        model_family, report_title, organization, release_period,
                        openness_tier, source_url, dim_architecture, dim_data_pipeline,
                        dim_optimization_precision, dim_distributed_infra, dim_mid_training,
                        dim_takeaways, reading_status, rating, origin_signal_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sig["source_org"] + " / " + sig["topic_tag"],
                        sig["title"],
                        sig["source_org"],
                        sig["published_date"] or ts[:7],
                        openness,
                        sig["url"],
                        "【待精读拆解 - 聚焦方向：%s】\n核心线索：%s" % (sig["topic_tag"], sig["core_signal"]),
                        "【待拆解】记录预训练 Token 规模、语料过滤与合成配比细节。",
                        "【待拆解】记录优化器、LR Schedule、低精度（BF16/FP8）与稳定性设置。",
                        "【待拆解】记录并行拓扑、KV 压缩策略与 MFU 数据。",
                        "【待拆解】记录长上下文外推、Mid-training 与后训练 RL 衔接方式。",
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
        """
        Closed-loop transition 2:
        Turn a tracked paper/signal directly into a small-scale ablation experiment plan.
        """
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                sig = conn.execute("SELECT * FROM signal_inbox WHERE id = ?", (sig_id,)).fetchone()
                if not sig:
                    return None
                cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM experiments").fetchone()
                exp_code = "EXP-%03d" % ((cnt_row["cnt"] or 0) + 1)
                cur = conn.execute(
                    """
                    INSERT INTO experiments (
                        exp_code, title, stage, hypothesis, model_params_m, active_params_m,
                        tokens_b, architecture_spec, optimizer_spec, precision_spec,
                        parallel_spec, hardware_spec, est_flops, est_vram_gb,
                        status, pitfall_postmortem, conclusion, related_report_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exp_code,
                        "小规模消融验证：%s" % sig["title"],
                        2,
                        "基于前沿信号（%s）设计 124M–350M 对照消融：%s" % (sig["topic_tag"], sig["core_signal"]),
                        150.0,
                        150.0,
                        3.0,
                        "150M Transformer (%s 对照组)" % sig["topic_tag"],
                        "AdamW / Muon 对照",
                        "BF16",
                        "DDP / FSDP",
                        "4x GPU",
                        "2.70e18 FLOPs",
                        14.5,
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
                    "闭环转化：信号《%s》已生成消融实验计划 %s" % (sig["title"], exp_code),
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

    # ---------------- 4. Ablation Experiments CRUD ----------------
    def list_experiments(self, status=None):
        conn = self.connect()
        try:
            sql = "SELECT * FROM experiments WHERE 1=1"
            params = []
            if status:
                sql += " AND status = ?"
                params.append(status)
            sql += " ORDER BY id DESC"
            return conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()

    def create_experiment(self, payload):
        ts = now_iso()
        with _DB_LOCK:
            conn = self.connect()
            try:
                cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM experiments").fetchone()
                exp_code = payload.get("exp_code") or ("EXP-%03d" % ((cnt_row["cnt"] or 0) + 1))
                val_loss = payload.get("val_loss")
                val_loss = float(val_loss) if val_loss not in (None, "") else None
                achieved_mfu = payload.get("achieved_mfu")
                achieved_mfu = float(achieved_mfu) if achieved_mfu not in (None, "") else None

                cur = conn.execute(
                    """
                    INSERT INTO experiments (
                        exp_code, title, stage, hypothesis, model_params_m, active_params_m,
                        tokens_b, architecture_spec, optimizer_spec, precision_spec,
                        parallel_spec, hardware_spec, est_flops, est_vram_gb,
                        val_loss, achieved_mfu, status, pitfall_postmortem, conclusion,
                        related_report_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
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
                        payload.get("parallel_spec", "DDP"),
                        payload.get("hardware_spec", "8x GPU"),
                        payload.get("est_flops", ""),
                        float(payload.get("est_vram_gb", 0.0)),
                        val_loss,
                        achieved_mfu,
                        payload.get("status", "planned"),
                        payload.get("pitfall_postmortem", ""),
                        payload.get("conclusion", ""),
                        payload.get("related_report_id"),
                        ts,
                        ts,
                    ),
                )
                exp_id = cur.lastrowid
                self.log_event(conn, "exp_created", "experiment", exp_id, "创建预训练消融实验 %s：%s" % (exp_code, payload["title"]))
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
                    SET title = ?, stage = ?, hypothesis = ?, model_params_m = ?, active_params_m = ?,
                        tokens_b = ?, architecture_spec = ?, optimizer_spec = ?, precision_spec = ?,
                        parallel_spec = ?, hardware_spec = ?, est_flops = ?, est_vram_gb = ?,
                        val_loss = ?, achieved_mfu = ?, status = ?, pitfall_postmortem = ?,
                        conclusion = ?, related_report_id = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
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
