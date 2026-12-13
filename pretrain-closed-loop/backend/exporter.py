# -*- coding: utf-8 -*-
"""
SQLite -> Git Markdown Knowledge Vault Exporter.
Completes Stage 4 of the closed loop: persisting database insights as clean,
version-controlled Markdown files ready for `git commit && git push`.
"""

import os
import re
from backend.db import BASE_DIR, now_iso


DEFAULT_VAULT_DIR = os.path.join(BASE_DIR, "knowledge-vault")


def _slugify(text, fallback):
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\-]+", "-", text.strip().lower()).strip("-")
    return cleaned[:48] if cleaned else fallback


def _inline_cell(text):
    if not text:
        return "-"
    return text.replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def export_knowledge_vault(db, vault_dir=None):
    target_dir = vault_dir or DEFAULT_VAULT_DIR
    reports_dir = os.path.join(target_dir, "reports")
    if not os.path.exists(reports_dir):
        os.makedirs(reports_dir)

    dashboard = db.get_dashboard()
    roadmap = db.list_roadmap()
    reports = db.list_reports()
    experiments = db.list_experiments()
    signals = db.list_signals()
    exported_at = now_iso()

    written_files = []

    # 1. Vault Index README.md
    index_lines = [
        "# 大模型预训练闭环知识库 (Knowledge Vault)",
        "",
        "> 自动从 SQLite 数据库导出于 `%s`。" % exported_at,
        "",
        "## 闭环总览指标",
        "",
        "- **四阶段打底进度**：`%d / %d` 已完成（`%.1f%%`）" % (
            dashboard["roadmap"]["done"],
            dashboard["roadmap"]["total"],
            dashboard["roadmap"]["progress_pct"],
        ),
        "- **6 维技术报告精读**：共 `%d` 篇（已完成 `%d` 篇，精读中 `%d` 篇）" % (
            dashboard["reports"]["total"],
            dashboard["reports"]["completed"],
            dashboard["reports"]["drafts"],
        ),
        "- **小规模消融与踩坑实验**：共 `%d` 组（完成 `%d` 组，踩坑复盘 `%d` 组，进行中 `%d` 组）" % (
            dashboard["experiments"]["total"],
            dashboard["experiments"]["completed"],
            dashboard["experiments"]["pitfalls"],
            dashboard["experiments"]["running"],
        ),
        "- **高信噪比追踪信号池**：共 `%d` 条（待分拣 `%d` 条，已闭环转化 `%d` 条）" % (
            dashboard["signals"]["total"],
            dashboard["signals"]["inbox"],
            dashboard["signals"]["promoted"],
        ),
        "",
        "## 目录导航",
        "",
        "1. [四阶段系统打底路线图](./01-roadmap.md)",
        "2. [前沿模型技术报告 6 维横向对比矩阵](./02-comparison-matrix.md)",
        "3. [预训练消融与踩坑实验日志](./03-experiments-logbook.md)",
        "4. [前沿论文与信号追踪池](./04-signal-inbox.md)",
        "5. 单篇技术报告精读卡片（`./reports/`）",
        "",
    ]
    index_path = os.path.join(target_dir, "README.md")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write("\n".join(index_lines))
    written_files.append(index_path)

    # 2. 01-roadmap.md
    status_badge = {"done": "[x]", "in_progress": "[-]", "todo": "[ ]"}
    rm_lines = ["# 四阶段预训练系统学习路线图", ""]
    current_stage = None
    for item in roadmap:
        if item["stage"] != current_stage:
            current_stage = item["stage"]
            rm_lines.append("## %s" % item["stage_name"])
            rm_lines.append("")
        mark = status_badge.get(item["status"], "[ ]")
        rm_lines.append("- %s **[%s]** %s *(掌握度: %d/5)*" % (
            mark, item["pillar"], item["title"], item["mastery_level"]
        ))
        rm_lines.append("  - 核心资料：%s%s" % (
            item["resource_name"],
            (" (%s)" % item["resource_url"]) if item["resource_url"] else "",
        ))
        rm_lines.append("  - 闭环产出标准：%s" % item["deliverable"])
        if item["study_notes"]:
            rm_lines.append("  - 学习笔记：%s" % item["study_notes"])
        rm_lines.append("")
    rm_path = os.path.join(target_dir, "01-roadmap.md")
    with open(rm_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rm_lines))
    written_files.append(rm_path)

    # 3. 02-comparison-matrix.md & individual report files
    matrix_lines = [
        "# 前沿大模型预训练 6 维横向对比矩阵",
        "",
        "| 模型系列 | 开放程度 | 1. 架构创新 | 2. 数据工程 | 3. 优化与精度 | 4. 分布式系统 | 5. Mid-training 与衔接 | 6. 核心启发 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for rep in reports:
        matrix_lines.append(
            "| **%s**<br>(%s) | `%s` | %s | %s | %s | %s | %s | %s |" % (
                _inline_cell(rep["model_family"]),
                _inline_cell(rep["release_period"]),
                _inline_cell(rep["openness_tier"]),
                _inline_cell(rep["dim_architecture"]),
                _inline_cell(rep["dim_data_pipeline"]),
                _inline_cell(rep["dim_optimization_precision"]),
                _inline_cell(rep["dim_distributed_infra"]),
                _inline_cell(rep["dim_mid_training"]),
                _inline_cell(rep["dim_takeaways"]),
            )
        )

        slug = "%02d-%s.md" % (rep["id"], _slugify(rep["model_family"], "report-%d" % rep["id"]))
        rep_path = os.path.join(reports_dir, slug)
        rep_doc = [
            "# %s" % rep["report_title"],
            "",
            "- **模型家族**：%s" % rep["model_family"],
            "- **机构**：%s | **时间**：%s | **开放层级**：`%s` | **推荐度**：`%d/5`" % (
                rep["organization"], rep["release_period"], rep["openness_tier"], rep["rating"]
            ),
            "- **原始链接**：%s" % (rep["source_url"] or "N/A"),
            "",
            "## 1. 架构创新 (Architecture & Attention / MoE)",
            rep["dim_architecture"] or "待补充",
            "",
            "## 2. 数据工程与配比 (Data Pipeline & Synthetic Curation)",
            rep["dim_data_pipeline"] or "待补充",
            "",
            "## 3. 优化器、精度与训练稳定性 (Optimization & Low-Precision)",
            rep["dim_optimization_precision"] or "待补充",
            "",
            "## 4. 分布式并行与基础设施 (Distributed Systems & MFU)",
            rep["dim_distributed_infra"] or "待补充",
            "",
            "## 5. Mid-training、长上下文与后训练衔接",
            rep["dim_mid_training"] or "待补充",
            "",
            "## 6. 核心评测结论与小规模复现启发",
            rep["dim_takeaways"] or "待补充",
            "",
        ]
        with open(rep_path, "w", encoding="utf-8") as rf:
            rf.write("\n".join(rep_doc))
        written_files.append(rep_path)

    matrix_path = os.path.join(target_dir, "02-comparison-matrix.md")
    with open(matrix_path, "w", encoding="utf-8") as f:
        f.write("\n".join(matrix_lines) + "\n")
    written_files.append(matrix_path)

    # 4. 03-experiments-logbook.md
    exp_lines = ["# 小规模预训练与消融实验日志（含踩坑复盘）", ""]
    for exp in experiments:
        exp_lines.extend([
            "## [%s] %s (`%s`)" % (exp["exp_code"], exp["title"], exp["status"]),
            "",
            "- **规模配置**：总参数 `%.1fM`（激活 `%.1fM`） | 训练语料 `%.2fB Tokens` | 比例 `%.1f Tokens/ActiveParam`" % (
                exp["model_params_m"],
                exp["active_params_m"],
                exp["tokens_b"],
                (exp["tokens_b"] * 1000.0 / exp["active_params_m"]) if exp["active_params_m"] else 0.0,
            ),
            "- **架构与系统**：`%s` | 优化器：`%s` | 精度：`%s` | 并行：`%s` (%s)" % (
                exp["architecture_spec"], exp["optimizer_spec"], exp["precision_spec"], exp["parallel_spec"], exp["hardware_spec"]
            ),
            "- **预算与指标**：算力 `%s` | 预估单卡显存 `%.1f GB` | Val Loss: `%s` | 实测 MFU: `%s`" % (
                exp["est_flops"] or "-",
                exp["est_vram_gb"] or 0.0,
                ("%.4f" % exp["val_loss"]) if exp["val_loss"] is not None else "-",
                ("%.1f%%" % exp["achieved_mfu"]) if exp["achieved_mfu"] is not None else "-",
            ),
            "- **核心假设**：%s" % exp["hypothesis"],
        ])
        if exp["pitfall_postmortem"]:
            exp_lines.append("- **踩坑与稳定性复盘**：%s" % exp["pitfall_postmortem"])
        if exp["conclusion"]:
            exp_lines.append("- **实验结论**：%s" % exp["conclusion"])
        exp_lines.append("")

    exp_path = os.path.join(target_dir, "03-experiments-logbook.md")
    with open(exp_path, "w", encoding="utf-8") as f:
        f.write("\n".join(exp_lines))
    written_files.append(exp_path)

    # 5. 04-signal-inbox.md
    sig_lines = ["# 高信噪比前沿追踪管道归档", ""]
    for sig in signals:
        sig_lines.extend([
            "### [%s] %s (`%s` | 信号分 %d/5)" % (
                sig["triage_status"].upper(), sig["title"], sig["topic_tag"], sig["signal_score"]
            ),
            "- **来源**：`%s` · %s (%s) %s" % (
                sig["source_type"], sig["source_org"], sig["published_date"], sig["url"]
            ),
            "- **核心信号提炼**：%s" % sig["core_signal"],
            "",
        ])
    sig_path = os.path.join(target_dir, "04-signal-inbox.md")
    with open(sig_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sig_lines))
    written_files.append(sig_path)

    conn = db.connect()
    try:
        db.log_event(
            conn,
            "vault_exported",
            "vault",
            len(written_files),
            "已将数据库最新知识同步导出为 %d 个 Git Markdown 文件（knowledge-vault/）" % len(written_files),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "exported_at": exported_at,
        "vault_dir": target_dir,
        "file_count": len(written_files),
        "files": [os.path.relpath(p, BASE_DIR) for p in written_files],
    }
