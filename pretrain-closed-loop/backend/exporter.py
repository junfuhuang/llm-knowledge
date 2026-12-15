# -*- coding: utf-8 -*-
"""
SQLite -> Git Markdown Full-Lifecycle Knowledge Vault Exporter.
Exports all 3 tracks (Pre-training, Post-training & RL, Eval & Inference Systems)
into clean, structured Markdown files ready for `git commit && git push`.
"""

import json
import os
import re
from backend.db import BASE_DIR, TRACK_LABELS, now_iso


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
    evaluations = db.list_evaluations()
    exported_at = now_iso()

    written_files = []

    # 1. Vault Index README.md
    index_lines = [
        "# 大模型 100% 全景技术闭环知识库 (Full-Map LLM Knowledge Vault)",
        "",
        "> 自动从 SQLite 数据库导出于 `%s`。采用 **「三大核心主干（优先死磕） + 第四大高阶扩展版图（零盲区备查）」** 结构。" % exported_at,
        "",
        "## 四大版图进度总览",
        "",
    ]
    for trk_key in ("pretrain", "posttrain", "eval_infer", "frontier_ext"):
        ts = dashboard["tracks"].get(trk_key, {})
        index_lines.append(
            "- **%s**：路线节点 `%d / %d` (`%.1f%%`) | 6 维精读 `%d` 篇 | 实验方案 `%d` 组" % (
                ts.get("label", trk_key),
                ts.get("roadmap_done", 0),
                ts.get("roadmap_total", 0),
                ts.get("progress_pct", 0.0),
                ts.get("reports_count", 0),
                ts.get("experiments_count", 0),
            )
        )

    index_lines.extend([
        "",
        "## 全局汇总指标",
        "",
        "- **总打底任务进度**：`%d / %d` 已完成（`%.1f%%`）" % (
            dashboard["roadmap"]["done"],
            dashboard["roadmap"]["total"],
            dashboard["roadmap"]["progress_pct"],
        ),
        "- **6 维技术报告矩阵**：共 `%d` 篇（已完成 `%d` 篇，精读中 `%d` 篇）" % (
            dashboard["reports"]["total"],
            dashboard["reports"]["completed"],
            dashboard["reports"]["drafts"],
        ),
        "- **单卡与消融/RL 实验账本**：共 `%d` 组（完成 `%d` 组，踩坑复盘 `%d` 组，进行中 `%d` 组）" % (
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
    ])

    lectures_dir = os.path.join(target_dir, "lectures")
    lecture_links = []
    if os.path.isdir(lectures_dir):
        for fname in sorted(os.listdir(lectures_dir)):
            if fname.endswith(".md"):
                fpath = os.path.join(lectures_dir, fname)
                title_line = fname
                with open(fpath, "r", encoding="utf-8") as lf:
                    for raw_ln in lf:
                        if raw_ln.strip().startswith("# "):
                            title_line = raw_ln.strip().lstrip("#").strip()
                            break
                lecture_links.append("- 📖 [%s](./lectures/%s)" % (title_line, fname))

    index_lines.extend([
        "## 导师故事化深度讲义系列 (`./lectures/`)",
        "",
    ] + (lecture_links if lecture_links else ["- *随学习进度逐讲沉淀中*"]) + [
        "",
        "## 目录导航",
        "",
        "1. [全栈分赛道学习路线图（预训练 + 后训练 + 评测与推理）](./01-roadmap.md)",
        "2. [前沿技术报告 6 维横向对比矩阵](./02-comparison-matrix.md)",
        "3. [单卡 (H20/P800) 预训练、GRPO 后训练与评测实验日志](./03-experiments-logbook.md)",
        "4. [高信噪比前沿论文与信号追踪池](./04-signal-inbox.md)",
        "5. [模型训后多维测评成绩单与跨阶段演进榜](./05-evaluation-leaderboard.md)",
        "6. 单篇技术报告精读卡片（`./reports/`）",
        "",
    ])
    index_path = os.path.join(target_dir, "README.md")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write("\n".join(index_lines))
    written_files.append(index_path)

    # 2. 01-roadmap.md grouped by Track -> Stage
    status_badge = {"done": "[x]", "in_progress": "[-]", "todo": "[ ]"}
    rm_lines = ["# 大模型全栈系统学习路线图（预训练 · 后训练 · 评测与推理）", ""]
    current_track = None
    current_stage_name = None
    for item in roadmap:
        trk = item.get("track", "pretrain")
        if trk != current_track:
            current_track = trk
            current_stage_name = None
            rm_lines.append("## 赛道：%s" % TRACK_LABELS.get(trk, trk))
            rm_lines.append("")
        if item["stage_name"] != current_stage_name:
            current_stage_name = item["stage_name"]
            rm_lines.append("### %s" % current_stage_name)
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
        "# 大模型全栈技术报告 6 维横向对比矩阵",
        "",
        "| 赛道 | 模型 / 体系 | 开放程度 | 1. 架构/算法范式 | 2. 数据与奖励工程 | 3. 优化与防坍塌稳定性 | 4. 训推系统与吞吐 | 5. 阶段衔接与蒸馏 | 6. 核心复现启发 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for rep in reports:
        trk_label = TRACK_LABELS.get(rep.get("track", "pretrain"), "预训练")
        matrix_lines.append(
            "| `%s` | **%s**<br>(%s) | `%s` | %s | %s | %s | %s | %s | %s |" % (
                _inline_cell(trk_label),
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
            "- **所属赛道**：`%s` | **模型/体系**：%s" % (trk_label, rep["model_family"]),
            "- **机构**：%s | **时间**：%s | **开放层级**：`%s` | **推荐度**：`%d/5`" % (
                rep["organization"], rep["release_period"], rep["openness_tier"], rep["rating"]
            ),
            "- **原始链接**：%s" % (rep["source_url"] or "N/A"),
            "",
            "## 1. 架构 / 算法核心范式",
            rep["dim_architecture"] or "待补充",
            "",
            "## 2. 数据管线与可验证奖励工程",
            rep["dim_data_pipeline"] or "待补充",
            "",
            "## 3. 优化器、精度、KL/Clip 稳定性与防坍塌",
            rep["dim_optimization_precision"] or "待补充",
            "",
            "## 4. 分布式训练与推理引擎协同 (Infra / Rollout / MFU)",
            rep["dim_distributed_infra"] or "待补充",
            "",
            "## 5. 跨阶段衔接（Mid-training / 冷启动 / 在线策略蒸馏）",
            rep["dim_mid_training"] or "待补充",
            "",
            "## 6. 核心评测结论与单卡 (H20/P800) 可复现启发",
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
    exp_lines = ["# 全栈实验与踩坑复盘日志（预训练消融 · GRPO 强化学习 · 评测压测）", ""]
    for exp in experiments:
        trk_label = TRACK_LABELS.get(exp.get("track", "pretrain"), "预训练")
        exp_lines.extend([
            "## [%s] %s (`%s` · `%s`)" % (exp["exp_code"], exp["title"], trk_label, exp["status"]),
            "",
            "- **规模配置**：总参数 `%.1fM`（激活 `%.1fM`） | 训练/采样预算 `%.3fB Tokens`" % (
                exp["model_params_m"], exp["active_params_m"], exp["tokens_b"]
            ),
            "- **算法与系统**：`%s` | 优化/RL策略：`%s` | 精度：`%s` | 运行形态：`%s` (%s)" % (
                exp["architecture_spec"], exp["optimizer_spec"], exp["precision_spec"], exp["parallel_spec"], exp["hardware_spec"]
            ),
            "- **预算与实测指标**：预算 `%s` | 预估峰值显存 `%.1f GB` | Val Loss / Reward: `%s` | 实测 MFU / 吞吐效率: `%s`" % (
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
    sig_lines = ["# 高信噪比全栈前沿追踪管道归档", ""]
    for sig in signals:
        trk_label = TRACK_LABELS.get(sig.get("track", "pretrain"), "预训练")
        sig_lines.extend([
            "### [%s] %s (`%s` | `%s` | 信号分 %d/5)" % (
                sig["triage_status"].upper(), sig["title"], trk_label, sig["topic_tag"], sig["signal_score"]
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

    # 6. 05-evaluation-leaderboard.md
    ev_lines = [
        "# 模型训后多维测评成绩单与跨阶段演进对比榜",
        "",
        "| 模型 / Checkpoint | 阶段 | 关联实验 | BPB (↓) | 多选似然% | 大海捞针% | Pass@1 (↑) | Pass@8 (↑) | Maj@8 | 格式遵循% | 13-gram污染率 | 错题与对齐税诊断 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    fmt_num = lambda v, suf="": ("%.2f%s" % (v, suf)) if v is not None else "-"
    for ev in evaluations:
        ev_lines.append(
            "| **%s** | `%s` | `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                _inline_cell(ev["model_name"]),
                _inline_cell(ev["stage_tag"]),
                _inline_cell(ev["linked_exp_code"] or "-"),
                ("%.3f" % ev["bpb"]) if ev["bpb"] is not None else "-",
                fmt_num(ev["mc_acc_pct"], "%"),
                fmt_num(ev["niah_acc_pct"], "%"),
                fmt_num(ev["pass_at_1"], "%"),
                fmt_num(ev["pass_at_k"], "%"),
                fmt_num(ev["maj_at_k"], "%"),
                fmt_num(ev["format_compliance_pct"], "%"),
                fmt_num(ev["decontam_overlap_pct"], "%"),
                _inline_cell(ev["badcase_notes"]),
            )
        )
    ev_path = os.path.join(target_dir, "05-evaluation-leaderboard.md")
    with open(ev_path, "w", encoding="utf-8") as f:
        f.write("\n".join(ev_lines) + "\n")
    written_files.append(ev_path)

    # 7. Lossless Bidirectional JSON Snapshot (db_snapshot.json) for cross-machine Git clone recovery
    snap_path = os.path.join(target_dir, "db_snapshot.json")
    with open(snap_path, "w", encoding="utf-8") as sf:
        json.dump(db.dump_snapshot(), sf, ensure_ascii=False, indent=2)
    written_files.append(snap_path)

    conn = db.connect()
    try:
        db.log_event(
            conn,
            "vault_exported",
            "vault",
            len(written_files),
            "已将全栈知识库（预训练+后训练+评测推理）导出为 %d 个 Git Markdown 文件" % len(written_files),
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
