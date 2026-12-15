#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-threaded HTTP + REST API Server for the Full-Lifecycle LLM Closed-Loop System.
Covers Pre-training, Post-training (SFT/DPO/GRPO), and Evaluation/Inference Systems.
Zero external dependencies (Python 3.6+ with built-in SQLite3).
"""

import argparse
import json
import mimetypes
import os
import re
import socketserver
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.db import PretrainDatabase
from backend.exporter import DEFAULT_VAULT_DIR, export_knowledge_vault
from backend.seed_data import seed_if_empty
from backend.tutorials import build_roadmap_tutorial, read_source_slice

FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")


def compute_pretrain_estimate(params):
    """CS336 & Ultra-Scale Playbook Pre-training Resource & Scaling Estimator."""
    total_params_m = max(1.0, float(params.get("total_params_m", 350.0)))
    active_params_m = max(1.0, min(total_params_m, float(params.get("active_params_m", total_params_m))))
    tokens_b = max(0.01, float(params.get("tokens_b", 7.0)))
    precision = params.get("precision", "BF16")
    optimizer = params.get("optimizer", "AdamW")
    zero_stage = int(params.get("zero_stage", 2))
    num_gpus = max(1, int(params.get("num_gpus", 1)))
    gpu_peak_tflops = max(1.0, float(params.get("gpu_peak_tflops", 148.0)))
    mfu_pct = max(5.0, min(85.0, float(params.get("mfu_pct", 45.0))))
    micro_batch = max(1, int(params.get("micro_batch", 4)))
    seq_len = max(128, int(params.get("seq_len", 4096)))
    act_ckpt = bool(params.get("activation_checkpointing", True))

    n_total = total_params_m * 1e6
    n_active = active_params_m * 1e6
    d_tokens = tokens_b * 1e9

    total_flops = 6.0 * n_active * d_tokens
    effective_tflops_per_gpu = gpu_peak_tflops * (mfu_pct / 100.0)
    cluster_flops_per_sec = num_gpus * effective_tflops_per_gpu * 1e12
    wall_seconds = total_flops / cluster_flops_per_sec
    wall_hours = wall_seconds / 3600.0
    gpu_hours = wall_hours * num_gpus

    weight_bytes_per_param = 1.0 if precision == "FP8" else 2.0
    grad_bytes_per_param = 2.0
    opt_bytes_per_param = 8.0 if optimizer == "Muon" else 12.0

    weights_gb = (n_total * weight_bytes_per_param) / (1024.0 ** 3)
    grads_gb = (n_total * grad_bytes_per_param) / (1024.0 ** 3)
    opt_gb = (n_total * opt_bytes_per_param) / (1024.0 ** 3)

    if zero_stage == 1:
        opt_gb /= num_gpus
    elif zero_stage == 2:
        opt_gb /= num_gpus
        grads_gb /= num_gpus
    elif zero_stage >= 3:
        opt_gb /= num_gpus
        grads_gb /= num_gpus
        weights_gb /= num_gpus

    approx_hidden = max(512.0, (n_active / 144.0) ** 0.35 * 128.0)
    approx_layers = max(12.0, round((total_params_m / 25.0) ** 0.35 * 10.0))
    act_bytes = micro_batch * seq_len * approx_hidden * approx_layers * (4.0 if act_ckpt else 16.0)
    activations_gb = act_bytes / (1024.0 ** 3)
    overhead_gb = 1.5
    per_gpu_vram_gb = weights_gb + grads_gb + opt_gb + activations_gb + overhead_gb

    tokens_per_active_param = d_tokens / n_active
    if tokens_per_active_param < 15:
        regime = "欠训练区间 (<15x)：适合打通管线或语法快速验证，未达 Chinchilla 算力最优（~20x）"
    elif tokens_per_active_param <= 35:
        regime = "Chinchilla 算力最优区间 (~20x)：适合同算力预算下的公平架构/优化器消融实验"
    elif tokens_per_active_param <= 300:
        regime = "现代推理友好过训练区间 (35x–300x)：工业界中等模型主流配比，兼顾训练成本与部署吞吐"
    else:
        regime = "重度推理最优过训练区间 (>300x)：类似 Qwen3 / SmolLM 小模型高密度路线，需严防数据重复退化"

    return {
        "total_flops_sci": "%.2e FLOPs" % total_flops,
        "tokens_per_active_param": round(tokens_per_active_param, 1),
        "scaling_regime": regime,
        "wall_hours": round(wall_hours, 2),
        "wall_days": round(wall_hours / 24.0, 2),
        "gpu_hours": round(gpu_hours, 1),
        "vram_per_gpu_gb": round(per_gpu_vram_gb, 2),
        "vram_breakdown_gb": {
            "weights": round(weights_gb, 2),
            "gradients": round(grads_gb, 2),
            "optimizer_states": round(opt_gb, 2),
            "activations": round(activations_gb, 2),
            "runtime_overhead": round(overhead_gb, 2),
        },
    }


def compute_posttrain_estimate(params):
    """
    Post-training & RLVR (SFT / DPO / GRPO) VRAM & Rollout-vs-Update Time Estimator.
    Explicitly models Policy + Reference weights, LoRA vs Full-Param, Group Rollout G,
    KV Cache footprint, and Memory-Bandwidth-Bound Generation (H20 4.0TB/s vs P800 2.4TB/s).
    """
    algo = params.get("algo", "GRPO")              # SFT | DPO | GRPO
    tuning_mode = params.get("tuning_mode", "Full") # Full | LoRA
    model_params_b = max(0.1, float(params.get("model_params_b", 4.0)))
    num_prompts = max(10, int(params.get("num_prompts", 2000)))
    group_size = max(1, int(params.get("group_size", 8))) if algo == "GRPO" else (2 if algo == "DPO" else 1)
    max_seq_len = max(256, int(params.get("max_seq_len", 4096)))
    rollout_batch_prompts = max(1, int(params.get("rollout_batch_prompts", 8)))
    hw_preset = params.get("hw_preset", "H20_BF16")

    hw_table = {
        "H20_BF16": {"name": "1x NVIDIA H20 (96G · 公司借卡 ¥0)", "tflops": 148.0, "bw_tbs": 4.0, "vram": 96.0, "gpus": 1, "price_cny": 0.0, "rollout_fp8": False},
        "H20_FP8":  {"name": "1x NVIDIA H20 (96G · FP8 Rollout ¥0)", "tflops": 296.0, "bw_tbs": 4.0, "vram": 96.0, "gpus": 1, "price_cny": 0.0, "rollout_fp8": True},
        "P800_BF16": {"name": "1x 昆仑芯 P800 (96G · 公司借卡 ¥0)", "tflops": 345.0, "bw_tbs": 2.4, "vram": 96.0, "gpus": 1, "price_cny": 0.0, "rollout_fp8": False},
        "RENT_4X4090_FSDP": {"name": "租用 4x RTX 4090 (4x24G FSDP · ~¥8/h)", "tflops": 660.0, "bw_tbs": 4.0, "vram": 24.0, "gpus": 4, "price_cny": 8.0, "rollout_fp8": False},
        "RENT_4X3090_FSDP": {"name": "租用 4x RTX 3090 (4x24G FSDP · ~¥5/h)", "tflops": 284.0, "bw_tbs": 3.7, "vram": 24.0, "gpus": 4, "price_cny": 5.0, "rollout_fp8": False},
    }
    hw = hw_table.get(hw_preset, hw_table["H20_BF16"])
    n_gpus = float(hw.get("gpus", 1))

    n_params = model_params_b * 1e9
    trainable_ratio = 0.025 if tuning_mode == "LoRA" else 1.0  # LoRA ~2.5% trainable parameters

    # 1. Weights & Reference Model Memory (FSDP shards across n_gpus when n_gpus > 1)
    policy_weights_gb = ((n_params * 2.0) / (1024.0 ** 3)) / n_gpus
    # In Full-Param DPO/GRPO without offloading, a frozen BF16/FP8 Reference Model is held;
    # In LoRA mode, disabling adapter exposes the base model directly as Reference (0 extra GB!).
    if algo in ("DPO", "GRPO") and tuning_mode == "Full":
        ref_bytes = 1.0 if hw["rollout_fp8"] else 2.0
        ref_weights_gb = ((n_params * ref_bytes) / (1024.0 ** 3)) / n_gpus
    else:
        ref_weights_gb = 0.0

    # 2. Gradients & Optimizer States (only on trainable parameters, FSDP-sharded on multi-GPU)
    grads_gb = ((n_params * trainable_ratio * 2.0) / (1024.0 ** 3)) / n_gpus
    opt_gb = ((n_params * trainable_ratio * 12.0) / (1024.0 ** 3)) / n_gpus

    # 3. KV Cache (modern GQA + PagedAttention ~36KB/tok per B params, ~55% avg page occupancy)
    kv_bytes_per_tok = model_params_b * 36000.0 * (0.5 if hw["rollout_fp8"] else 1.0)
    concurrent_seqs = (rollout_batch_prompts * group_size) if algo == "GRPO" else 4
    kv_and_act_gb = ((concurrent_seqs * (max_seq_len * 0.55) * kv_bytes_per_tok) / (1024.0 ** 3)) / n_gpus + (model_params_b * 0.75 / max(1.0, n_gpus * 0.5))
    overhead_gb = 2.0

    total_vram_gb = policy_weights_gb + ref_weights_gb + grads_gb + opt_gb + kv_and_act_gb + overhead_gb

    # 4. Time Split: Rollout Generation vs Policy Forward/Backward Update
    total_tokens = float(num_prompts * group_size * max_seq_len)
    if algo == "GRPO":
        # Autoregressive decode reads BOTH model weights AND active KV Cache from HBM each step
        weight_footprint_bytes = n_params * (1.0 if hw["rollout_fp8"] else 2.0)
        active_kv_bytes = concurrent_seqs * (max_seq_len * 0.5) * kv_bytes_per_tok
        bytes_read_per_step = weight_footprint_bytes + active_kv_bytes
        step_per_sec = (hw["bw_tbs"] * 1e12 * 0.58) / bytes_read_per_step
        # Synchronous GRPO batch waits for the longest max_seq_len CoT straggler (~22% effective batch occupancy)
        gen_tok_per_sec = step_per_sec * concurrent_seqs * 0.22
        gen_tokens = total_tokens * 0.75
        rollout_hours = (gen_tokens / max(1.0, gen_tok_per_sec)) / 3600.0
        update_flops = 8.0 * n_params * total_tokens
    elif algo == "DPO":
        rollout_hours = 0.0
        # Policy forward/backward + Ref forward (~8 * N * D FLOPs)
        update_flops = 8.0 * n_params * total_tokens
    else:
        rollout_hours = 0.0
        update_flops = 6.0 * n_params * total_tokens

    update_hours = (update_flops / (hw["tflops"] * 0.42 * 1e12)) / 3600.0
    total_hours = rollout_hours + update_hours
    rollout_share_pct = round((rollout_hours * 100.0 / total_hours), 1) if total_hours > 0 else 0.0
    est_cost_cny = round(total_hours * float(hw.get("price_cny", 0.0)), 1)

    safety_margin = 2.0 if hw["vram"] <= 24.0 else 4.0
    fit_ok = total_vram_gb <= (hw["vram"] - safety_margin)
    if not fit_ok:
        advice = "显存预警 (单卡 %.1fG > %.0fG 上限)：建议切换为 LoRA 模式（立刻省去 Reference 模型与 97%% 优化器显存），或在 verl 中开启 FSDP + Ref CPU Offload！" % (
            total_vram_gb, hw["vram"]
        )
    elif n_gpus > 1:
        advice = "%s 单卡峰值 %.1fG ≤ %.0fG！整轮实验约 %.2f 小时，按时租用预计花费约 ¥%.1f（跑完切记立刻无卡关机）。" % (
            hw["name"], total_vram_gb, hw["vram"], total_hours, est_cost_cny
        )
    elif algo == "GRPO" and rollout_share_pct >= 65.0:
        advice = "典型 RLVR 瓶颈诊断：采样生成占总耗时 %.0f%%！优先用 H20 (4.0TB/s 带宽 + FP8 vLLM Prefix Caching) 可大幅压缩单次借卡时长。" % rollout_share_pct
    else:
        advice = "96GB 单卡完全装得下（余量 %.1f GB）！单次借卡约 %.2f 小时即可跑完完整实验。" % (
            hw["vram"] - total_vram_gb, total_hours
        )

    return {
        "algo": algo,
        "tuning_mode": tuning_mode,
        "hw_name": hw["name"],
        "card_vram_limit_gb": hw["vram"],
        "est_cost_cny": est_cost_cny,
        "total_tokens_m": round(total_tokens / 1e6, 1),
        "total_hours": round(total_hours, 2),
        "rollout_hours": round(rollout_hours, 2),
        "update_hours": round(update_hours, 2),
        "rollout_share_pct": rollout_share_pct,
        "vram_per_gpu_gb": round(total_vram_gb, 2),
        "fit_96gb": fit_ok,
        "diagnosis": advice,
        "vram_breakdown_gb": {
            "policy_weights": round(policy_weights_gb, 2),
            "ref_weights": round(ref_weights_gb, 2),
            "gradients_and_opt": round(grads_gb + opt_gb, 2),
            "kv_cache_and_act": round(kv_and_act_gb, 2),
            "runtime_overhead": round(overhead_gb, 2),
        },
    }


class ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(db):
    class RequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            try:
                sys.stdout.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))
                sys.stdout.flush()
            except (BrokenPipeError, OSError):
                pass

        def _send_json(self, status_code, data):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_OPTIONS(self):
            self._send_json(200, {"ok": True})

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path == "/api/health":
                    return self._send_json(200, {"ok": True, "db_path": db.db_path})

                if path == "/api/dashboard":
                    return self._send_json(200, db.get_dashboard(track=qs.get("track", [None])[0]))

                if path == "/api/roadmap":
                    items = db.list_roadmap(
                        track=qs.get("track", [None])[0],
                        stage=qs.get("stage", [None])[0],
                        pillar=qs.get("pillar", [None])[0],
                        status=qs.get("status", [None])[0],
                    )
                    return self._send_json(200, {"items": items})

                m_tut = re.match(r"^/api/tutorial/roadmap/(\d+)$", path)
                if m_tut:
                    rm_item = db.get_roadmap_item(int(m_tut.group(1)))
                    if not rm_item:
                        return self._send_json(404, {"error": "Roadmap item not found"})
                    tut = build_roadmap_tutorial(rm_item)
                    first_code = None
                    if tut.get("code_tabs"):
                        ct = tut["code_tabs"][0]
                        first_code = read_source_slice(ct["file"], ct["start"], ct["end"])
                    return self._send_json(200, {"item": rm_item, "tutorial": tut, "initial_code": first_code})

                if path == "/api/source":
                    fkey = qs.get("file", ["pretrain.py"])[0]
                    s_line = int(qs.get("start", ["1"])[0])
                    e_line = int(qs.get("end", ["9999"])[0])
                    return self._send_json(200, read_source_slice(fkey, s_line, e_line))

                if path == "/api/reports":
                    items = db.list_reports(
                        track=qs.get("track", [None])[0],
                        openness_tier=qs.get("openness_tier", [None])[0],
                        query=qs.get("q", [None])[0],
                    )
                    return self._send_json(200, {"items": items})

                m_rep = re.match(r"^/api/reports/(\d+)$", path)
                if m_rep:
                    rep = db.get_report(int(m_rep.group(1)))
                    if not rep:
                        return self._send_json(404, {"error": "Report not found"})
                    return self._send_json(200, rep)

                if path == "/api/signals":
                    items = db.list_signals(
                        track=qs.get("track", [None])[0],
                        triage_status=qs.get("triage_status", [None])[0],
                        topic_tag=qs.get("topic_tag", [None])[0],
                    )
                    return self._send_json(200, {"items": items})

                if path == "/api/experiments":
                    items = db.list_experiments(
                        track=qs.get("track", [None])[0],
                        status=qs.get("status", [None])[0],
                    )
                    return self._send_json(200, {"items": items})

                if path == "/api/evaluations":
                    items = db.list_evaluations(stage_tag=qs.get("stage_tag", [None])[0])
                    return self._send_json(200, {"items": items})

                if path == "/api/snapshot":
                    return self._send_json(200, db.dump_snapshot())

                if path.startswith("/api/"):
                    return self._send_json(404, {"error": "Unknown API endpoint: %s" % path})

                return self._serve_static(path)
            except Exception as exc:
                traceback.print_exc()
                return self._send_json(500, {"error": str(exc)})

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                payload = self._read_json()

                if path == "/api/roadmap":
                    if not payload.get("title"):
                        return self._send_json(400, {"error": "title is required"})
                    return self._send_json(201, db.create_roadmap_item(payload))

                if path == "/api/reports":
                    if not payload.get("model_family") or not payload.get("report_title"):
                        return self._send_json(400, {"error": "model_family and report_title are required"})
                    return self._send_json(201, db.create_report(payload))

                if path == "/api/signals":
                    if not payload.get("title") or not payload.get("core_signal"):
                        return self._send_json(400, {"error": "title and core_signal are required"})
                    return self._send_json(201, db.create_signal(payload))

                m_prom_rep = re.match(r"^/api/signals/(\d+)/promote-report$", path)
                if m_prom_rep:
                    res = db.promote_signal_to_report(int(m_prom_rep.group(1)))
                    if not res:
                        return self._send_json(404, {"error": "Signal not found"})
                    return self._send_json(201, res)

                m_prom_exp = re.match(r"^/api/signals/(\d+)/promote-experiment$", path)
                if m_prom_exp:
                    res = db.promote_signal_to_experiment(int(m_prom_exp.group(1)))
                    if not res:
                        return self._send_json(404, {"error": "Signal not found"})
                    return self._send_json(201, res)

                if path == "/api/experiments":
                    if not payload.get("title"):
                        return self._send_json(400, {"error": "title is required"})
                    return self._send_json(201, db.create_experiment(payload))

                if path == "/api/evaluations":
                    if not payload.get("model_name"):
                        return self._send_json(400, {"error": "model_name is required"})
                    return self._send_json(201, db.create_evaluation(payload))

                m_fly = re.match(r"^/api/evaluations/(\d+)/flywheel-signal$", path)
                if m_fly:
                    sig = db.promote_badcase_to_signal(int(m_fly.group(1)))
                    if not sig:
                        return self._send_json(404, {"error": "Evaluation scorecard not found"})
                    return self._send_json(201, {"signal": sig})

                if path == "/api/calculator/estimate":
                    return self._send_json(200, compute_pretrain_estimate(payload))

                if path == "/api/calculator/posttrain":
                    return self._send_json(200, compute_posttrain_estimate(payload))

                if path == "/api/export":
                    result = export_knowledge_vault(db)
                    return self._send_json(200, result)

                if path == "/api/snapshot/restore":
                    snap_data = payload.get("snapshot")
                    if not snap_data:
                        vault_snap = os.path.join(DEFAULT_VAULT_DIR, "db_snapshot.json")
                        if not os.path.isfile(vault_snap):
                            return self._send_json(404, {"error": "knowledge-vault/db_snapshot.json not found"})
                        with open(vault_snap, "r", encoding="utf-8") as sf:
                            snap_data = json.load(sf)
                    dash = db.restore_snapshot(snap_data)
                    return self._send_json(200, {"ok": True, "dashboard": dash})

                m_metrics = re.match(r"^/api/experiments/(\d+)/metrics$", path)
                if m_metrics:
                    records = payload.get("records")
                    if not isinstance(records, list):
                        return self._send_json(400, {"error": "records must be a list of step dicts"})
                    updated = db.update_experiment(int(m_metrics.group(1)), {"metrics_json": json.dumps(records, ensure_ascii=False)})
                    return self._send_json(200, updated) if updated else self._send_json(404, {"error": "Experiment not found"})

                if path == "/api/reset-seed":
                    seed_if_empty(db, force=True)
                    return self._send_json(200, {"ok": True, "dashboard": db.get_dashboard()})

                return self._send_json(404, {"error": "Unknown POST endpoint: %s" % path})
            except Exception as exc:
                traceback.print_exc()
                return self._send_json(500, {"error": str(exc)})

        def do_PUT(self):
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                payload = self._read_json()

                m_rm = re.match(r"^/api/roadmap/(\d+)$", path)
                if m_rm:
                    updated = db.update_roadmap_item(int(m_rm.group(1)), payload)
                    return self._send_json(200, updated) if updated else self._send_json(404, {"error": "Not found"})

                m_rep = re.match(r"^/api/reports/(\d+)$", path)
                if m_rep:
                    updated = db.update_report(int(m_rep.group(1)), payload)
                    return self._send_json(200, updated) if updated else self._send_json(404, {"error": "Not found"})

                m_sig = re.match(r"^/api/signals/(\d+)$", path)
                if m_sig:
                    updated = db.update_signal(int(m_sig.group(1)), payload)
                    return self._send_json(200, updated) if updated else self._send_json(404, {"error": "Not found"})

                m_exp = re.match(r"^/api/experiments/(\d+)$", path)
                if m_exp:
                    updated = db.update_experiment(int(m_exp.group(1)), payload)
                    return self._send_json(200, updated) if updated else self._send_json(404, {"error": "Not found"})

                m_ev = re.match(r"^/api/evaluations/(\d+)$", path)
                if m_ev:
                    updated = db.update_evaluation(int(m_ev.group(1)), payload)
                    return self._send_json(200, updated) if updated else self._send_json(404, {"error": "Not found"})

                return self._send_json(404, {"error": "Unknown PUT endpoint: %s" % path})
            except Exception as exc:
                traceback.print_exc()
                return self._send_json(500, {"error": str(exc)})

        def do_DELETE(self):
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                m_rm = re.match(r"^/api/roadmap/(\d+)$", path)
                if m_rm:
                    ok = db.delete_roadmap_item(int(m_rm.group(1)))
                    return self._send_json(200, {"deleted": ok})

                m_rep = re.match(r"^/api/reports/(\d+)$", path)
                if m_rep:
                    ok = db.delete_report(int(m_rep.group(1)))
                    return self._send_json(200, {"deleted": ok})

                m_sig = re.match(r"^/api/signals/(\d+)$", path)
                if m_sig:
                    ok = db.delete_signal(int(m_sig.group(1)))
                    return self._send_json(200, {"deleted": ok})

                m_exp = re.match(r"^/api/experiments/(\d+)$", path)
                if m_exp:
                    ok = db.delete_experiment(int(m_exp.group(1)))
                    return self._send_json(200, {"deleted": ok})

                m_ev = re.match(r"^/api/evaluations/(\d+)$", path)
                if m_ev:
                    ok = db.delete_evaluation(int(m_ev.group(1)))
                    return self._send_json(200, {"deleted": ok})

                return self._send_json(404, {"error": "Unknown DELETE endpoint: %s" % path})
            except Exception as exc:
                traceback.print_exc()
                return self._send_json(500, {"error": str(exc)})

        def _serve_static(self, req_path):
            rel = req_path.lstrip("/") or "index.html"
            full_path = os.path.realpath(os.path.join(FRONTEND_DIR, rel))
            frontend_real = os.path.realpath(FRONTEND_DIR)

            if not full_path.startswith(frontend_real + os.sep) and full_path != os.path.join(frontend_real, "index.html"):
                return self._send_json(403, {"error": "Forbidden"})

            if os.path.isdir(full_path):
                full_path = os.path.join(full_path, "index.html")

            if not os.path.isfile(full_path):
                full_path = os.path.join(frontend_real, "index.html")
                if not os.path.isfile(full_path):
                    return self._send_json(404, {"error": "Frontend assets not found"})

            ctype, _ = mimetypes.guess_type(full_path)
            if full_path.endswith(".js"):
                ctype = "application/javascript; charset=utf-8"
            elif full_path.endswith(".css"):
                ctype = "text/css; charset=utf-8"
            elif full_path.endswith(".html"):
                ctype = "text/html; charset=utf-8"
            else:
                ctype = ctype or "application/octet-stream"

            with open(full_path, "rb") as f:
                content = f.read()

            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)

    return RequestHandler


def main():
    parser = argparse.ArgumentParser(description="Full-Lifecycle LLM Closed-Loop System Server")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"), help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")), help="Bind port (default: 8080)")
    parser.add_argument("--db", default=None, help="Custom SQLite database file path")
    args = parser.parse_args()

    db = PretrainDatabase(db_path=args.db)
    changed = seed_if_empty(db)
    if changed:
        print("[Init] Seeded / upgraded full-lifecycle LLM tracks into %s" % db.db_path)
        export_knowledge_vault(db)
        print("[Init] Exported updated Markdown knowledge vault into knowledge-vault/")

    server = ThreadedHTTPServer((args.host, args.port), make_handler(db))
    print("============================================================")
    print(" LLM Full-Lifecycle Closed-Loop Workbench is running!")
    print(" Local URL : http://127.0.0.1:%d" % args.port)
    print(" SQLite DB : %s" % db.db_path)
    print("============================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
