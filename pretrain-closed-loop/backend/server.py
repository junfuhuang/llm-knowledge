#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-threaded HTTP + REST API Server for the LLM Pre-training Closed-Loop System.
Zero external dependencies (runs out-of-the-box on Python 3.6+ with built-in SQLite3).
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

# Ensure package root is importable whether run from repo root or backend/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.db import PretrainDatabase
from backend.exporter import export_knowledge_vault
from backend.seed_data import seed_if_empty

FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")


def compute_pretrain_estimate(params):
    """
    CS336 & Ultra-Scale Playbook Pre-training Resource & Scaling Estimator.
    Supports Dense and MoE (total_params_m vs active_params_m), BF16 vs FP8,
    AdamW vs Muon, and ZeRO-0/1/2/3 sharding.
    """
    total_params_m = max(1.0, float(params.get("total_params_m", 350.0)))
    active_params_m = max(1.0, min(total_params_m, float(params.get("active_params_m", total_params_m))))
    tokens_b = max(0.01, float(params.get("tokens_b", 7.0)))
    precision = params.get("precision", "BF16")  # BF16 | FP8
    optimizer = params.get("optimizer", "AdamW")  # AdamW | Muon
    zero_stage = int(params.get("zero_stage", 2))  # 0 | 1 | 2 | 3
    num_gpus = max(1, int(params.get("num_gpus", 8)))
    gpu_peak_tflops = max(1.0, float(params.get("gpu_peak_tflops", 312.0)))
    mfu_pct = max(5.0, min(85.0, float(params.get("mfu_pct", 45.0))))
    micro_batch = max(1, int(params.get("micro_batch", 4)))
    seq_len = max(128, int(params.get("seq_len", 4096)))
    act_ckpt = bool(params.get("activation_checkpointing", True))

    n_total = total_params_m * 1e6
    n_active = active_params_m * 1e6
    d_tokens = tokens_b * 1e9

    # 1. Compute FLOPs (~6 * N_active * D)
    total_flops = 6.0 * n_active * d_tokens
    effective_tflops_per_gpu = gpu_peak_tflops * (mfu_pct / 100.0)
    cluster_flops_per_sec = num_gpus * effective_tflops_per_gpu * 1e12
    wall_seconds = total_flops / cluster_flops_per_sec
    wall_hours = wall_seconds / 3600.0
    gpu_hours = wall_hours * num_gpus

    # 2. Static Model State Memory (Weights + Gradients + Master/Optimizer states)
    weight_bytes_per_param = 1.0 if precision == "FP8" else 2.0
    grad_bytes_per_param = 2.0  # Gradients typically kept in BF16/FP16 or FP32-accum
    # Optimizer state + FP32 master weights:
    # AdamW: FP32 master (4B) + m (4B) + v (4B) = 12B
    # Muon (momentum buffer + master): ~8B average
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

    # 3. Approximate Activation + Temporary Buffer Memory per GPU
    # Heuristic scale: hidden_dim ~ sqrt(N_active / 12 / layers), rough scaling with micro_batch * seq_len
    approx_hidden = max(512.0, (n_active / 144.0) ** 0.35 * 128.0)
    approx_layers = max(12.0, round((total_params_m / 25.0) ** 0.35 * 10.0))
    if act_ckpt:
        # Activation checkpointing retains layer boundary activations (~2 * B * S * H * L bytes)
        act_bytes = micro_batch * seq_len * approx_hidden * approx_layers * 4.0
    else:
        act_bytes = micro_batch * seq_len * approx_hidden * approx_layers * 16.0
    activations_gb = act_bytes / (1024.0 ** 3)
    overhead_gb = 1.5  # CUDA context + communication buckets

    per_gpu_vram_gb = weights_gb + grads_gb + opt_gb + activations_gb + overhead_gb

    # 4. Scaling Regime Diagnosis (Tokens per Active Parameter)
    tokens_per_active_param = d_tokens / n_active
    if tokens_per_active_param < 15:
        regime = "欠训练区间 (<15x)：适合打通管线或语法快速验证，未达 Chinchilla 算力最优（~20x）"
    elif tokens_per_active_param <= 35:
        regime = "Chinchilla 算力最优区间 (~20x)：适合同算力预算下的公平架构/优化器消融实验"
    elif tokens_per_active_param <= 300:
        regime = "现代推理友好过训练区间 (35x–300x)：工业界中等模型主流配比，兼顾训练成本与部署吞吐"
    else:
        regime = "重度推理最优过训练区间 (>300x)：类似 Qwen3 / Llama / SmolLM 小模型高密度路线，需严防数据重复退化"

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
                    return self._send_json(200, db.get_dashboard())

                if path == "/api/roadmap":
                    items = db.list_roadmap(
                        stage=qs.get("stage", [None])[0],
                        pillar=qs.get("pillar", [None])[0],
                        status=qs.get("status", [None])[0],
                    )
                    return self._send_json(200, {"items": items})

                if path == "/api/reports":
                    items = db.list_reports(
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
                        triage_status=qs.get("triage_status", [None])[0],
                        topic_tag=qs.get("topic_tag", [None])[0],
                    )
                    return self._send_json(200, {"items": items})

                if path == "/api/experiments":
                    items = db.list_experiments(status=qs.get("status", [None])[0])
                    return self._send_json(200, {"items": items})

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

                if path == "/api/calculator/estimate":
                    return self._send_json(200, compute_pretrain_estimate(payload))

                if path == "/api/export":
                    result = export_knowledge_vault(db)
                    return self._send_json(200, result)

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
                # SPA fallback to index.html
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
    parser = argparse.ArgumentParser(description="LLM Pre-training Closed-Loop System Server")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"), help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")), help="Bind port (default: 8080)")
    parser.add_argument("--db", default=None, help="Custom SQLite database file path")
    args = parser.parse_args()

    db = PretrainDatabase(db_path=args.db)
    seeded = seed_if_empty(db)
    if seeded:
        print("[Init] Seeded initial 4-stage pre-training closed-loop knowledge base into %s" % db.db_path)
        export_knowledge_vault(db)
        print("[Init] Exported initial Markdown knowledge vault into knowledge-vault/")

    server = ThreadedHTTPServer((args.host, args.port), make_handler(db))
    print("============================================================")
    print(" LLM Pre-training Closed-Loop Workbench is running!")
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
