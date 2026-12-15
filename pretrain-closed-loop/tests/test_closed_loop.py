#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-End Integration Test for the Full-Lifecycle LLM Closed-Loop System.
Verifies all 3 tracks (Pre-training, Post-training & RL, Eval & Inference Systems),
CRUD APIs, Signal -> Report/Experiment promotions, Pretrain & Posttrain GRPO calculators,
Markdown Vault exporter, and starter-kit CLI dry-run planners.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from urllib.request import ProxyHandler, Request, build_opener

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.db import PretrainDatabase
from backend.exporter import export_knowledge_vault
from backend.seed_data import seed_if_empty
from backend.server import ThreadedHTTPServer, make_handler

_OPENER = build_opener(ProxyHandler({}))


def http_json(base_url, method, path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(base_url + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    resp = _OPENER.open(req, timeout=5)
    raw = resp.read().decode("utf-8")
    return resp.getcode(), json.loads(raw)


def run_tests():
    tmpdir = tempfile.mkdtemp(prefix="llm_full_loop_test_")
    try:
        test_db_path = os.path.join(tmpdir, "test_hub.db")
        test_vault_dir = os.path.join(tmpdir, "vault")

        db = PretrainDatabase(db_path=test_db_path)
        assert seed_if_empty(db) is True
        assert seed_if_empty(db) is False  # Idempotent across all 3 tracks

        server = ThreadedHTTPServer(("127.0.0.1", 0), make_handler(db))
        port = server.server_address[1]
        base_url = "http://127.0.0.1:%d" % port
        t = threading.Thread(target=server.serve_forever)
        t.daemon = True
        t.start()

        # 1. Health & Frontend Assets
        code, health = http_json(base_url, "GET", "/api/health")
        assert code == 200 and health["ok"] is True
        html = _OPENER.open(base_url + "/", timeout=5).read().decode("utf-8")
        assert "LLM Full-Loop" in html and "GRPO" in html

        # 2. Dashboard Multi-Track Metrics
        code, dash = http_json(base_url, "GET", "/api/dashboard")
        assert code == 200
        assert set(dash["tracks"].keys()) == {"pretrain", "posttrain", "eval_infer", "frontier_ext"}
        assert dash["tracks"]["pretrain"]["roadmap_total"] >= 10
        assert dash["tracks"]["posttrain"]["roadmap_total"] >= 7
        assert dash["tracks"]["eval_infer"]["roadmap_total"] >= 5
        assert dash["tracks"]["frontier_ext"]["roadmap_total"] == 8
        assert dash["reports"]["total"] >= 12

        # 3. Track Filtering API
        code, post_rm = http_json(base_url, "GET", "/api/roadmap?track=posttrain")
        assert code == 200 and len(post_rm["items"]) == dash["tracks"]["posttrain"]["roadmap_total"]
        assert all(it["track"] == "posttrain" for it in post_rm["items"])

        code, eval_rep = http_json(base_url, "GET", "/api/reports?track=eval_infer")
        assert code == 200 and len(eval_rep["items"]) >= 1

        # 4. Closed-Loop Post-training Signal -> Report & Experiment Promotion
        code, new_sig = http_json(
            base_url, "POST", "/api/signals",
            {
                "track": "posttrain",
                "title": "Multi-Turn Sandbox Tool-Use GRPO with Execution Feedback",
                "source_type": "arXiv",
                "source_org": "Agentic RL Group",
                "topic_tag": "Agentic-RL",
                "signal_score": 5,
                "core_signal": "在多轮代码执行反馈轨迹上做 Token-level 掩码 GRPO",
            },
        )
        assert code == 201 and new_sig["track"] == "posttrain"
        sig_id = new_sig["id"]

        code, prom_rep = http_json(base_url, "POST", "/api/signals/%d/promote-report" % sig_id, {})
        assert code == 201 and prom_rep["report"]["track"] == "posttrain"

        code, prom_exp = http_json(base_url, "POST", "/api/signals/%d/promote-experiment" % sig_id, {})
        assert code == 201 and prom_exp["experiment"]["track"] == "posttrain"
        assert prom_exp["experiment"]["exp_code"].startswith("POST-")

        # 5. Dual Calculators: Pretraining 6ND + Posttraining GRPO
        code, pre_est = http_json(
            base_url, "POST", "/api/calculator/estimate",
            {"total_params_m": 60, "active_params_m": 60, "tokens_b": 0.6, "gpu_peak_tflops": 148},
        )
        assert code == 200 and pre_est["vram_per_gpu_gb"] > 1.5

        code, post_est = http_json(
            base_url, "POST", "/api/calculator/posttrain",
            {
                "algo": "GRPO",
                "tuning_mode": "Full",
                "model_params_b": 4.0,
                "hw_preset": "H20_BF16",
                "num_prompts": 1500,
                "group_size": 8,
                "max_seq_len": 4096,
            },
        )
        assert code == 200
        assert post_est["fit_96gb"] is True
        assert post_est["rollout_share_pct"] > 50.0

        # 6. In-App Tutorial & Source Code Reader Endpoints
        code, tut_res = http_json(base_url, "GET", "/api/tutorial/roadmap/1")
        assert code == 200 and "lesson_title" in tut_res["tutorial"]
        assert len(tut_res["initial_code"]["lines"]) > 10

        code, src_res = http_json(base_url, "GET", "/api/source?file=pretrain.py&start=250&end=270")
        assert code == 200 and len(src_res["lines"]) == 21

        # 7. Evaluation Leaderboard & Badcase Flywheel Endpoints
        code, evals_res = http_json(base_url, "GET", "/api/evaluations")
        assert code == 200 and len(evals_res["items"]) == 4

        code, new_ev = http_json(
            base_url, "POST", "/api/evaluations",
            {
                "model_name": "Test-Qwen3-1.7B-GRPO",
                "stage_tag": "GRPO-RL",
                "linked_exp_code": "POST-01",
                "params_m": 1700,
                "bpb": 0.88,
                "pass_at_1": 71.5,
                "pass_at_k": 83.0,
                "decontam_overlap_pct": 0.1,
                "badcase_notes": "多文件导入路径问题仍易报错",
            },
        )
        assert code == 201
        code, fly_res = http_json(base_url, "POST", "/api/evaluations/%d/flywheel-signal" % new_ev["id"], {})
        assert code == 201 and "测评错题飞轮回流" in fly_res["signal"]["title"]

        # 8. Export Full-Lifecycle Knowledge Vault
        vault_res = export_knowledge_vault(db, vault_dir=test_vault_dir)
        assert vault_res["file_count"] >= 14
        assert os.path.isfile(os.path.join(test_vault_dir, "05-evaluation-leaderboard.md"))

        # 9. Starter-kit Posttrain GRPO & Evaluation Suite CLI Checks
        grpo_script = os.path.join(PROJECT_ROOT, "starter-kit", "posttrain_grpo.py")
        out = subprocess.check_output(
            [sys.executable, grpo_script, "--dry-run-plan", "--base-params-b", "4.0"],
            universal_newlines=True,
        )
        assert "NVIDIA H20" in out and "昆仑芯 P800" in out

        eval_script = os.path.join(PROJECT_ROOT, "starter-kit", "evaluate.py")
        eval_out = subprocess.check_output(
            [sys.executable, eval_script, "--mode", "demo-verify"],
            universal_newlines=True,
        )
        assert "ALL EVALUATION & DECONTAMINATION CHECKS PASSED!" in eval_out

        # 10. Streaming Serving Benchmark & Multi-GPU Distributed Parallelism Lab CLI Checks
        bench_script = os.path.join(PROJECT_ROOT, "starter-kit", "bench_serving.py")
        bench_out = subprocess.check_output(
            [sys.executable, bench_script, "--mode", "local-mock-verify"],
            universal_newlines=True,
        )
        assert "ALL SERVING BENCHMARK & PREFIX-CACHE CHECKS PASSED!" in bench_out

        dist_script = os.path.join(PROJECT_ROOT, "starter-kit", "dist_parallel_lab.py")
        dist_out = subprocess.check_output(
            [sys.executable, dist_script, "--mode", "cpu-sim-verify", "--params-m", "1500"],
            universal_newlines=True,
        )
        assert "ALL MULTI-GPU PARALLELISM & COLLECTIVES CHECKS PASSED!" in dist_out

        doc_out = subprocess.check_output(
            [sys.executable, dist_script, "--mode", "comm-doctor"],
            universal_newlines=True,
        )
        assert "ALL NCCL TOPOLOGY & COMMUNICATION DOCTOR CHECKS PASSED!" in doc_out

        code, post_rent_est = http_json(
            base_url, "POST", "/api/calculator/posttrain",
            {"algo": "GRPO", "tuning_mode": "LoRA", "model_params_b": 4.0, "hw_preset": "RENT_4X4090_FSDP"},
        )
        assert code == 200 and post_rent_est["est_cost_cny"] > 0

        code, dist_src = http_json(base_url, "GET", "/api/source?file=dist_parallel_lab.py&start=1&end=30")
        assert code == 200 and len(dist_src["lines"]) == 30

        # 11. Experiment Training Curve Upload & Full JSON Snapshot Dump/Restore
        code, exps_list = http_json(base_url, "GET", "/api/experiments")
        first_exp_id = exps_list["items"][0]["id"]
        code, upd_curve = http_json(
            base_url, "POST", "/api/experiments/%d/metrics" % first_exp_id,
            {"records": [{"step": 10, "train_loss": 5.2, "grad_norm": 1.1}, {"step": 20, "train_loss": 4.1, "grad_norm": 0.8}]},
        )
        assert code == 200 and "train_loss" in upd_curve["metrics_json"]

        code, snap = http_json(base_url, "GET", "/api/snapshot")
        assert code == 200 and len(snap["roadmap_items"]) >= 28
        code, restored = http_json(base_url, "POST", "/api/snapshot/restore", {"snapshot": snap})
        assert code == 200 and restored["ok"] is True
        assert os.path.isfile(os.path.join(test_vault_dir, "db_snapshot.json"))

        server.shutdown()
        server.server_close()
        print("ALL FULL-LIFECYCLE (PRETRAIN + POSTTRAIN + EVAL/INFER) TESTS PASSED!")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
