#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-End Integration Test for the LLM Pre-training Closed-Loop System.
Verifies SQLite seeding, CRUD APIs, closed-loop Signal -> Report -> Experiment transitions,
Compute/VRAM estimator, Markdown Vault exporter, and Static UI serving.
"""

import json
import os
import shutil
import sys
import tempfile
import threading
from urllib.request import Request, urlopen

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.db import PretrainDatabase
from backend.exporter import export_knowledge_vault
from backend.seed_data import seed_if_empty
from backend.server import ThreadedHTTPServer, make_handler


def http_json(base_url, method, path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(base_url + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    resp = urlopen(req, timeout=5)
    raw = resp.read().decode("utf-8")
    return resp.getcode(), json.loads(raw)


def run_tests():
    tmpdir = tempfile.mkdtemp(prefix="pretrain_loop_test_")
    try:
        test_db_path = os.path.join(tmpdir, "test_hub.db")
        test_vault_dir = os.path.join(tmpdir, "vault")

        db = PretrainDatabase(db_path=test_db_path)
        assert seed_if_empty(db) is True
        assert seed_if_empty(db) is False  # Idempotent

        server = ThreadedHTTPServer(("127.0.0.1", 0), make_handler(db))
        port = server.server_address[1]
        base_url = "http://127.0.0.1:%d" % port
        t = threading.Thread(target=server.serve_forever)
        t.daemon = True
        t.start()

        # 1. Health & Static Assets
        code, health = http_json(base_url, "GET", "/api/health")
        assert code == 200 and health["ok"] is True

        html = urlopen(base_url + "/", timeout=5).read().decode("utf-8")
        assert "Pretrain Loop" in html and "6 维技术报告矩阵" in html
        js = urlopen(base_url + "/app.js", timeout=5).read().decode("utf-8")
        assert "promote-report" in js

        # 2. Dashboard Initial Counts
        code, dash = http_json(base_url, "GET", "/api/dashboard")
        assert code == 200
        assert dash["roadmap"]["total"] == 13
        assert dash["reports"]["total"] == 5
        assert dash["signals"]["total"] == 6
        assert dash["experiments"]["total"] == 4

        # 3. Roadmap Update Milestone -> Done
        code, rm = http_json(base_url, "GET", "/api/roadmap?stage=1")
        assert code == 200 and len(rm["items"]) == 3
        first_id = rm["items"][0]["id"]
        code, updated_rm = http_json(
            base_url, "PUT", "/api/roadmap/%d" % first_id,
            {"status": "done", "study_notes": "已完成手写 BPE 与 RoPE 数值校验"}
        )
        assert code == 200 and updated_rm["status"] == "done"

        # 4. Closed-Loop Signal Capture -> Promote to 6-Dim Report -> Promote to Experiment
        code, new_sig = http_json(
            base_url, "POST", "/api/signals",
            {
                "title": "FP4 Block-Scaled Pretraining at 10T Tokens",
                "source_type": "arXiv",
                "source_org": "Systems Lab",
                "topic_tag": "Optimizer/FP8",
                "signal_score": 5,
                "core_signal": "验证微块缩放 + 随机舍入在超长周期低比特训练中的收敛边界",
            },
        )
        assert code == 201
        sig_id = new_sig["id"]

        code, prom_rep = http_json(base_url, "POST", "/api/signals/%d/promote-report" % sig_id, {})
        assert code == 201
        assert prom_rep["signal"]["triage_status"] == "promoted"
        assert prom_rep["report"]["origin_signal_id"] == sig_id

        code, prom_exp = http_json(base_url, "POST", "/api/signals/%d/promote-experiment" % sig_id, {})
        assert code == 201
        assert prom_exp["experiment"]["exp_code"] == "EXP-005"

        # 5. Compute & VRAM Calculator
        code, est = http_json(
            base_url, "POST", "/api/calculator/estimate",
            {
                "total_params_m": 1000,
                "active_params_m": 250,
                "tokens_b": 10.0,
                "precision": "FP8",
                "optimizer": "Muon",
                "zero_stage": 2,
                "num_gpus": 8,
                "gpu_peak_tflops": 989,
                "mfu_pct": 50,
            },
        )
        assert code == 200
        assert est["tokens_per_active_param"] == 40.0
        assert est["vram_per_gpu_gb"] > 1.5

        # 6. Export SQLite -> Markdown Knowledge Vault
        vault_res = export_knowledge_vault(db, vault_dir=test_vault_dir)
        assert vault_res["file_count"] >= 10
        assert os.path.isfile(os.path.join(test_vault_dir, "02-comparison-matrix.md"))

        server.shutdown()
        server.server_close()
        print("ALL CLOSED-LOOP INTEGRATION TESTS PASSED SUCCESSFULLY!")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
