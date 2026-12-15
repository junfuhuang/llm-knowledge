#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
零依赖大模型推理服务流式并发压测与 Prefix-Cache 探针套件 (bench_serving.py)
==========================================================================
补齐大模型工程闭环「最后一公里」：当模型通过 `pretrain.py -> posttrain_grpo.py -> evaluate.py`
达标并通过 `vLLM` / `SGLang` 部署成 OpenAI 兼容服务后，如何定量评测它的线上服务与 RL 采样性能？

核心实测指标（全部基于真实 HTTP SSE `stream=True` 逐帧计时，零第三方包依赖）：
  1. 【TTFT (Time-To-First-Token 首字延迟, ms)】：
     从发出请求到收到第一个非空增量 Token 的耗时（反映 Prefill 预填充算力与排队开销，报告 Mean / P50 / P95）。
  2. 【TPOT (Time-Per-Output-Token 逐字生成间隔, ms)】：
     `(总耗时 - TTFT) / (生成Token数 - 1)`（直接反映 Decode 阶段 HBM 显存带宽利用率，H20 4.0TB/s 强项！）。
  3. 【系统总吞吐 (Output Throughput tok/s & QPS)】：
     在指定并发度（如 `--concurrency 1,8,16`）下的整卡持续解码总吞吐，决定 GRPO 强化学习 Rollout 速度上限。
  4. 【Prefix Caching / RadixAttention 命中加速比探针 (`--probe-prefix-cache`)】：
     模拟 GRPO 同题采样 G 条回答或多轮 Agent 共享长系统前缀：先测冷启动长前缀 TTFT，再测热缓存命中 TTFT，
     直接算出 Prefix Cache 带来的首字延迟压缩倍数！

使用方式：
  # 1. 无卡期现在即可在 CPU 终端运行（自动拉起本地流式 SSE 模拟推理引擎并完成并发+PrefixCache全套压测校验）：
  python3 bench_serving.py --mode local-mock-verify

  # 2. 借到 H20/P800 启动 vLLM 或 SGLang (例如端口 8000) 后，一键压测并自动回写工作台 EVAL-01：
  python3 bench_serving.py --mode live --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3-4B --concurrency 16 --num-requests 48 --probe-prefix-cache --exp-code EVAL-01
"""

import argparse
import hashlib
import json
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import ProxyHandler, Request, build_opener


_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


# =====================================================================
# 1. 单请求 OpenAI SSE 流式计时器 (精确剥离 TTFT 与 TPOT)
# =====================================================================
def send_streaming_chat_request(endpoint, model_name, prompt_text, max_tokens=64, api_key="EMPTY", timeout=60):
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
    }
    req = Request(endpoint, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer %s" % api_key)

    t_start = time.time()
    t_first_token = None
    chunk_count = 0

    resp = _NO_PROXY_OPENER.open(req, timeout=timeout)
    try:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") or choices[0].get("text") or ""
                    if content:
                        if t_first_token is None:
                            t_first_token = time.time()
                        chunk_count += 1
            except Exception:
                pass
    finally:
        resp.close()

    t_end = time.time()
    if t_first_token is None:
        t_first_token = t_end
    ttft_ms = (t_first_token - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    decode_tokens = max(1, chunk_count)
    tpot_ms = ((t_end - t_first_token) * 1000.0 / float(decode_tokens - 1)) if decode_tokens > 1 else 0.0

    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "output_tokens": decode_tokens,
    }


# =====================================================================
# 2. 多线程并发压测调度器与 Prefix Caching 加速比探针
# =====================================================================
def run_concurrent_benchmark(endpoint, model_name, prompts, concurrency, max_tokens, api_key="EMPTY"):
    results = []
    errors = []
    lock = threading.Lock()
    cursor = {"idx": 0}
    total = len(prompts)

    def worker():
        while True:
            with lock:
                if cursor["idx"] >= total:
                    return
                my_idx = cursor["idx"]
                cursor["idx"] += 1
            try:
                r = send_streaming_chat_request(
                    endpoint, model_name, prompts[my_idx], max_tokens=max_tokens, api_key=api_key
                )
                with lock:
                    results.append(r)
            except Exception as exc:
                with lock:
                    errors.append(str(exc))

    t0 = time.time()
    threads = []
    for _ in range(max(1, min(concurrency, total))):
        th = threading.Thread(target=worker)
        th.daemon = True
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    wall_sec = max(1e-6, time.time() - t0)

    ttfts = sorted(r["ttft_ms"] for r in results)
    tpots = sorted(r["tpot_ms"] for r in results if r["output_tokens"] > 1)
    total_out_toks = sum(r["output_tokens"] for r in results)

    return {
        "concurrency": concurrency,
        "completed_requests": len(results),
        "failed_requests": len(errors),
        "wall_sec": round(wall_sec, 3),
        "qps": round(len(results) / wall_sec, 2),
        "output_tok_per_sec": round(total_out_toks / wall_sec, 2),
        "ttft_mean_ms": round(sum(ttfts) / float(max(1, len(ttfts))), 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "tpot_mean_ms": round(sum(tpots) / float(max(1, len(tpots))), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
    }


def run_prefix_cache_probe(endpoint, model_name, max_tokens=24, api_key="EMPTY"):
    """测试共享 2000+ 字符长前缀时，首次冷 Prefill 与后续 Prefix Cache 命中的 TTFT 加速倍数"""
    unique_salt = "SESSION-%d: " % int(time.time() * 1000)
    shared_prefix = unique_salt + (
        "System Specification: In modern Group Relative Policy Optimization (GRPO) rollouts, "
        "all G sampled completions share the exact same problem context and few-shot instructions. "
    ) * 24

    cold = send_streaming_chat_request(
        endpoint, model_name, shared_prefix + "\nQuestion 0: Summarize key mechanism.", max_tokens=max_tokens, api_key=api_key
    )
    warm_runs = [
        send_streaming_chat_request(
            endpoint, model_name, shared_prefix + ("\nQuestion %d: Give concise takeaway." % i),
            max_tokens=max_tokens, api_key=api_key
        )
        for i in range(1, 5)
    ]
    warm_ttft = sum(r["ttft_ms"] for r in warm_runs) / float(len(warm_runs))
    speedup = cold["ttft_ms"] / max(0.1, warm_ttft)
    return {
        "cold_ttft_ms": round(cold["ttft_ms"], 2),
        "warm_ttft_ms": round(warm_ttft, 2),
        "ttft_speedup_x": round(speedup, 2),
    }


# =====================================================================
# 3. 内置本地流式 SSE 模拟推理服务器 (供无卡期 CPU 自检验证压测链路)
# =====================================================================
class _ThreadedMockServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _run_local_mock_verify():
    prefix_cache = set()
    cache_lock = threading.Lock()

    class MockSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            max_toks = min(16, int(body.get("max_tokens", 16)))

            # 模拟前 512 字符前缀哈希命中加速（模拟 vLLM Prefix Caching / SGLang RadixAttention）
            prefix_key = hashlib.md5(prompt[:512].encode("utf-8")).hexdigest()
            with cache_lock:
                is_hit = (prefix_key in prefix_cache)
                prefix_cache.add(prefix_key)

            # 冷启动 Prefill 耗时 45ms，命中 Prefix Cache 仅耗时 8ms！
            time.sleep(0.008 if is_hit else 0.045)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            for i in range(max_toks):
                if i > 0:
                    time.sleep(0.004)  # 模拟 4ms/tok Decode TPOT
                chunk = {
                    "choices": [{"delta": {"content": "tok%d " % i}, "index": 0}],
                }
                self.wfile.write(("data: %s\n\n" % json.dumps(chunk)).encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = _ThreadedMockServer(("127.0.0.1", 0), MockSSEHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever)
    t.daemon = True
    t.start()

    try:
        endpoint = "http://127.0.0.1:%d/v1/chat/completions" % port
        prompts = ["Prompt #%d: Explain PagedAttention and KV cache bandwidth." % i for i in range(16)]
        stats = run_concurrent_benchmark(endpoint, "mock-vllm-qwen3", prompts, concurrency=4, max_tokens=10)
        pc = run_prefix_cache_probe(endpoint, "mock-vllm-qwen3", max_tokens=8)

        print("=" * 72)
        print(" 大模型流式推理压测与 Prefix-Cache 探针自检 (CPU Zero-Dependency)")
        print("=" * 72)
        print(" • 并发压测结果 (concurrency=%d, reqs=%d):" % (stats["concurrency"], stats["completed_requests"]))
        print("   - TTFT 首字延迟 : Mean=%.1f ms | P50=%.1f ms | P95=%.1f ms" % (
            stats["ttft_mean_ms"], stats["ttft_p50_ms"], stats["ttft_p95_ms"]
        ))
        print("   - TPOT 逐字间隔 : Mean=%.2f ms/tok | P95=%.2f ms/tok" % (
            stats["tpot_mean_ms"], stats["tpot_p95_ms"]
        ))
        print("   - 整卡输出吞吐  : %.1f tokens/s (QPS=%.2f req/s)" % (
            stats["output_tok_per_sec"], stats["qps"]
        ))
        print(" • Prefix Caching 探针: 冷启动 TTFT=%.1f ms -> 缓存命中 TTFT=%.1f ms (加速 %.2fx!)" % (
            pc["cold_ttft_ms"], pc["warm_ttft_ms"], pc["ttft_speedup_x"]
        ))
        print("=" * 72)
        assert stats["completed_requests"] == 16 and stats["failed_requests"] == 0
        assert pc["ttft_speedup_x"] > 2.0
        print(" ALL SERVING BENCHMARK & PREFIX-CACHE CHECKS PASSED!")
    finally:
        srv.shutdown()
        srv.server_close()


def main():
    parser = argparse.ArgumentParser(description="OpenAI-Compatible Streaming Serving Benchmark & Prefix-Cache Probe")
    parser.add_argument("--mode", choices=["local-mock-verify", "live"], default="local-mock-verify")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="Qwen3-4B")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--probe-prefix-cache", action="store_true")
    parser.add_argument("--exp-code", default="EVAL-01")
    parser.add_argument("--workbench-url", default="http://21.130.237.217:8080")
    args = parser.parse_args()

    if args.mode == "local-mock-verify":
        _run_local_mock_verify()
        return

    prompts = [
        "Explain the memory bandwidth trade-off between prefill and autoregressive decode (sample %d)." % i
        for i in range(args.num_requests)
    ]
    stats = run_concurrent_benchmark(
        args.endpoint, args.model, prompts, concurrency=args.concurrency, max_tokens=args.max_tokens, api_key=args.api_key
    )
    pc = run_prefix_cache_probe(args.endpoint, args.model, api_key=args.api_key) if args.probe_prefix_cache else None

    summary = {"benchmark": stats, "prefix_cache": pc}
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.workbench_url and args.exp_code:
        try:
            raw = _NO_PROXY_OPENER.open(args.workbench_url.rstrip("/") + "/api/experiments", timeout=4).read().decode("utf-8")
            matched = [it for it in json.loads(raw).get("items", []) if it.get("exp_code") == args.exp_code]
            if matched:
                note = "并发=%d | 吞吐=%.1f tok/s | TTFT P50=%.1fms (P95=%.1fms) | TPOT=%.2fms/tok%s" % (
                    stats["concurrency"], stats["output_tok_per_sec"], stats["ttft_p50_ms"], stats["ttft_p95_ms"], stats["tpot_mean_ms"],
                    (" | PrefixCache 加速 %.2fx" % pc["ttft_speedup_x"]) if pc else "",
                )
                req = Request(
                    args.workbench_url.rstrip("/") + "/api/experiments/%d" % matched[0]["id"],
                    data=json.dumps({"conclusion": note, "status": "completed"}).encode("utf-8"),
                    method="PUT",
                )
                req.add_header("Content-Type", "application/json")
                _NO_PROXY_OPENER.open(req, timeout=4)
                print("[Workbench Synced] 已自动将推理压测结果写入实验 %s！" % args.exp_code)
        except Exception as exc:
            print("[Workbench Sync Skipped] %s" % exc)


if __name__ == "__main__":
    main()
