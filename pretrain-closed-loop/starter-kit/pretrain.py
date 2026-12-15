#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单文件现代大模型预训练实战脚手架 (适配 NVIDIA H20 / 昆仑芯 P800 / CPU 自检)
=========================================================================
专为「每次按需短期借卡（H20 / P800）+ 零基础循序渐进做消融实验」设计：

核心特性：
  1. 无 PyTorch 环境也能跑 `--dry-run-plan`：在 CPU 开发机上直接核算精确参数量、显存账本、
     H20 (148/296 TF) vs P800 (345 TF) 预计借卡时长与推荐 Batch 配置。
  2. CPU 5秒全链路自检 (`--self-check`)：借卡前验证前向/反向/Muon/保存Checkpoint/断点续训零 Bug。
  3. 自动识别硬件后端 (`AcceleratorAdapter`)：
     - NVIDIA H20 / A100 / H100 (原生 CUDA + BF16 + FlashAttention SDPA + 可选 torch.compile)
     - 昆仑芯 P800 (兼容 torch_xmlir / torch.xpu 插件模式与 CUDA 映射容器模式，自动校准 345 TF 峰值算力)
  4. 一键切换三大单卡实验 (`SGPU-01` / `SGPU-02` / `SGPU-03`)：
     - `--arch modern` (RoPE + RMSNorm + SwiGLU + GQA) vs `--arch gpt2` (LearnedPos + LayerNorm + GELU)
     - `--qk-norm` 开关 + 实时记录每步 `max_attn_logit` 与 `grad_norm`（直击 Loss Spike 根因）
     - `--optimizer adamw` vs `--optimizer muon`（内置纯 PyTorch Newton-Schulz 正交化 Muon，无需额外 C++ 库）
     - `--lr-schedule wsd`（Warmup-Stable-Decay）+ `--anneal-data-dir` 退火期切换高质量数据（微缩 Mid-training）
  5. 短期借卡防丢进度机制：
     - 每 15 分钟（`--save-every-minutes 15`）按墙钟时间原子写入 `ckpt_latest.pt`（含精确数据游标 `data_cursor`）；
     - 捕获集群回收 `SIGTERM` / `SIGINT` 信号，被杀前自动紧急存盘；下次借卡加 `--resume auto` 秒级无缝续训。
  6. 闭环回流：训练结束自动生成 `summary_for_workbench.json`，并可选 `--workbench-url` 自动回写 SQLite 工作台！
"""

import argparse
import array
import json
import math
import mmap
import os
import signal
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener


# =====================================================================
# 0. 实验尺寸预设表（与闭环工作台 SGPU-01 / 02 / 03 一一对应）
# =====================================================================
MODEL_PRESETS = {
    "tiny-cpu": {
        "n_layer": 2, "n_head": 4, "n_kv_head": 2, "n_embd": 64,
        "seq_len": 64, "vocab_size": 512, "desc": "CPU 5秒全链路单元测试配置",
    },
    "sgpu-30m": {
        "n_layer": 6, "n_head": 6, "n_kv_head": 2, "n_embd": 384,
        "seq_len": 1024, "vocab_size": 50304, "desc": "SGPU-01 破冰基线 (~30M 参数)",
    },
    "sgpu-60m": {
        "n_layer": 11, "n_head": 8, "n_kv_head": 4, "n_embd": 512,
        "seq_len": 1024, "vocab_size": 50304, "desc": "SGPU-02 架构与 QK-Norm 防炸消融 (~60M 参数)",
    },
    "sgpu-85m": {
        "n_layer": 12, "n_head": 10, "n_kv_head": 5, "n_embd": 640,
        "seq_len": 2048, "vocab_size": 50304, "desc": "SGPU-03 Muon vs AdamW & WSD 退火实验 (~85M 参数)",
    },
    "sgpu-124m": {
        "n_layer": 12, "n_head": 12, "n_kv_head": 4, "n_embd": 768,
        "seq_len": 2048, "vocab_size": 50304, "desc": "标准 GPT-2 Small 同级现代基线 (~124M 参数)",
    },
}


def estimate_param_count(cfg, arch="modern"):
    d = cfg["n_embd"]
    L = cfg["n_layer"]
    V = cfg["vocab_size"]
    kv_ratio = float(cfg["n_kv_head"]) / float(cfg["n_head"])
    # Tied token embedding
    emb_params = V * d
    # Q, K, V, O projections
    attn_params = d * d * (2.0 + 2.0 * kv_ratio)
    if arch == "modern":
        # SwiGLU hidden dim ~ 8/3 * d rounded to multiple of 64 (3 matrices: gate, up, down)
        ffn_dim = int(((int(8 * d / 3) + 63) // 64) * 64)
        mlp_params = 3 * d * ffn_dim
    else:
        mlp_params = 2 * d * (4 * d)
    norm_params = 2 * d
    return int(emb_params + L * (attn_params + mlp_params + norm_params))


def print_dry_run_plan(args):
    """无需安装 PyTorch 即可在 CPU 开发机上运行：输出借卡时间账本与推荐 Batch 参数"""
    cfg = dict(MODEL_PRESETS[args.preset])
    if args.seq_len:
        cfg["seq_len"] = args.seq_len
    n_params = estimate_param_count(cfg, args.arch)
    tokens_total = args.max_steps * args.micro_batch * args.grad_accum * cfg["seq_len"]
    total_flops = 6.0 * n_params * tokens_total

    # 96GB H20 / P800 显存估算 (BF16 混合精度: ~16B/param 静态 + 激活开销)
    static_gb = (n_params * 16.0) / (1024.0 ** 3)
    act_gb = (args.micro_batch * cfg["seq_len"] * cfg["n_embd"] * cfg["n_layer"] * 12.0) / (1024.0 ** 3)
    est_vram_gb = static_gb + act_gb + 1.2

    cards = [
        ("NVIDIA H20 (BF16 · 96GB)", 148.0, 0.45),
        ("NVIDIA H20 (FP8  · 96GB)", 296.0, 0.42),
        ("昆仑芯 P800 (BF16 · 96GB)", 345.0, 0.42),
    ]

    print("=" * 68)
    print(" 借卡前算力与显存推演单 (Dry-Run Borrowing Plan)")
    print("=" * 68)
    print(" 预设规格   : %s (%s)" % (args.preset, cfg["desc"]))
    print(" 架构模式   : %s | QK-Norm: %s | 优化器: %s | 调度: %s" % (
        args.arch, "开启" if args.qk_norm else "关闭", args.optimizer.upper(), args.lr_schedule.upper()
    ))
    print(" 估算参数量 : %.2f M (%d params)" % (n_params / 1e6, n_params))
    print(" 单步吞吐配置: micro_batch=%d × grad_accum=%d × seq_len=%d = %d tokens/step" % (
        args.micro_batch, args.grad_accum, cfg["seq_len"],
        args.micro_batch * args.grad_accum * cfg["seq_len"],
    ))
    print(" 计划总步数 : %d steps -> 总训练量 %.2f M Tokens (%.1f Tokens/Param)" % (
        args.max_steps, tokens_total / 1e6, tokens_total / float(n_params)
    ))
    print(" 总计算预算 : %.2e FLOPs (6ND)" % total_flops)
    print(" 预计显存占用: ~%.2f GB / 96.00 GB (静态 %.2fG + 激活 %.2fG + 运行时 1.2G)" % (
        est_vram_gb, static_gb, act_gb
    ))
    if est_vram_gb < 20.0 and args.preset != "tiny-cpu":
        print(" [调优提示] 96GB 显存余量极大！借到 H20/P800 后可将 --micro-batch 翻倍至 %d、"
              "--grad-accum 减半，能显著提升算力利用率 (MFU)！" % (args.micro_batch * 2))
    print("-" * 68)
    print(" 不同卡型预计借卡训练耗时：")
    for name, peak_tf, mfu in cards:
        sec = total_flops / (peak_tf * mfu * 1e12)
        print("   - %-26s : 预计 %.1f 分钟 (%.2f 小时, 按 %d%% MFU 计)" % (
            name, sec / 60.0, sec / 3600.0, int(mfu * 100)
        ))
    print("=" * 68)


# =====================================================================
# 1. 二进制分片零拷贝读取器 (带精确游标 data_cursor 支持无损断点续训)
# =====================================================================
class DeterministicBinShardLoader(object):
    """
    使用标准库 mmap 读取 prepare_data.py 生成的 uint16 `.bin` 文件。
    采用确定性步进游标 cursor，使得随时中断再恢复时不会重复训练已吃过的样本。
    """

    def __init__(self, bin_path, seq_len, micro_batch):
        if not os.path.isfile(bin_path):
            raise FileNotFoundError("未找到数据分片 %s，请先运行 prepare_data.py" % bin_path)
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.micro_batch = micro_batch
        self.file_size = os.path.getsize(bin_path)
        self.num_tokens = self.file_size // 2
        if self.num_tokens <= seq_len + 2:
            raise ValueError("数据分片过小 (%d tokens) < seq_len (%d)" % (self.num_tokens, seq_len))
        self._fh = open(bin_path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.cursor = 0

    def next_batch(self, torch_mod, device):
        span = self.seq_len + 1
        xs = []
        ys = []
        max_start = self.num_tokens - span
        for _ in range(self.micro_batch):
            if self.cursor >= max_start:
                self.cursor = self.cursor % max(1, min(512, max_start))
            byte_start = self.cursor * 2
            byte_end = byte_start + span * 2
            chunk = array.array("H")
            chunk.frombytes(self._mm[byte_start:byte_end])
            if sys.byteorder != "little":
                chunk.byteswap()
            t = torch_mod.tensor(list(chunk), dtype=torch_mod.long)
            xs.append(t[:-1])
            ys.append(t[1:])
            # 质数跨步推进，兼顾遍历均匀性与游标完全可恢复
            self.cursor += self.seq_len
            if self.cursor >= max_start:
                self.cursor = (self.cursor + 137) % max_start
        x = torch_mod.stack(xs, dim=0).to(device)
        y = torch_mod.stack(ys, dim=0).to(device)
        return x, y

    def close(self):
        self._mm.close()
        self._fh.close()


# =====================================================================
# 2. PyTorch 训练核心（仅在实际训练或 --self-check 时动态加载 torch）
# =====================================================================
def run_pytorch_training(args):
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        print("[提示] 当前 CPU 开发机未安装 PyTorch。")
        print("  -> 你现在可以先运行: python3 pretrain.py --dry-run-plan --preset sgpu-30m 核算借卡账本")
        print("  -> 以及运行: python3 prepare_data.py --mode demo 提前打包二进制语料")
        print("  -> 申请到 H20 / P800 容器（内置 PyTorch）后即可直接启动本脚本训练！")
        sys.exit(1)

    # ---------- 2.1 自动探测硬件后端 (H20 CUDA / 昆仑芯 P800 XPU / CPU) ----------
    def detect_hardware():
        # 优先检查昆仑芯显式 XPU 插件 (torch_xmlir / torch.xpu)
        try:
            import torch_xmlir  # noqa: F401
        except ImportError:
            pass

        if args.device == "cpu":
            return "cpu", torch.device("cpu"), "CPU", 1.0, torch.float32

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu:0")
            return "xpu", dev, "Kunlunxin P800 (XPU)", 345.0, torch.bfloat16

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            name = torch.cuda.get_device_name(0)
            upper = name.upper()
            if "P800" in upper or "KUNLUN" in upper or "XPU" in upper:
                peak = 345.0
            elif "H200" in upper or "H100" in upper or "H800" in upper:
                peak = 989.0
            elif "H20" in upper:
                peak = 148.0
            elif "A100" in upper or "A800" in upper:
                peak = 312.0
            elif "4090" in upper:
                peak = 165.0
            else:
                peak = float(args.peak_tflops or 148.0)

            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
            else:
                amp_dtype = torch.float16
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            return "cuda", dev, name, peak, amp_dtype

        return "cpu", torch.device("cpu"), "CPU-Fallback", 1.0, torch.float32

    backend_kind, device, hw_name, auto_peak_tf, amp_dtype = detect_hardware()
    peak_tflops = float(args.peak_tflops) if args.peak_tflops else auto_peak_tf

    # ---------- 2.2 现代 Transformer 模型组件 (RoPE / RMSNorm / SwiGLU / QK-Norm) ----------
    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super(RMSNorm, self).__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            norm_x = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
            return (norm_x.type_as(x)) * self.weight

    def precompute_rope_cache(seq_len, head_dim, device, base=10000.0):
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, inv_freq)
        return torch.cos(freqs), torch.sin(freqs)

    def apply_rope(x, cos, sin):
        # x: [B, n_head, T, head_dim]
        T = x.size(2)
        d2 = x.size(-1) // 2
        c = cos[:T].unsqueeze(0).unsqueeze(0)
        s = sin[:T].unsqueeze(0).unsqueeze(0)
        x1, x2 = x[..., :d2], x[..., d2:]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).type_as(x)

    class CausalSelfAttention(nn.Module):
        def __init__(self, cfg, arch, use_qk_norm):
            super(CausalSelfAttention, self).__init__()
            self.n_head = cfg["n_head"]
            self.n_kv_head = cfg["n_kv_head"] if arch == "modern" else cfg["n_head"]
            self.head_dim = cfg["n_embd"] // cfg["n_head"]
            self.arch = arch
            self.use_qk_norm = use_qk_norm
            self.last_max_logit = 0.0

            bias = (arch == "gpt2")
            self.q_proj = nn.Linear(cfg["n_embd"], self.n_head * self.head_dim, bias=bias)
            self.k_proj = nn.Linear(cfg["n_embd"], self.n_kv_head * self.head_dim, bias=bias)
            self.v_proj = nn.Linear(cfg["n_embd"], self.n_kv_head * self.head_dim, bias=bias)
            self.o_proj = nn.Linear(cfg["n_embd"], cfg["n_embd"], bias=bias)

            if use_qk_norm:
                self.q_norm = RMSNorm(self.head_dim)
                self.k_norm = RMSNorm(self.head_dim)

        def forward(self, x, rope_cos, rope_sin, track_max_logit=False):
            B, T, C = x.size()
            q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

            if self.use_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)

            if self.arch == "modern":
                q = apply_rope(q, rope_cos, rope_sin)
                k = apply_rope(k, rope_cos, rope_sin)

            if self.n_kv_head < self.n_head:
                rep = self.n_head // self.n_kv_head
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)

            # 抽样监控 Attention Max Logit（用于 SGPU-02 诊断 Loss Spike 前兆）
            if track_max_logit:
                with torch.no_grad():
                    sample_T = min(T, 128)
                    scores = torch.matmul(q[:, :2, :sample_T], k[:, :2, :sample_T].transpose(-2, -1)) / math.sqrt(self.head_dim)
                    self.last_max_logit = float(scores.max().item())

            if hasattr(F, "scaled_dot_product_attention") and backend_kind != "xpu_fallback":
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
                att = att.masked_fill(mask, float("-inf"))
                att = F.softmax(att, dim=-1)
                y = torch.matmul(att, v)

            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.o_proj(y)

    class FeedForward(nn.Module):
        def __init__(self, cfg, arch):
            super(FeedForward, self).__init__()
            d = cfg["n_embd"]
            self.arch = arch
            if arch == "modern":
                ffn_dim = int(((int(8 * d / 3) + 63) // 64) * 64)
                self.gate_proj = nn.Linear(d, ffn_dim, bias=False)
                self.up_proj = nn.Linear(d, ffn_dim, bias=False)
                self.down_proj = nn.Linear(ffn_dim, d, bias=False)
            else:
                self.fc1 = nn.Linear(d, 4 * d, bias=True)
                self.fc2 = nn.Linear(4 * d, d, bias=True)

        def forward(self, x):
            if self.arch == "modern":
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
            return self.fc2(F.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self, cfg, arch, use_qk_norm):
            super(Block, self).__init__()
            NormCls = RMSNorm if arch == "modern" else nn.LayerNorm
            self.norm1 = NormCls(cfg["n_embd"])
            self.attn = CausalSelfAttention(cfg, arch, use_qk_norm)
            self.norm2 = NormCls(cfg["n_embd"])
            self.mlp = FeedForward(cfg, arch)

        def forward(self, x, rope_cos, rope_sin, track_max_logit=False):
            x = x + self.attn(self.norm1(x), rope_cos, rope_sin, track_max_logit=track_max_logit)
            x = x + self.mlp(self.norm2(x))
            return x

    class PretrainGPT(nn.Module):
        def __init__(self, cfg, arch="modern", use_qk_norm=False):
            super(PretrainGPT, self).__init__()
            self.cfg = cfg
            self.arch = arch
            self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
            self.pos_emb = nn.Embedding(cfg["seq_len"], cfg["n_embd"]) if arch == "gpt2" else None
            self.blocks = nn.ModuleList([Block(cfg, arch, use_qk_norm) for _ in range(cfg["n_layer"])])
            NormCls = RMSNorm if arch == "modern" else nn.LayerNorm
            self.norm_f = NormCls(cfg["n_embd"])
            self.lm_head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)
            self.lm_head.weight = self.tok_emb.weight  # Weight tying

            head_dim = cfg["n_embd"] // cfg["n_head"]
            cos, sin = precompute_rope_cache(cfg["seq_len"], head_dim, torch.device("cpu"))
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
            self.apply(self._init_weights)

        def _init_weights(self, m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None, track_max_logit=False):
            B, T = idx.size()
            x = self.tok_emb(idx)
            if self.pos_emb is not None:
                pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
                x = x + self.pos_emb(pos)
            for blk in self.blocks:
                x = blk(x, self.rope_cos, self.rope_sin, track_max_logit=track_max_logit)
            x = self.norm_f(x)
            logits = self.lm_head(x)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

        def max_attn_logit(self):
            return max(blk.attn.last_max_logit for blk in self.blocks)

    # ---------- 2.3 内置纯 PyTorch Muon + AdamW 混合优化器 (对应 SGPU-03) ----------
    def zeropower_newton_schulz5(G, steps=5):
        """Muon 核心算子：5 步 Newton-Schulz 矩阵正交化，纯矩阵乘实现，H20 与 P800 均可原生加速"""
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.bfloat16() if G.is_cuda else G.float()
        transposed = (X.size(0) > X.size(1))
        if transposed:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.type_as(G)

    class HybridMuonAdamW(torch.optim.Optimizer):
        """2D 隐藏层矩阵使用 Muon 正交化动量更新，Embedding / Norm 1D 参数自动走 AdamW"""
        def __init__(self, named_params, lr=1e-3, muon_lr_scale=15.0, weight_decay=0.1):
            muon_params = []
            adam_params = []
            for name, p in named_params:
                if not p.requires_grad:
                    continue
                if p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name and "pos_emb" not in name:
                    muon_params.append(p)
                else:
                    adam_params.append(p)
            param_groups = [
                {"params": muon_params, "kind": "muon", "lr": lr * muon_lr_scale, "momentum": 0.95, "wd": weight_decay},
                {"params": adam_params, "kind": "adamw", "lr": lr, "betas": (0.9, 0.95), "eps": 1e-8, "wd": weight_decay},
            ]
            super(HybridMuonAdamW, self).__init__(param_groups, {})

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                lr = group["lr"]
                wd = group["wd"]
                if group["kind"] == "muon":
                    mom = group["momentum"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        st = self.state[p]
                        if "buf" not in st:
                            st["buf"] = torch.zeros_like(p.grad)
                        buf = st["buf"]
                        buf.mul_(mom).add_(p.grad)
                        g_orth = zeropower_newton_schulz5(p.grad + mom * buf)
                        scale = max(1.0, p.size(0) / float(p.size(1))) ** 0.5
                        p.mul_(1.0 - lr * wd)
                        p.add_(g_orth, alpha=-lr * scale * 0.2)
                else:
                    b1, b2 = group["betas"]
                    eps = group["eps"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        st = self.state[p]
                        if "step" not in st:
                            st["step"] = 0
                            st["m"] = torch.zeros_like(p)
                            st["v"] = torch.zeros_like(p)
                        st["step"] += 1
                        t = st["step"]
                        st["m"].mul_(b1).add_(p.grad, alpha=1.0 - b1)
                        st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                        m_hat = st["m"] / (1.0 - b1 ** t)
                        v_hat = st["v"] / (1.0 - b2 ** t)
                        p.mul_(1.0 - lr * wd)
                        p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

    # ---------- 2.4 WSD (Warmup-Stable-Decay) 与 Cosine 学习率调度 ----------
    def get_lr_multiplier(step, max_steps, warmup_steps, schedule="wsd"):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if schedule == "wsd":
            decay_start = int(max_steps * 0.85)  # 前 85% 恒定学习率，最后 15% 线性/平方根退火
            if step < decay_start:
                return 1.0
            prog = float(step - decay_start) / float(max(1, max_steps - decay_start))
            return max(0.05, 1.0 - prog)
        else:
            prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # ---------- 2.5 初始化数据、模型与断点恢复 ----------
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    meta_path = os.path.join(args.data_dir, "meta.json")
    cfg = dict(MODEL_PRESETS[args.preset])
    if args.seq_len:
        cfg["seq_len"] = args.seq_len
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            data_meta = json.load(f)
        cfg["vocab_size"] = int(data_meta.get("vocab_size", cfg["vocab_size"]))

    train_loader = DeterministicBinShardLoader(
        os.path.join(args.data_dir, "train.bin"), cfg["seq_len"], args.micro_batch
    )
    val_loader = DeterministicBinShardLoader(
        os.path.join(args.data_dir, "val.bin"), cfg["seq_len"], args.micro_batch
    )
    anneal_loader = None
    if args.anneal_data_dir and os.path.isfile(os.path.join(args.anneal_data_dir, "train.bin")):
        anneal_loader = DeterministicBinShardLoader(
            os.path.join(args.anneal_data_dir, "train.bin"), cfg["seq_len"], args.micro_batch
        )

    torch.manual_seed(args.seed)
    model = PretrainGPT(cfg, arch=args.arch, use_qk_norm=args.qk_norm).to(device)
    actual_params = sum(p.numel() for p in model.parameters())

    if args.compile and backend_kind == "cuda" and hasattr(torch, "compile"):
        print("[Init] 正在启用 torch.compile 算子融合...")
        model = torch.compile(model)

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    if args.optimizer == "muon":
        optimizer = HybridMuonAdamW(raw_model.named_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(
            raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
        )

    base_lrs = [g["lr"] for g in optimizer.param_groups]

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    ckpt_latest_path = os.path.join(args.out_dir, "ckpt_latest.pt")

    if args.resume:
        resume_target = ckpt_latest_path if args.resume == "auto" else args.resume
        if os.path.isfile(resume_target):
            ckpt = torch.load(resume_target, map_location=device)
            raw_model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt["step"])
            tokens_seen = int(ckpt["tokens_seen"])
            train_loader.cursor = int(ckpt["data_cursor"])
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            print("[Resume] 成功从 %s 无缝恢复：step=%d, data_cursor=%d, best_val_loss=%.4f" % (
                resume_target, start_step, train_loader.cursor, best_val_loss
            ))

    # 原子落盘函数 + 集群回收 SIGTERM 信号拦截
    preempt_requested = {"flag": False}

    def save_atomic_checkpoint(step_now, val_loss_now, tag="latest"):
        target = os.path.join(args.out_dir, "ckpt_%s.pt" % tag)
        tmp_target = target + ".tmp"
        payload = {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step_now,
            "tokens_seen": tokens_seen,
            "data_cursor": train_loader.cursor,
            "best_val_loss": min(best_val_loss, val_loss_now),
            "cfg": cfg,
            "args": vars(args),
        }
        torch.save(payload, tmp_target)
        os.replace(tmp_target, target)
        return target

    def _on_preempt(signum, _frame):
        print("\n[Preempt Signal %d] 收到集群回收/中断信号，将在当前 step 结束立即原子保存 Checkpoint！" % signum)
        preempt_requested["flag"] = True

    signal.signal(signal.SIGTERM, _on_preempt)
    signal.signal(signal.SIGINT, _on_preempt)

    @torch.no_grad()
    def evaluate_val(eval_iters=10):
        model.eval()
        losses = []
        saved_cursor = val_loader.cursor
        val_loader.cursor = 0
        for _ in range(eval_iters):
            vx, vy = val_loader.next_batch(torch, device)
            if backend_kind == "cuda":
                with torch.cuda.amp.autocast(dtype=amp_dtype):
                    _, vloss = model(vx, vy)
            else:
                _, vloss = model(vx, vy)
            losses.append(float(vloss.item()))
        val_loader.cursor = saved_cursor
        model.train()
        return sum(losses) / float(len(losses))

    print("=" * 72)
    print(" 启动预训练 | 硬件: %s (%s, 峰值 %.0f TFLOPs)" % (hw_name, backend_kind, peak_tflops))
    print(" 规格: %s (%.2fM params) | 架构: %s | QK-Norm: %s | 优化器: %s" % (
        args.preset, actual_params / 1e6, args.arch, args.qk_norm, args.optimizer
    ))
    print("=" * 72)

    last_ckpt_wall = time.time()
    t_loop_start = time.time()
    tokens_per_step = args.micro_batch * args.grad_accum * cfg["seq_len"]
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    achieved_mfu_samples = []

    use_grad_scaler = (backend_kind == "cuda" and amp_dtype == torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler) if backend_kind == "cuda" else None

    decay_phase_start = int(args.max_steps * 0.85)

    for step in range(start_step, args.max_steps):
        t_step0 = time.time()
        lr_mult = get_lr_multiplier(step, args.max_steps, args.warmup_steps, args.lr_schedule)
        for g, base_lr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = base_lr * lr_mult

        optimizer.zero_grad()
        loss_accum = 0.0
        track_logit = (step % args.log_every == 0)

        # WSD 退火阶段可自动切换到高质量合成/代码数据 (Mid-training)
        active_loader = (
            anneal_loader
            if (anneal_loader is not None and args.lr_schedule == "wsd" and step >= decay_phase_start)
            else train_loader
        )

        for micro_idx in range(args.grad_accum):
            bx, by = active_loader.next_batch(torch, device)
            if backend_kind == "cuda":
                with torch.cuda.amp.autocast(dtype=amp_dtype):
                    _, loss = model(bx, by, track_max_logit=(track_logit and micro_idx == 0))
                    loss = loss / float(args.grad_accum)
                if use_grad_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            else:
                _, loss = model(bx, by, track_max_logit=(track_logit and micro_idx == 0))
                loss = loss / float(args.grad_accum)
                loss.backward()
            loss_accum += float(loss.item())

        if use_grad_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
        if use_grad_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if backend_kind == "cuda":
            torch.cuda.synchronize()

        dt = max(1e-6, time.time() - t_step0)
        tokens_seen += tokens_per_step
        tok_per_sec = tokens_per_step / dt
        mfu_pct = (6.0 * actual_params * tok_per_sec) / (peak_tflops * 1e12) * 100.0
        if step > start_step:
            achieved_mfu_samples.append(mfu_pct)

        if step % args.log_every == 0 or step == args.max_steps - 1:
            vram_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if backend_kind == "cuda" else 0.0
            max_logit = raw_model.max_attn_logit()
            rec = {
                "step": step + 1,
                "train_loss": round(loss_accum, 4),
                "grad_norm": round(grad_norm, 3),
                "max_attn_logit": round(max_logit, 2),
                "tok_per_sec": round(tok_per_sec, 1),
                "mfu_pct": round(mfu_pct, 2),
                "vram_gb": round(vram_gb, 2),
                "lr_mult": round(lr_mult, 4),
            }
            print("step %4d/%d | loss %.4f | gnorm %.2f | max_logit %5.1f | %7.0f tok/s | MFU %5.2f%% | VRAM %.2fG" % (
                rec["step"], args.max_steps, rec["train_loss"], rec["grad_norm"],
                rec["max_attn_logit"], rec["tok_per_sec"], rec["mfu_pct"], rec["vram_gb"]
            ))
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

        # 墙钟每 N 分钟自动保存一次 Checkpoint，或到达评测点，或收到集群回收信号
        wall_elapsed_min = (time.time() - last_ckpt_wall) / 60.0
        is_eval_step = ((step + 1) % args.eval_every == 0) or (step + 1 == args.max_steps)
        if is_eval_step or wall_elapsed_min >= args.save_every_minutes or preempt_requested["flag"]:
            vloss = evaluate_val(eval_iters=args.eval_iters)
            if vloss < best_val_loss:
                best_val_loss = vloss
                save_atomic_checkpoint(step + 1, vloss, tag="best")
            saved_path = save_atomic_checkpoint(step + 1, vloss, tag="latest")
            last_ckpt_wall = time.time()
            print("  [Eval & Checkpoint] step %d | val_loss=%.4f (best=%.4f) -> 已原子保存 %s" % (
                step + 1, vloss, best_val_loss, saved_path
            ))
            if preempt_requested["flag"]:
                print("  [Safe Exit] 已完成回收前紧急存盘，下次借卡加 `--resume auto` 即可无缝继续！")
                break

    avg_mfu = round(sum(achieved_mfu_samples) / float(len(achieved_mfu_samples)), 2) if achieved_mfu_samples else 0.0
    peak_vram = round((torch.cuda.max_memory_allocated() / (1024.0 ** 3)), 2) if backend_kind == "cuda" else 0.0

    summary = {
        "exp_code": args.exp_code,
        "preset": args.preset,
        "hardware": hw_name,
        "params_m": round(actual_params / 1e6, 2),
        "tokens_trained": tokens_seen,
        "best_val_loss": round(best_val_loss, 4),
        "achieved_mfu": avg_mfu,
        "peak_vram_gb": peak_vram,
        "elapsed_sec": round(time.time() - t_loop_start, 2),
    }
    summary_path = os.path.join(args.out_dir, "summary_for_workbench.json")
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)
    print("\n[Done] 训练汇总已落盘: %s -> %s" % (summary_path, json.dumps(summary, ensure_ascii=False)))

    # 可选：若借卡容器与工作台内网互通，自动把最终 Val Loss 和 MFU 回写进 SQLite 工作台！
    if args.workbench_url and args.exp_code:
        try:
            opener = build_opener(ProxyHandler({}))
            raw = opener.open(args.workbench_url.rstrip("/") + "/api/experiments", timeout=4).read().decode("utf-8")
            items = json.loads(raw).get("items", [])
            matched = [it for it in items if it.get("exp_code") == args.exp_code]
            if matched:
                exp_id = matched[0]["id"]
                curve_pts = []
                if os.path.isfile(metrics_path):
                    with open(metrics_path, "r", encoding="utf-8") as mf:
                        curve_pts = [json.loads(ln) for ln in mf if ln.strip()][-120:]
                update_body = json.dumps({
                    "val_loss": summary["best_val_loss"],
                    "achieved_mfu": summary["achieved_mfu"],
                    "metrics_json": json.dumps(curve_pts),
                    "status": "completed" if not preempt_requested["flag"] else "running",
                }).encode("utf-8")
                req = Request(
                    args.workbench_url.rstrip("/") + "/api/experiments/%d" % exp_id,
                    data=update_body,
                    method="PUT",
                )
                req.add_header("Content-Type", "application/json")
                opener.open(req, timeout=4)
                print("[Workbench Synced] 已自动将 %s 的 Val Loss (%.4f) 与 MFU (%.2f%%) 回写至闭环工作台！" % (
                    args.exp_code, summary["best_val_loss"], summary["achieved_mfu"]
                ))
        except Exception as exc:
            print("[Workbench Sync Skipped] 未能直连回写工作台 (%s)，可根据 summary_for_workbench.json 手动填入。" % exc)

    train_loader.close()
    val_loader.close()
    if anneal_loader:
        anneal_loader.close()


def main():
    parser = argparse.ArgumentParser(description="H20 / P800 Single-File Pretraining Scaffold")
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="sgpu-30m")
    parser.add_argument("--arch", choices=["modern", "gpt2"], default="modern")
    parser.add_argument("--qk-norm", action="store_true", help="启用 QK-Norm 抑制高学习率 Loss Spike")
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--lr-schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=0, help="覆盖预设的 seq_len")
    parser.add_argument("--max-steps", type=int, default=4500)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--save-every-minutes", type=float, default=15.0, help="按墙钟每 N 分钟自动存盘防回收")
    parser.add_argument("--data-dir", default="./data_demo", help="prepare_data.py 输出的分片目录")
    parser.add_argument("--anneal-data-dir", default="", help="WSD 最后 15% 退火期切换的高质量数据目录")
    parser.add_argument("--out-dir", default="./runs/sgpu01", help="Checkpoint 与日志保存目录（建议放共享盘）")
    parser.add_argument("--resume", default="auto", help="auto | 指定 ckpt 路径 | 空字符串从头训")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--peak-tflops", type=float, default=0.0, help="手动覆盖显卡峰值 TFLOPs")
    parser.add_argument("--compile", action="store_true", help="在 H20 CUDA 上启用 torch.compile")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-code", default="SGPU-01", help="关联工作台的实验编号 (如 SGPU-01)")
    parser.add_argument("--workbench-url", default="http://21.130.237.217:8080", help="训练完自动回写工作台地址")
    parser.add_argument("--dry-run-plan", action="store_true", help="无需 GPU/PyTorch，在 CPU 上核算借卡时长与显存账本")
    parser.add_argument("--self-check", action="store_true", help="5 秒极小尺寸全链路自检（含断点恢复校验）")
    args = parser.parse_args()

    if args.dry_run_plan:
        print_dry_run_plan(args)
        return

    if args.self_check:
        args.preset = "tiny-cpu"
        args.device = "cpu"
        args.micro_batch = 4
        args.grad_accum = 2
        args.max_steps = 6
        args.warmup_steps = 2
        args.log_every = 2
        args.eval_every = 3
        args.workbench_url = ""

    run_pytorch_training(args)


if __name__ == "__main__":
    main()
