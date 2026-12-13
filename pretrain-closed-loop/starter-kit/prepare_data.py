#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
无卡期数据预处理脚本 (Zero-Dependency CPU Data Preprocessor & Minimal Byte-BPE)
=============================================================================
设计目的：
  在还没申请 GPU（H20 / P800）之前，先在 CPU 开发机上把原始文本分词并打包成紧凑的
  uint16 二进制流文件 (`train.bin`, `val.bin`, `meta.json`) 存入公司共享网盘（CFS/NAS）。
  借到卡后训练脚本直接通过 mmap 零拷贝秒级读取，不浪费一分钟宝贵的借卡时间！

支持三种模式：
  1. 零依赖内置教学自检（包含一个从零手写的 80 行 Byte-Level BPE 分词器，对应 CS336 作业1）：
     python3 prepare_data.py --mode demo --out-dir ./data_demo --vocab-size 512

  2. 处理本地/共享盘上的真实 TXT 或 JSONL 语料（支持内置 BPE，或自动调用 tiktoken）：
     python3 prepare_data.py --mode text --input /cfs/corpus.txt --out-dir /cfs/bins/sgpu01 --tokenizer auto

  3. 在装有 HuggingFace datasets + tiktoken 的环境中直接拉取 FineWeb-Edu / TinyStories 切片：
     python3 prepare_data.py --mode hf --hf-dataset roneneldan/TinyStories --max-tokens 300000000 --out-dir /cfs/bins/tinystories_300m
"""

import argparse
import array
import json
import os
import sys
import time
from collections import Counter


# =====================================================================
# 1. 从零手写极简 Byte-Level BPE 分词器 (对应 Stanford CS336 Stage 1)
# =====================================================================
class SimpleByteBPE(object):
    """
    教学级纯 Python Byte-Level BPE 分词器（0-255 基础字节 + 迭代合并高频相邻对）。
    便于初学者一眼看懂 GPT/Llama 分词器底层究竟在做什么。
    """

    def __init__(self):
        self.merges = []       # list of ((id_a, id_b), new_id)
        self.vocab_size = 256

    def train(self, text, target_vocab_size=512, max_train_bytes=200000):
        raw_bytes = text.encode("utf-8")[:max_train_bytes]
        ids = list(raw_bytes)
        num_merges = max(0, min(target_vocab_size, 32768) - 256)
        self.merges = []

        for i in range(num_merges):
            if len(ids) < 2:
                break
            pair_counts = Counter(zip(ids, ids[1:]))
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            new_id = 256 + i
            self.merges.append((best_pair, new_id))
            ids = self._apply_merge(ids, best_pair[0], best_pair[1], new_id)

        self.vocab_size = 256 + len(self.merges)
        return self.vocab_size

    @staticmethod
    def _apply_merge(ids, a, b, new_id):
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for (a, b), new_id in self.merges:
            ids = self._apply_merge(ids, a, b, new_id)
        return ids

    def decode(self, ids):
        inv_map = {idx: bytes([idx]) for idx in range(256)}
        for (a, b), new_id in self.merges:
            inv_map[new_id] = inv_map[a] + inv_map[b]
        raw = b"".join(inv_map.get(idx, b"?") for idx in ids)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self):
        return {
            "type": "simple_byte_bpe",
            "vocab_size": self.vocab_size,
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges],
        }


# =====================================================================
# 2. 二进制 uint16 分片写入器 (零 NumPy 依赖，使用标准库 array('H'))
# =====================================================================
def write_uint16_bin(filepath, token_ids):
    if sys.byteorder != "little":
        arr = array.array("H", token_ids)
        arr.byteswap()
    else:
        arr = array.array("H", token_ids)
    with open(filepath, "ab") as f:
        arr.tofile(f)


def build_demo_corpus(repeat_blocks=2500):
    blocks = [
        "Pretraining large language models requires clean data, stable optimization, and memory efficiency.\n",
        "RoPE encodes relative token positions while RMSNorm and SwiGLU stabilize deep Transformer blocks.\n",
        "QK-Norm prevents attention logit explosion and eliminates mid-training loss spikes under high learning rates.\n",
        "Warmup-Stable-Decay schedules allow flexible checkpoint branching into high-quality annealing data.\n",
        "Kunlunxin P800 provides 345 TFLOPS BF16 compute while NVIDIA H20 offers native Hopper CUDA and FP8 support.\n",
    ]
    return "".join(blocks[i % len(blocks)] for i in range(repeat_blocks))


def run_demo_mode(args):
    t0 = time.time()
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    text = build_demo_corpus(repeat_blocks=3200)
    bpe = SimpleByteBPE()
    vocab_size = bpe.train(text, target_vocab_size=args.vocab_size)
    tokens = bpe.encode(text)

    split_idx = int(len(tokens) * 0.9)
    train_ids = tokens[:split_idx]
    val_ids = tokens[split_idx:]

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    for p in (train_path, val_path):
        if os.path.exists(p):
            os.remove(p)

    write_uint16_bin(train_path, train_ids)
    write_uint16_bin(val_path, val_ids)

    sample_decoded = bpe.decode(val_ids[:40])
    compression = len(text.encode("utf-8")) / float(max(1, len(tokens)))

    meta = {
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "compression_bytes_per_token": round(compression, 3),
        "tokenizer": bpe.to_dict(),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[Demo Data Ready] 耗时 %.2fs | 词表大小: %d | 压缩率: %.2f bytes/token" % (
        time.time() - t0, vocab_size, compression
    ))
    print("  -> train.bin : %d tokens (%s)" % (len(train_ids), train_path))
    print("  -> val.bin   : %d tokens (%s)" % (len(val_ids), val_path))
    print("  -> 解码抽检  : %r" % sample_decoded[:80])


def _get_fast_encoder(tokenizer_choice, sample_text, target_vocab_size):
    if tokenizer_choice in ("auto", "tiktoken"):
        try:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")  # 50257 vocab, fits in uint16 (<65535)!
            return "tiktoken_gpt2", 50304, lambda s: enc.encode_ordinary(s) + [enc.eot_token], None
        except ImportError:
            if tokenizer_choice == "tiktoken":
                raise RuntimeError("未安装 tiktoken，请改用 --tokenizer byte-bpe 或安装 tiktoken")

    bpe = SimpleByteBPE()
    vsize = bpe.train(sample_text, target_vocab_size=target_vocab_size)
    return "simple_byte_bpe", vsize, bpe.encode, bpe.to_dict()


def run_text_mode(args):
    if not args.input or not os.path.isfile(args.input):
        raise ValueError("请通过 --input 指定存在的 UTF-8 文本或 JSONL 文件路径")
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    with open(args.input, "r", encoding="utf-8", errors="replace") as f:
        sample = f.read(250000)

    tok_name, vocab_size, encode_fn, bpe_dict = _get_fast_encoder(args.tokenizer, sample, args.vocab_size)
    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    for p in (train_path, val_path):
        if os.path.exists(p):
            os.remove(p)

    train_tokens = 0
    val_tokens = 0
    line_idx = 0
    buf_train = []
    buf_val = []

    with open(args.input, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{") and '"text"' in line:
                try:
                    line = json.loads(line).get("text", "")
                except Exception:
                    pass
            ids = encode_fn(line + "\n")
            line_idx += 1
            if line_idx % 20 == 0:
                buf_val.extend(ids)
                if len(buf_val) >= 65536:
                    write_uint16_bin(val_path, buf_val)
                    val_tokens += len(buf_val)
                    buf_val = []
            else:
                buf_train.extend(ids)
                if len(buf_train) >= 262144:
                    write_uint16_bin(train_path, buf_train)
                    train_tokens += len(buf_train)
                    buf_train = []
            if args.max_tokens and (train_tokens + len(buf_train)) >= args.max_tokens:
                break

    if buf_train:
        write_uint16_bin(train_path, buf_train)
        train_tokens += len(buf_train)
    if not buf_val and train_tokens > 100:
        # Ensure non-empty val shard even for tiny files
        buf_val = buf_train[:max(64, len(buf_train) // 10)]
    if buf_val:
        write_uint16_bin(val_path, buf_val)
        val_tokens += len(buf_val)

    meta = {
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "tokenizer_name": tok_name,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "tokenizer": bpe_dict,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[Text Data Ready] 分词器: %s (vocab=%d) | train=%d tokens | val=%d tokens -> %s" % (
        tok_name, vocab_size, train_tokens, val_tokens, args.out_dir
    ))


def run_hf_mode(args):
    try:
        from datasets import load_dataset
        import tiktoken
    except ImportError:
        raise RuntimeError("hf 模式需要安装 datasets 与 tiktoken：pip install datasets tiktoken")

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset(args.hf_dataset, name=args.hf_subset or None, split="train", streaming=True)

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    for p in (train_path, val_path):
        if os.path.exists(p):
            os.remove(p)

    train_tokens, val_tokens = 0, 0
    buf_train, buf_val = [], []

    for idx, row in enumerate(ds):
        text = row.get("text", "")
        if not text:
            continue
        ids = enc.encode_ordinary(text) + [enc.eot_token]
        if idx % 50 == 0:
            buf_val.extend(ids)
            if len(buf_val) >= 131072:
                write_uint16_bin(val_path, buf_val)
                val_tokens += len(buf_val)
                buf_val = []
        else:
            buf_train.extend(ids)
            if len(buf_train) >= 524288:
                write_uint16_bin(train_path, buf_train)
                train_tokens += len(buf_train)
                buf_train = []
                print("  已写入 %.2fM train tokens..." % (train_tokens / 1e6))
        if args.max_tokens and (train_tokens + len(buf_train)) >= args.max_tokens:
            break

    if buf_train:
        write_uint16_bin(train_path, buf_train)
        train_tokens += len(buf_train)
    if buf_val:
        write_uint16_bin(val_path, buf_val)
        val_tokens += len(buf_val)

    meta = {
        "vocab_size": 50304,
        "dtype": "uint16",
        "tokenizer_name": "tiktoken_gpt2",
        "hf_dataset": args.hf_dataset,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[HF Data Ready] train=%d tokens | val=%d tokens -> %s" % (train_tokens, val_tokens, args.out_dir))


def main():
    parser = argparse.ArgumentParser(description="Pretraining Binary Shard Preprocessor")
    parser.add_argument("--mode", choices=["demo", "text", "hf"], default="demo")
    parser.add_argument("--input", default="", help="输入 TXT 或 JSONL 路径 (--mode text)")
    parser.add_argument("--hf-dataset", default="roneneldan/TinyStories", help="HuggingFace 数据集名 (--mode hf)")
    parser.add_argument("--hf-subset", default="", help="例如 FineWeb-Edu 的 sample-10BT")
    parser.add_argument("--out-dir", default="./data_demo", help="输出二进制分片目录（建议指向共享网盘 CFS）")
    parser.add_argument("--tokenizer", choices=["auto", "byte-bpe", "tiktoken"], default="auto")
    parser.add_argument("--vocab-size", type=int, default=512, help="内置 Byte-BPE 目标词表大小")
    parser.add_argument("--max-tokens", type=int, default=300000000, help="最大处理训练 Token 数")
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo_mode(args)
    elif args.mode == "text":
        run_text_mode(args)
    else:
        run_hf_mode(args)


if __name__ == "__main__":
    main()
