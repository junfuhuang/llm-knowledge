# -*- coding: utf-8 -*-
"""
In-App Chinese Study Guide & Live Source Code Reader Engine.
Provides rich, structured Chinese lessons, key formulas, runnable commands,
self-check Q&A, external textbook links, and highlighted local source code slices
for every roadmap milestone and experiment in the workbench.
"""

import os
from backend.db import BASE_DIR


STARTER_DIR = os.path.join(BASE_DIR, "starter-kit")
ALLOWED_SOURCE_FILES = {
    "prepare_data.py": os.path.join(STARTER_DIR, "prepare_data.py"),
    "pretrain.py": os.path.join(STARTER_DIR, "pretrain.py"),
    "posttrain_grpo.py": os.path.join(STARTER_DIR, "posttrain_grpo.py"),
    "evaluate.py": os.path.join(STARTER_DIR, "evaluate.py"),
    "starter-README.md": os.path.join(STARTER_DIR, "README.md"),
}


def read_source_slice(file_key, start_line=1, end_line=9999):
    path = ALLOWED_SOURCE_FILES.get(file_key)
    if not path or not os.path.isfile(path):
        return {"file": file_key, "lines": [], "total_lines": 0}
    with open(path, "r", encoding="utf-8") as f:
        all_lines = f.read().splitlines()
    total = len(all_lines)
    s = max(1, int(start_line))
    e = min(total, int(end_line))
    sliced = [{"num": idx, "text": all_lines[idx - 1]} for idx in range(s, e + 1)]
    return {
        "file": file_key,
        "rel_path": "starter-kit/" + ("README.md" if file_key == "starter-README.md" else file_key),
        "start_line": s,
        "end_line": e,
        "total_lines": total,
        "lines": sliced,
    }


def build_roadmap_tutorial(item):
    """Match a roadmap item to a tailored, deep Chinese lesson + live local code walkthrough."""
    title = item.get("title", "")
    track = item.get("track", "pretrain")
    pillar = item.get("pillar", "")
    ext_links = []
    if item.get("resource_url"):
        ext_links.append({"label": item.get("resource_name", "原版公开教材"), "url": item["resource_url"]})

    # 1. 单卡破冰 30M 完整预训练
    if "单卡破冰" in title or "30M" in title:
        ext_links.extend([
            {"label": "Karpathy nanoGPT 极简源码 ↗", "url": "https://github.com/karpathy/nanoGPT"},
            {"label": "Stanford CS336 课程主页 ↗", "url": "https://stanford-cs336.github.io/"},
        ])
        return {
            "lesson_title": "第 1 课：从零打通单卡 30M 预训练全链路（数据分片 → 梯度累积 → MFU → 断点续训）",
            "overview": (
                "这是你死磕核心的第一战！目标不是调包跑分，而是把『一段原始文本怎么变成二进制分片、怎么切出 (x, y) 错位预测对、"
                "单卡如何用梯度累积等效大 Batch、怎么算真实算力利用率 MFU、以及临时借卡如何做到被杀零丢失续训』全链路亲手跑通。"
            ),
            "sections": [
                {
                    "heading": "一、Next-Token Prediction 的数据本质：错位一位的 (x, y) 二进制流",
                    "body": (
                        "1. 预训练不需要人工标注标签！先用分词器把整批文档压成一维 `uint16` 整数流写入 `train.bin`（每 Token 仅占 2 字节，3 亿 Token 仅 ~600MB）。\n"
                        "2. 训练时用 `mmap` 零拷贝映射磁盘文件：每次取长度为 `T + 1` 的连续切片 `chunk`，前 `T` 个词 `x = chunk[:-1]` 作为输入，"
                        "后 `T` 个词 `y = chunk[1:]` 就是每个位置要预测的『下一个词』真值！\n"
                        "3. 初始随机权重下，模型对词表 V（如 50304）每个词瞎猜概率为 1/V，因此第 0 步的理论初始 Loss 必然约等于 `-ln(1/50304) ≈ 10.82`——这是检验你代码有没有写错的第一把尺子！"
                    ),
                },
                {
                    "heading": "二、单卡炼丹两大工程支柱：BF16 混合精度 + 梯度累积 (Gradient Accumulation)",
                    "body": (
                        "1. 工业界预训练需要较大的 Global Batch（如每步吃 6.5 万~50 万 Tokens）梯度才稳。只有 1 张卡时怎么办？\n"
                        "2. 用 `for micro_idx in range(grad_accum):` 循环跑多次前向+反向，每次把 `loss / grad_accum` 再 `.backward()` 把梯度累加在参数 `.grad` 上，"
                        "攒够步数最后调一次 `optimizer.step()`。数学上与多卡同步大 Batch **100% 等价**！\n"
                        "3. 在 H20 / 昆仑芯 P800 上拥有 96GB 大显存，记得优先把 `micro_batch` 开大（如 32 或 64）、减小 `grad_accum`，吃满矩阵乘算力。"
                    ),
                },
                {
                    "heading": "三、短期借卡生命线：原子 Checkpoint + 精确数据游标 `data_cursor`",
                    "body": (
                        "向公司按需借卡随时可能到期回收。看右侧 `pretrain.py` 第 565 行：\n"
                        "• 先写临时文件 `.pt.tmp` 再调用 `os.replace` 原子替换（哪怕写到一半断电也不会损坏旧存档）；\n"
                        "• 存档里同时保存了 `model`、`optimizer`、`step` 和 **`train_loader.cursor`**（读到了 `.bin` 文件第几个字节），下次借卡加 `--resume auto` 就能严丝合缝接着训！"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "# 1. 无卡期：现在就在 CPU 终端生成演示二进制分片并核算 H20/P800 借卡时长\n"
                "python3 prepare_data.py --mode demo --out-dir ./data_demo --vocab-size 384\n"
                "python3 pretrain.py --dry-run-plan --preset sgpu-30m\n\n"
                "# 2. 借到 H20 或 P800 容器后：先 5 秒自检，再正式跑 SGPU-01 (H20 约 13 分钟跑完！)\n"
                "python3 pretrain.py --self-check --data-dir ./data_demo --out-dir ./runs/check\n"
                "python3 pretrain.py --preset sgpu-30m --micro-batch 32 --grad-accum 2 --data-dir /cfs/bins/sgpu01 --out-dir /cfs/runs/sgpu01 --resume auto --exp-code SGPU-01 --compile"
            ),
            "self_checks": [
                "自检 1：如果词表大小是 384（demo 模式），训练第 1 步打印出的合理初始 Loss 应该接近多少？（答：ln(384) ≈ 5.95）",
                "自检 2：为什么梯度累积循环里必须写 `loss = loss / grad_accum` 再 `backward()`？（答：因为 cross_entropy 默认对 micro_batch 求均值，累加 K 次如果不除以 K，总梯度就会放大 K 倍，等价于学习率偷偷放大了 K 倍！）",
                "自检 3：实测每秒吞吐 380,000 tok/s，模型参数 28.8M，在 H20 (148 TFLOPS) 上实测 MFU 是多少？（答：6 × 28.8e6 × 3.8e5 / 148e12 ≈ 44.4%）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · 数据游标加载器 (L139-186)", "file": "pretrain.py", "start": 139, "end": 186},
                {"label": "pretrain.py · 原子存档与主训练循环 (L563-685)", "file": "pretrain.py", "start": 563, "end": 685},
                {"label": "starter-kit 操作手册", "file": "starter-README.md", "start": 1, "end": 120},
            ],
            "external_links": ext_links,
        }

    # 2. 手写 BPE 与现代 Transformer 组件 (RoPE / RMSNorm / SwiGLU / GQA)
    if "BPE" in title or "RoPE" in title:
        ext_links.extend([
            {"label": "Stanford CS336 Assignment 1 PDF (强烈推荐) ↗", "url": "https://stanford-cs336.github.io/"},
            {"label": "Karpathy minbpe 参考仓库 ↗", "url": "https://github.com/karpathy/minbpe"},
        ])
        return {
            "lesson_title": "第 2 课：手写 Byte-BPE 分词器与现代 Transformer 四大标配积木（RMSNorm · RoPE · GQA · SwiGLU）",
            "overview": (
                "从 2019 年的 GPT-2 到如今的 Llama 4 / Qwen3 / DeepSeek-V4，Transformer 骨干发生了四处决定性的『现代化改造』。"
                "右边直接附上了本仓库零封装的实现源码，逐行对照就能彻底吃透！"
            ),
            "sections": [
                {
                    "heading": "一、Byte-Level BPE 分词器（右侧 `prepare_data.py` L34-103）",
                    "body": (
                        "• 为什么不直接按字符训？序列太长，注意力算力 $O(T^2)$ 爆炸；为什么不按空格切词？中英文/代码无法统一且会出现未登录词 `<UNK>`。\n"
                        "• Byte-BPE 做法：先把任何 UTF-8 字符串转成 `0~255` 字节数组（永不出现 `<UNK>`！），然后循环统计相邻字节对 `(a, b)` 出现频次，"
                        "把最高频的一对合并成新词号 `256, 257, ...` 直到达到目标词表大小（如 5万~15万）。"
                    ),
                },
                {
                    "heading": "二、现代架构改造 1 & 2：Pre-RMSNorm 与 SwiGLU 门控前馈网（右侧 `pretrain.py` L250, L333）",
                    "body": (
                        "• **Pre-RMSNorm**：把归一化从残差加法之后移到子层输入端（Pre-Norm，保证残差主干梯度直通到底层），并去掉传统 LayerNorm 里的减均值（Mean-centering）和偏置项，只除均方根 $\\text{RMS}(x) = \\sqrt{\\frac{1}{d}\\sum x_i^2 + \\epsilon}$（注意平方求和必须转 `.float()` FP32 防溢出！），省算力且同样稳定。\n"
                        "• **SwiGLU**：用三个无偏置矩阵 `down(SiLU(gate(x)) * up(x))` 替代老式两层 `GELU`。为了保持总参数量与老式 `4d` MLP 相当，中间隐藏维通常取 $\\frac{8}{3}d$ 并向上对齐到 64 的倍数（迎合 Tensor Core 对齐要求）。"
                    ),
                },
                {
                    "heading": "三、现代架构改造 3 & 4：RoPE 旋转位置编码与 GQA 分组查询注意力（右侧 `pretrain.py` L260-331）",
                    "body": (
                        "• **RoPE**：废除绝对位置向量相加，改为把每个 Head 的向量两两分组看作二维复平面向量，按位置 $m$ 旋转角度 $m\\theta_i$。妙处在于内积 $\\langle R_m q, R_n k \\rangle$ 只依赖相对距离 $(m - n)$，天然具备相对位置感知与长文本扩窗潜力！\n"
                        "• **GQA**：例如 8 个 Query 头共享 2 个或 4 个 KV 头（`repeat_interleave`）。训练效果几乎不掉，但推理和强化学习采样时的 **KV Cache 显存直接砍半或砍到 1/4**！"
                    ),
                },
            ],
            "commands": (
                "# 在当前终端直接运行手写 Byte-BPE 并观察压缩率与词表合并效果：\n"
                "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/prepare_data.py --mode demo --vocab-size 512"
            ),
            "self_checks": [
                "自检 1：看 `pretrain.py` L256，`RMSNorm.forward` 为什么要先 `x.float()` 算完再 `.type_as(x)` 转回 BF16？（答：BF16 尾数仅 7 位，通道平方均值在激活值较大时极易精度损失或上溢）",
                "自检 2：当 `n_embd = 512` 时，SwiGLU 的中间维度按 8/3 * 512 对齐 64 倍数是多少？（答：1365 -> 对齐为 1408，单层 MLP 参数 = 3 × 512 × 1408）",
                "自检 3：RoPE 是作用在 Q、K、V 哪几个张量上的？（答：只作用在 Q 和 K 上！V 不做旋转）",
            ],
            "code_tabs": [
                {"label": "prepare_data.py · 手写 Byte-BPE (L34-103)", "file": "prepare_data.py", "start": 34, "end": 103},
                {"label": "pretrain.py · RMSNorm + RoPE + GQA + SwiGLU (L250-364)", "file": "pretrain.py", "start": 250, "end": 364},
            ],
            "external_links": ext_links,
        }

    # 3. 6ND FLOPs & 显存账本 & MFU
    if "6ND" in title or "显存账本" in title:
        return {
            "lesson_title": "第 3 课：一张表算清大模型显存账本、训练算力 6ND 与 MFU",
            "overview": "面试与实战必考基本功：不用跑代码，拿到参数量 N 和序列长度，30 秒内手算出会不会 OOM、需要借几小时卡。",
            "sections": [
                {
                    "heading": "一、为什么预训练总计算量约等于 6·N·D？",
                    "body": (
                        "• 对于形状为 `[M, K] × [K, N]` 的矩阵乘法，每个输出元素做 K 次乘加（1 次乘 + 1 次加 = 2 FLOPs），前向计算量为 `2·参数量·Token数 = 2ND`。\n"
                        "• 反向传播需要对激活求导（`2ND`）+ 对权重求导（`2ND`），合计 `4ND`。\n"
                        "• 前向 + 反向总计 = **`6 · N_active · D`**！（若是开启全部重计算的 Activation Checkpointing，前向重算一次则约为 `8ND`；若是 MoE 模型，N 取每 Token 实际激活参数量 `N_active`）。"
                    ),
                },
                {
                    "heading": "二、BF16 + AdamW 混合精度静态显存：为什么是 16 Bytes / 参数？",
                    "body": (
                        "假设模型有 $\\Phi$ 个参数（例如 1B = $10^9$ 参数）：\n"
                        "1. BF16 前向/反向权重：$2\\Phi$ Bytes\n"
                        "2. BF16 梯度：$2\\Phi$ Bytes\n"
                        "3. AdamW 优化器状态：为了防止 BF16 下 `w = w - lr * update` 小更新被舍入吃掉（Stagnation），必须存一份 **FP32 主权重（$4\\Phi$）+ FP32 一阶动量 $m$（$4\\Phi$）+ FP32 二阶动量 $v$（$4\\Phi$）= $12\\Phi$ Bytes**！\n"
                        "合计静态显存 = **$16\\Phi$ Bytes**（即 1B 模型光静态状态就要占 ~16 GB，不含激活值！）。"
                    ),
                },
            ],
            "commands": (
                "# 用脚本直接对比 30M / 60M / 85M / 124M 的 6ND 算力与显存拆分：\n"
                "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/pretrain.py --dry-run-plan --preset sgpu-124m"
            ),
            "self_checks": [
                "自检 1：如果换用多卡 ZeRO-2（切分优化器状态 + 梯度），单卡静态显存公式变成什么？（答：2Φ + (2Φ + 12Φ) / 卡数）",
                "自检 2：MoE 模型（总参 16B，激活 2B）：算训练耗时看哪个参数量？算静态权重显存看哪个参数量？（答：算 FLOPs 耗时看激活参数 2B；算显存看总参数 16B！）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · 借卡账本与 6ND 推导代码 (L58-132)", "file": "pretrain.py", "start": 58, "end": 132},
            ],
            "external_links": ext_links,
        }

    # 4. Loss Spike / QK-Norm / Smol Playbook / Muon
    if "Loss Spike" in title or "Muon" in title or "Smol" in title:
        return {
            "lesson_title": "进阶实战课：Loss Spike 诊断修复（QK-Norm）与新一代 Muon 优化器",
            "overview": "论文里只画平滑下降曲线，真实预训练最常遇到的是训到一半突然梯度爆炸 Loss 冲上天。本节结合 `pretrain.py` 源码直击工业界标准解法。",
            "sections": [
                {
                    "heading": "一、为什么中后期会突然爆发 Loss Spike？怎么用 QK-Norm 根治？",
                    "body": (
                        "• 在高学习率或低精度训练中，部分注意力头的 Q、K 权重范数不断增长，导致点积 `Q @ K^T / sqrt(d)` 出现高达 100+ 的极端大值，Softmax 进入饱和区梯度瞬间畸变。\n"
                        "• 解法（看右侧 `pretrain.py` L291-319）：在旋转位置编码前对每个头的 Q 和 K 分别加一层极轻量的 `RMSNorm(head_dim)`（即 `--qk-norm`），强制把点积上界锁在可控范围内，同时监控每步 `max_attn_logit`。"
                    ),
                },
                {
                    "heading": "二、为什么 Muon 优化器比 AdamW 收敛更快？（右侧 `pretrain.py` L412-484）",
                    "body": (
                        "• AdamW 对矩阵每个元素独立做标量缩放，容易被少数高奇异值方向主导更新。\n"
                        "• **Muon** 对 2D 权重矩阵的动量做 **5 步 Newton-Schulz 矩阵正交化**（纯矩阵乘 $X \\leftarrow aX + bXX^TX + c(XX^T)^2X$，无需昂贵 SVD 分解），把各个奇异值方向的更新步长拉平，在相同 Token 数下通常能比 AdamW 更快压低 Loss！注意：Embedding、LM Head 和 1D Norm 参数仍必须走 AdamW。"
                    ),
                },
            ],
            "commands": (
                "# SGPU-02 对照实验：高学习率 lr=3e-3 下对比开/关 --qk-norm\n"
                "python3 pretrain.py --preset sgpu-60m --lr 3e-3 --out-dir ./runs/no_qknorm\n"
                "python3 pretrain.py --preset sgpu-60m --lr 3e-3 --qk-norm --out-dir ./runs/with_qknorm\n\n"
                "# SGPU-03 对照实验：切换内置纯 PyTorch Muon 优化器\n"
                "python3 pretrain.py --preset sgpu-85m --qk-norm --optimizer muon --lr-schedule wsd"
            ),
            "self_checks": [
                "自检：为什么 Token Embedding 和 Output Head 不能用 Muon 正交化更新？（答：Embedding 本质是稀疏查表而非稠密线性变换层，做全局矩阵正交化会污染未激活低频词向量）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · QK-Norm 与 Max Logit 监控 (L275-331)", "file": "pretrain.py", "start": 275, "end": 331},
                {"label": "pretrain.py · Newton-Schulz Muon 优化器实现 (L412-485)", "file": "pretrain.py", "start": 412, "end": 485},
            ],
            "external_links": ext_links,
        }

    # 5. 后训练核心：手写 GRPO / DAPO / SFT Loss Masking
    if track == "posttrain" or "GRPO" in title or "DAPO" in title or "SFT" in title or "DPO" in title:
        ext_links.extend([
            {"label": "RLHF Book 在线免费教材 (Nathan Lambert) ↗", "url": "https://rlhfbook.com/"},
            {"label": "verl 工业级开源 RL 框架 ↗", "url": "https://github.com/volcengine/verl"},
        ])
        return {
            "lesson_title": "后训练核心精讲：从 Loss-Masked SFT 冷启动到零黑盒手写 GRPO / DAPO 强化学习",
            "overview": (
                "本节对应右侧 `starter-kit/posttrain_grpo.py` 完整源码！带你彻底看懂 DeepSeek-R1 为什么能省掉 Critic 价值网络、"
                "可验证规则奖励怎么写、以及 DAPO 是怎么靠 Clip-Higher 解决强化学习中期『策略熵归零停止探索』的。"
            ),
            "sections": [
                {
                    "heading": "一、SFT 冷启动第一铁律：Prompt Loss Masking (`ignore_index = -100`)",
                    "body": (
                        "看右侧 `posttrain_grpo.py` L253-267：预训练是对整段文本所有 Token 算预测损失；而指令微调 SFT 输入的是 `[用户问题 Prompt + 模型回答 Answer]`。\n"
                        "我们不希望模型去背诵『用户会怎么提问』，因此把 Prompt 区间对应的标签 `y` 全部填成 `-100`，`F.cross_entropy(..., ignore_index=-100)` 就只会对 `<think>...</think><answer>...</answer>` 回答部分反传梯度！"
                    ),
                },
                {
                    "heading": "二、GRPO 为什么比传统 PPO 省显存且更稳？（右侧 L366-399）",
                    "body": (
                        "• 传统 PPO 需要额外维护一个和策略模型一样大的 Critic 网络来估计每个 Token 的状态价值 Baseline，显存翻倍且价值估计常不准。\n"
                        "• **GRPO** 直接对同一道题采样 $G$ 条回答（如 $G=8$），用客观规则判分得到 $(r_1, \\dots, r_G)$，直接用组内相对分 $A_i = \\frac{r_i - \\text{mean}(r)}{\\text{std}(r) + \\epsilon}$ 当作该条回答所有生成 Token 的优势函数！比组平均分高的回答涨概率，比平均分低的降概率。"
                    ),
                },
                {
                    "heading": "三、DAPO 防翻车两大杀器：Clip-Higher 与有效梯度组监控（右侧 L390-425）",
                    "body": (
                        "1. 如果某道题太简单（8 条全对 `r=[1.25,...,1.25]`）或太难（8 条全错 `r=[0,...,0]`），`std == 0` 导致优势全为 0，这一组对梯度毫无贡献！因此日志专门打印 `valid_grp` 监控有效题目占比。\n"
                        "2. 标准对称裁剪 `clip(ratio, 1-0.2, 1+0.2)` 会卡住原本概率只有 `0.01` 的好思路词（一步最多涨到 `0.012`），导致高频套话迅速占领分布、策略熵归零。**Clip-Higher** 把上界放宽到 `1 + 0.28`（下界仍 `1 - 0.20`），给低概率正确探索留足生长空间！"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "# 1. 无卡期核算 4B 基座在 H20 vs P800 上的 GRPO 显存与采样耗时\n"
                "python3 posttrain_grpo.py --dry-run-plan --base-params-b 4.0 --group-size 8\n\n"
                "# 2. 借到 H20/P800 后：零外部下载跑通内置算术推理沙箱 SFT冷启动 -> GRPO 涌现全过程！\n"
                "python3 posttrain_grpo.py --mode sandbox-grpo --sft-warmup-steps 100 --steps 150 --group-size 8 --exp-code POST-01"
            ),
            "self_checks": [
                "自检 1：看 L415，为什么 Per-Token KL 写成 `exp(ref - new) - (ref - new) - 1` 而不是简单的 `new - ref`？（答：`new - ref` 单样本可能为负数导致梯度方向抖动，而 `e^x - x - 1 >= 0` 恒非负且期望严格等于真实 KL 散度！）",
                "自检 2：为什么单张 96GB H20 跑 7B/8B GRPO 时开启 LoRA 能省下十几 GB 显存？（答：不仅省了 97% 的 AdamW 优化器状态，而且关闭 LoRA 权重就是现成的冻结 Reference Model，无需在显存里存第二份 16GB 基座权重！）",
            ],
            "code_tabs": [
                {"label": "posttrain_grpo.py · 客观规则奖励函数 (L96-135)", "file": "posttrain_grpo.py", "start": 96, "end": 135},
                {"label": "posttrain_grpo.py · Loss-Masked SFT 冷启动 (L238-281)", "file": "posttrain_grpo.py", "start": 238, "end": 281},
                {"label": "posttrain_grpo.py · GRPO + Clip-Higher 主循环 (L358-438)", "file": "posttrain_grpo.py", "start": 358, "end": 438},
            ],
            "external_links": ext_links,
        }

    # 6. 科学评测、BPB、Pass@k 与 13-gram 数据去污染专课
    if "评测" in title or "去污染" in title or "Pass@k" in title or pillar == "Eval & Flywheel":
        ext_links.extend([
            {"label": "EleutherAI lm-evaluation-harness ↗", "url": "https://github.com/EleutherAI/lm-evaluation-harness"},
            {"label": "LiveCodeBench 动态防污染基准 ↗", "url": "https://livecodebench.github.io/"},
        ])
        return {
            "lesson_title": "训后科学打分专课：BPB 跨词表评估、Base 选项似然、无偏 Pass@k 与 13-gram 去污染",
            "overview": (
                "本节直接对应右侧 `starter-kit/evaluate.py` 完整源码！教你彻底分清『预训练基座怎么测』与『后训练推理模型怎么测』，"
                "并用去污染和双向消偏把虚假跑分挡在门外。"
            ),
            "sections": [
                {
                    "heading": "一、预训练 Base 模型两大铁律：BPB 与选项对数似然（右侧 L49-59, L266-288）",
                    "body": (
                        "1. **为什么不能直接比 val_loss？** 词表越大的模型切出来的 Token 越少、单 Token 预测难度越高，因此表面 `val_loss` 更大！除以 `ln(2) × 每Token字节数` 换算成 **Bits-Per-Byte (BPB)** 才是绝对公平的压缩率指标。\n"
                        "2. **Base 模型不会答题怎么办？** 不能靠正则抠生成文本，而是把 `题干 + 选项A/B/C/D` 拼起来分别算回答区间的条件对数概率均值，选概率最高的一项（这正是 MMLU / HellaSwag 的真实算法）。"
                    ),
                },
                {
                    "heading": "二、后训练推理模型金标准：无偏 Pass@1 vs Pass@k 与 Maj@k（右侧 L62-87）",
                    "body": (
                        "• 对每道题采样 $n$ 次（如 $n=8$）答对 $c$ 次，必须使用 Codex 无偏组合公式 $1 - \\binom{n-c}{k}/\\binom{n}{k}$ 计算 `Pass@k`。\n"
                        "• **诊断意义**：如果 `Pass@1` 低（14%）但 `Pass@8` 高（42%），说明知识已在基座内，做 GRPO 强化学习必能大幅提分；如果 `Pass@16` 都很低，说明基座根本没见过该类知识，硬跑 RL 也没用，得回退做 Mid-training 补数据！"
                    ),
                },
                {
                    "heading": "三、13-gram 去污染体检与开放问答双向消偏（右侧 L103-147）",
                    "body": (
                        "• 训前/训后跑一次 13-gram 哈希交集扫描，确保测试集没有混入训练语料。\n"
                        "• 用裁判模型做 A vs B 胜率对比时，必须测 `(A, B)` 和 `(B, A)` 两次，抵消大模型偏爱第一个回答的 Position Bias。"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "# 1. 现在即可在 CPU 终端跑通四大核心测评与去污染算法自检：\n"
                "python3 evaluate.py --mode demo-verify\n\n"
                "# 2. 借卡训完模型后一键多维打分并自动推送至工作台『05 · 测评成绩单』：\n"
                "python3 evaluate.py --mode eval-hf --hf-model /cfs/runs/qwen3_grpo --stage-tag GRPO-RL --exp-code POST-01"
            ),
            "self_checks": [
                "自检 1：如果模型 A (val_loss=2.0, 2.5 bytes/tok) 与模型 B (val_loss=2.7, 3.8 bytes/tok) 对比，谁的真实语言建模能力更强？（答：B 的 BPB=1.025 < A 的 BPB=1.154，B 更强！）",
                "自检 2：做完 SFT 后发现数学 Pass@1 涨了 25%，但通用语料 BPB 恶化了 0.15，这叫什么现象？（答：灾难性遗忘 / Alignment Tax 过高，通常因 SFT 学习率过大或数据过于窄域导致）",
            ],
            "code_tabs": [
                {"label": "evaluate.py · BPB / 无偏Pass@k / 13-gram去污染 (L49-148)", "file": "evaluate.py", "start": 49, "end": 148},
                {"label": "evaluate.py · Base似然 + NIAH + 推理打分与回写 (L250-355)", "file": "evaluate.py", "start": 250, "end": 355},
            ],
            "external_links": ext_links,
        }

    # 7. 通用结构化导读（覆盖分布式 5D 并行、Mid-training、vLLM 推理、第四赛道高阶选修）
    return {
        "lesson_title": "专题导读：" + title,
        "overview": "本节点属于【%s · %s】支柱。建议对照下方核心要点精读原版资料，并去『02 · 6 维技术报告矩阵』横向对比各家工业界实现，最后将结论沉淀进本节点笔记。" % (
            track, pillar
        ),
        "sections": [
            {
                "heading": "一、本节核心攻克目标（Deliverable）",
                "body": item.get("deliverable", ""),
            },
            {
                "heading": "二、精读与实操方法建议",
                "body": (
                    "1. 先点击下方『外部原版教材/代码库直达』阅读对应章节，重点抓取它解决的物理瓶颈（显存墙、通信墙、采样墙还是分布偏移）；\n"
                    "2. 打开工作台『02 · 6 维技术报告矩阵』切到横向对比表，看 DeepSeek / OLMo 3 / Qwen3 / vLLM 在这一维度是怎么落地的；\n"
                    "3. 若已有阶段笔记：%s" % (item.get("study_notes") or "（暂未填写，可在下方直接记录你的推导心得）")
                ),
            },
        ],
        "commands": (
            "# 可随时使用 starter-kit 中的双推演器辅助核算资源：\n"
            "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/pretrain.py --dry-run-plan --preset sgpu-85m\n"
            "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/posttrain_grpo.py --dry-run-plan --base-params-b 4.0"
        ),
        "self_checks": [
            "通关标准自查：我能否不看资料，向同事在白板上 3 分钟讲清本节技术解决了什么瓶颈、代价是什么？",
        ],
        "code_tabs": [
            {"label": "starter-kit 实战命令手册", "file": "starter-README.md", "start": 1, "end": 120},
            {"label": "pretrain.py 完整源码", "file": "pretrain.py", "start": 1, "end": 135},
            {"label": "posttrain_grpo.py 完整源码", "file": "posttrain_grpo.py", "start": 1, "end": 135},
        ],
        "external_links": ext_links,
    }
