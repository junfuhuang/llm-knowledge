# -*- coding: utf-8 -*-
"""
Full-Coverage In-App Chinese Study Guide & Live Source Code Reader Engine.
Covers every single stage and pillar across all 4 tracks with deep derivations,
formulas, engineering trade-offs, runnable commands, self-check Q&A, and live code slices.
"""

import os
from backend.db import BASE_DIR


STARTER_DIR = os.path.join(BASE_DIR, "starter-kit")
ALLOWED_SOURCE_FILES = {
    "prepare_data.py": os.path.join(STARTER_DIR, "prepare_data.py"),
    "pretrain.py": os.path.join(STARTER_DIR, "pretrain.py"),
    "posttrain_grpo.py": os.path.join(STARTER_DIR, "posttrain_grpo.py"),
    "evaluate.py": os.path.join(STARTER_DIR, "evaluate.py"),
    "bench_serving.py": os.path.join(STARTER_DIR, "bench_serving.py"),
    "dist_parallel_lab.py": os.path.join(STARTER_DIR, "dist_parallel_lab.py"),
    "starter-README.md": os.path.join(STARTER_DIR, "README.md"),
    "lecture-01.md": os.path.join(BASE_DIR, "knowledge-vault", "lectures", "01-pretrain-full-story.md"),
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
    rel_map = {
        "starter-README.md": "starter-kit/README.md",
        "lecture-01.md": "knowledge-vault/lectures/01-pretrain-full-story.md",
    }
    return {
        "file": file_key,
        "rel_path": rel_map.get(file_key, "starter-kit/" + file_key),
        "start_line": s,
        "end_line": e,
        "total_lines": total,
        "lines": sliced,
    }


def build_roadmap_tutorial(item):
    title = item.get("title", "")
    track = item.get("track", "pretrain")
    pillar = item.get("pillar", "")
    ext_links = []
    if item.get("resource_url"):
        rname = item.get("resource_name", "原版公开教材")
        if "karpathy/nanoGPT" in item["resource_url"] and "starter-kit" in rname:
            rname = "参考工程原型：Karpathy nanoGPT"
        ext_links.append({"label": rname + " ↗", "url": item["resource_url"]})

    # ---------------- TRACK 1: PRETRAIN ----------------
    if "单卡破冰" in title or "30M" in title:
        ext_links.append({"label": "Stanford CS336 课程主页 ↗", "url": "https://stanford-cs336.github.io/"})
        return {
            "lesson_title": "预训练第 1 课（故事全讲版）：一本书是如何变成大模型记忆的？——单卡预训练七幕全链路",
            "overview": "假设你面前是一块脑子一片空白的 GPU 芯片和几千亿字的网页与代码，怎么把知识塞进芯片权重里？整套预训练工程其实是一场环环相扣的『七幕接力赛』——我们顺着数据从硬盘流进显卡的方向娓娓道来。",
            "sections": [
                {
                    "heading": "第一幕：造字典与配食谱——为什么非选 Byte-Level BPE 不可？从 256 个裸字节到 20TB 全量转 ID",
                    "body": (
                        "开训前严格分**两条先后独立的离线流水线**：**阶段 A（离线造词典，只跑 1 次）**抽 ~100GB 浓缩组词语料组装并永久冰封 `tokenizer.json`；**阶段 B（全量切词压盘）**只读加载词典、**绝不去重且绝不打乱原文顺序**，把 20TB 全量书库逐词译成 `Token IDs` 灌入 `train.bin`。\n\n"
                        "• **方案淘汰赛（为什么老方案全死了？）**：① **整词切分（Word-level）**死于词形无穷膨胀与致命 `<UNK>` 失明症；② **单字符起步（Character-level）**死于全球 Unicode 约 15 万单字第 0 轮即占满预算（无力组多字词组导致英文代码碎成 `a~z` 单字母引发 $O(T^2)$ 算力暴涨 20 倍，中文推理也慢近一倍），若只收常用单字又会复活 `<UNK>`；③ **Byte-Level BPE** 退到底层 `0~255` UTF-8 单字节（初始第 0 轮仅 256 行、含 **`0` 个汉字**；`0~127` 为 ASCII，`128~255` 为无独立字义的字节碎片），仅花 256 个坑位消灭 `<UNK>`，把 99.8% 名额留给高频字词两两粘合（与 WordPiece/Unigram 对下游 `.bin` 训练完全零耦合）。\n"
                        "• **词表规模 U 型生死拔河（`10万~25万` 甜点区）**：① **太小（`256`）死于序列拉长 5 倍**：训练 Attention $O(T^2)$ 炸 25 倍；推理自回归每吐 1 个词，都要把几十 GB 模型权重从显卡**大仓库（如 H20 96GB HBM3）**经带宽传送带（H20 `4.0 TB/s`）往仅 `~80MB` 的**片上 SRAM 小车间**搬一遍，Token 碎 12 倍就要串行多搬 12 趟！② **太大（`2000万`）死于首尾矩阵爆显存 + 长尾冷门词饿死**：`Embedding` 就像 2000 万行的大 Excel 表，每步只更新出场词那几行，排后 1500 万名的冷门词组全程只出场 2 次，里面仍是随机初始化噪声，上线一触发就胡言乱语！\n"
                        "• **抢票算术、中英去重差异与三项体检**：① `1GB≈10亿字节`，75GB 英文（1B/字）= **750 亿字母**，而 13GB 中文（3B/字）仅 = **43 亿汉字**（基数差 17 倍且合出双字词需耗 5 张门票），故 100GB 组词池必须**加权过采样中文（如 35%）与代码（20%）**；② 预分词正则隔离标点并强拆数字 `'2026'->'2','0','2','6'` 救算术；**合并同类项计数只发生在阶段 A 统计草稿纸上**（阶段 B 绝不去重保完整上下文），且**只有天然带空格/括号的英文与代码能切成短单词高效合并同类项，无空格连写的中文只能按标点断句、拆成 `0~255` 长串老实硬合**；③ 开训前必做独立集**压缩率（中文 ≥1.6 字/Token）、100% 无损往返、废词率（抓 Base64 脏数据污染）**三项体检，线上切词实行**词组 ID → 单字 ID → `128~255` UTF-8 原始单字节 ID** 三级阶梯兜底！"
                    ),
                },
                {
                    "heading": "第二幕：藏书阁的暴力美学——为什么绝不用 MySQL，而是裸露的 uint16 / uint32 二进制格子？",
                    "body": (
                        "洗干净的万亿 Token 绝不会放进 MySQL 数据库！因为数据库擅长按索引随机查某一行（`WHERE id=9527`），SQL 解析、B+ 树寻址与锁开销极大，CPU 跑满也喂不饱 1 张 GPU 的零头；预训练只需要像消防水枪一样按顺序每秒把几 GB 数据灌进显卡，因此**上卡前 100% 压成扁平连续二进制文件 `.bin`**（仅离线清洗阶段用 `Parquet / JSONL.zst`）。\n\n"
                        "• **`uint16` 与 `uint32` 的 65536 分水岭**：词表 `< 65536` 时（GPT-2 `50257`、Llama-2 `32000` 及本课演示），每个词用 **2 字节 `uint16`** 存储，直接省一半硬盘与带宽；现代多语言模型词表突破 `65536`（如 Qwen3 `151,936`）则统一用 **4 字节 `uint32`**（上限 42.9 亿永不溢出；Megatron-LM 预处理源码正是读取 `len(tokenizer)` 自动在 `uint16/uint32` 间切换）。\n"
                        "• **亲手扒开 `train.bin` 的 12 个真实字节**：假设 `<eos>=0, 今=10, 天=258, 好=500, Hi=1000`，把两篇短文『今天好』和『Hi』首尾紧挨拼成 `[10, 258, 500, 0, 1000, 0]`，硬盘上的 `train.bin` 没有任何表头、括号或换行，精确只有 **12 字节**（小端序）：\n"
                        "```text\n"
                        "硬盘字节位置:  00 01 | 02 03 | 04 05 | 06 07 | 08 09 | 10 11\n"
                        "真实十六进制:  0A 00 | 02 01 | F4 01 | 00 00 | E8 03 | 00 00\n"
                        "还原十进制ID:    10  |  258  |  500  |   0   | 1000  |   0\n"
                        "对应原始文字:   \"今\" |  \"天\"  |  \"好\" | <eos> | \"Hi\"  | <eos>\n"
                        "```"
                    ),
                },
                {
                    "heading": "第三幕：翻书、出题与防串戏——mmap 取景框、(x, y) 错位预测与 6×6 文档内遮罩",
                    "body": (
                        "对照右屏第 1 个标签 `L139–186`，看数据如何走过**三级接力**并防串戏：\n"
                        "1. **硬盘 → `mmap` 页缓存 → PCIe 进显存**：`L156` `mmap.mmap` 给几百 GB 的 `.bin` 架上滑动取景框，走到哪操作系统才映射哪几 KB（零内存压力）；`L173` 转成 `int64`（PyTorch GPU 查表算子硬性要求 64 位下标）；`L180` `.to(device)` 顺着主板 PCIe 总线推进 GPU HBM3 显存，此后运算全在卡内闭环。\n"
                        "2. **错位一位同时考 T 道题（`L160, L174-175`）**：取 `T+1` 个词 `[今, 天, 天, 气, 好]`，`x = t[:-1]` 为输入，`y = t[1:]` 为右移一位的答案，一次矩阵乘 **4 个位置同时并行考 4 道预测题**，榨干每个 Token！\n"
                        "3. **两篇无关文章拼在一个窗口里怎么既零浪费又不串戏？** 连续拼接省去了 `<pad>` 空白符算力浪费；为防止后一篇『红烧肉』回头看到前一篇『量子』，现代框架传入与 Transformer 掩码注意力同源的**文档内遮罩（Intra-Document Mask）**，在 `<eos>` 处一刀切成互不干扰的小下三角（`✕` 填 `-∞` 权重归零，FlashAttention 甚至直接跳过左下角全零块不计算）：\n"
                        "```text\n"
                        "当前词 \\ 允许回头看谁:   量   子  <eos> | 红   烧   肉\n"
                        "1. 量                 [ ✓   ✕    ✕   | ✕   ✕   ✕ ]\n"
                        "2. 子                 [ ✓   ✓    ✕   | ✕   ✕   ✕ ]\n"
                        "3. <eos>              [ ✓   ✓    ✓   | ✕   ✕   ✕ ]\n"
                        "----------------------+--------------+------------\n"
                        "4. 红 (记忆彻底清零!)  [ ✕   ✕    ✕   | ✓   ✕   ✕ ]  <-- 绝不串戏看到\"量子\"！\n"
                        "5. 烧                 [ ✕   ✕    ✕   | ✓   ✓   ✕ ]\n"
                        "6. 肉                 [ ✕   ✕    ✕   | ✓   ✓   ✓ ]\n"
                        "```"
                    ),
                },
                {
                    "heading": "第四幕 & 第五幕：开机验钞机 ln(V)、BF16 指数秘密与梯度累积记账铁律（右屏第 2 标签 L620-666）",
                    "body": (
                        "• **开机第 1 秒必盯验钞机 `ln(V)`**：刚随机初始化的模型对 $V$ 个词均匀瞎猜（概率 $1/V$），第 0 步交叉熵 Loss **必须约等于 $\\ln(V)$**（词表 50304 为 `10.82`，词表 151936 为 `11.93`，演示词表 384 为 `5.95`）。若偏离太远或第 1 步跌到 `0.01`，说明初始化炸了或掩码漏了偷看到答案！\n"
                        "• **为什么首选 `BF16` 而非 `FP16`？** 同样 16 位省一半显存，老 `FP16` 指数仅 5 位（超过 `65504` 就溢出变 `NaN`，必须挂 `GradScaler`）；而现代 `BF16` 保留了和 `FP32` 完全相同的 **8 位宽指数**，数值范围极宽，天生免缩放器防溢出！\n"
                        "• **梯度累积与梯度裁剪（`L642-665`）**：单卡分 `grad_accum` 小批算，`.backward()` 会把梯度用 `+=` 累加在账本上暂不改权重。**生死铁律：`L647` 必须先写 `loss = loss / grad_accum`**（漏除就等于把学习率偷偷放大 `grad_accum` 倍当场训炸！）；最后在 `L660` 用 `clip_grad_norm_(..., 1.0)` 给全局梯度总长限速防脏数据猛踹方向盘，再调 `L665` `optimizer.step()` 正式改一次权重。"
                    ),
                },
                {
                    "heading": "第六幕 & 第七幕：6ND 算力出勤率 MFU 与借卡防回收双护盾（右屏第 2 标签 L565-587, L673）",
                    "body": (
                        "• **`6ND` 里神奇的 `6` 从哪来？（`L673`）** 1 个参数吃 1 个 Token：前向做 1 次乘加（`2 FLOPs`）+ 反向传误差给上一层（`2 FLOPs`）+ 反向算自身权重梯度（`2 FLOPs`）= **固定 `6 FLOPs`**！拿到 96GB H20/P800 后，把 `micro_batch` 开大、减小 `grad_accum`，即可减少小核启动空隙，把 MFU 拉上 **45%~50%+**。\n"
                        "• **卡被回收了凭什么还能保存状态？靠两道互补防线**：\n"
                        "  1. **应对 95% 集群正常回收（`L586` 拦截 `SIGTERM` 30 秒退房通知）**：公司 K8s/Slurm 到期或抢占容器时，会先发 `SIGTERM` 信号并留 **15~30 秒宽限期**（此时 GPU 仍完全可用！），超时才 `kill -9`。`L586` 接住信号后花 0.2 秒算完当前步，立刻花 1 秒把显存家当落盘再体面退出，实现零丢失！\n"
                        "  2. **应对 5% 突发断电（定时存档 + `L578-579` `.tmp -> os.replace` 原子替换）**：真拔电源那一秒任何代码都跑不了，靠每 10 分钟定时存档兜底；且写盘时**先写进 `.pt.tmp`，写完整再调操作系统微秒级原子改名 `os.replace` 覆盖 `ckpt_latest.pt`**——哪怕写一半断电，坏的只是 `.tmp`，10 分钟前的完整旧档毫发无损！存档同时打包 `model + optimizer 动量 + step + data_cursor 翻书游标`，下次借卡 `--resume auto` 无缝续命。"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "python3 prepare_data.py --mode demo --out-dir ./data_demo --vocab-size 384\n"
                "python3 pretrain.py --dry-run-plan --preset sgpu-30m\n"
                "# 借到 H20/P800 后直接开跑：\n"
                "python3 pretrain.py --preset sgpu-30m --micro-batch 32 --grad-accum 2 --data-dir /cfs/bins/sgpu01 --out-dir /cfs/runs/sgpu01 --resume auto --exp-code SGPU-01 --compile"
            ),
            "self_checks": [
                "自检 1：若换成 Qwen3 的 151,936 大词表，`.bin` 改存 `uint32` 后，右屏第 1 标签 L152、L167、L169 分别怎么改？第 0 步初始 Loss 约等于多少？（答：`// 4`、`cursor * 4`、`array('I')`；初始 Loss ≈ ln(151936) ≈ 11.93）",
                "自检 2：梯度累积里若忘了写 L647 的 `loss / grad_accum`，等价于把哪个超参偷偷放大了 `grad_accum` 倍？（答：有效学习率 / 梯度更新步长，极易几步内直接训成 NaN）",
                "自检 3：实测吞吐 380,000 tok/s、参数 28.8M，在 H20 (148 TF) 上 MFU 是多少？为什么断点存档必须连同 `data_cursor` 和 `optimizer` 动量一起存？（答：6×28.8e6×3.8e5/148e12 ≈ 44.4%；漏存游标会从头重吃旧数据过拟合，漏存动量会在续训瞬间踹出 Loss 尖峰）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · 数据游标加载器 (L139-186)", "file": "pretrain.py", "start": 139, "end": 186},
                {"label": "pretrain.py · 原子存档与训练主循环 (L563-695)", "file": "pretrain.py", "start": 563, "end": 695},
                {"label": "完整故事讲义 Markdown 原文", "file": "lecture-01.md", "start": 1, "end": 999},
            ],
            "external_links": ext_links,
        }

    if "BPE" in title or ("RoPE" in title and "M-RoPE" not in title):
        return {
            "lesson_title": "预训练第 2 课：手写 Byte-BPE 分词器与现代 Transformer 四大标配积木（RMSNorm · RoPE · GQA · SwiGLU）",
            "overview": "逐行对照本仓库源码，彻底搞懂现代大模型相比原版 Vaswani Transformer / GPT-2 做的四项决定性架构升级。",
            "sections": [
                {
                    "heading": "一、Byte-Level BPE 选型权衡与两阶段全链路（对照右侧 `prepare_data.py` L34-103）",
                    "body": (
                        "1. **为什么选 Byte-Level BPE（`10万~25万` 词表）**：淘汰整词切分（死于 `<UNK>`）与单字符起步（15万单字挤满预算使英文代码退化为单字母）；词表太小（256）死于 $O(T^2)$ 算力暴涨与推理每吐 1 词都要从显存大仓库往 80MB SRAM 小车间重搬整份权重，词表太大（2000万）死于首尾矩阵爆显存与长尾冷门词只更新两三次『饿死』为随机噪声。\n"
                        "2. **阶段 A 造词表（`train`，L44-62）与中英去重差异**：因 1GB 英文有 10 亿字母而 1GB 中文仅 3.3 亿汉字，需在 ~100GB 组词采样池对中文/代码过采样，并用正则隔离标点、单拆数字 `0-9`；**合并同类项计数仅发生在阶段 A 统计草稿纸上，且仅天然带空格的英文/代码能切成短单词高效去重，无空格中文只能按标点断句拆成 `0~255` 长串硬合**，落盘前必做压缩率、无损往返与废词率（防 Base64 污染）三项体检。\n"
                        "3. **阶段 B 全量编码（`encode`，L76-81）**：绝不去重、100% 保原文词序转 ID 写入 `train.bin`，冷门表达实行**词组 ID → 单字 ID → `128~255` UTF-8 原始字节 ID** 三级阶梯兜底。"
                    ),
                },
                {
                    "heading": "二、Pre-RMSNorm 与 SwiGLU 门控前馈网络（右侧 `pretrain.py` L250, L333）",
                    "body": (
                        "• **Pre-RMSNorm**：放在残差分支入口保证主干恒等梯度流；省去减均值与偏置，仅除均方根（平方均值必须在 `.float()` FP32 下计算防溢出）。\n"
                        "• **SwiGLU**：`down(SiLU(gate(x)) * up(x))` 三矩阵门控结构；为保持与传统 `4d` 双矩阵相同参数量，隐藏维取 `8/3 * d` 并向上对齐到 64 的倍数。"
                    ),
                },
                {
                    "heading": "三、RoPE 旋转位置编码与 GQA 分组查询注意力（右侧 L260-331）",
                    "body": (
                        "• **RoPE**：把 Q、K 每两个相邻维度视为复平面向量旋转角度 $m\\theta_i$，使得点积仅依赖相对距离 $(m-n)$。\n"
                        "• **GQA**：多个 Query 头共享一组 K/V 头（如 8Q 共享 2KV），效果几乎无损，却把长上下文与强化学习采样时的 KV Cache 显存直接砍到 1/4！"
                    ),
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/prepare_data.py --mode demo --vocab-size 512",
            "self_checks": [
                "自检 1：RoPE 需要作用在 Value (V) 向量上吗？（答：不需要，只旋转 Q 和 K）",
                "自检 2：为什么 SwiGLU 隐藏维要向上取整到 64 或 128 的倍数？（答：满足 GPU/XPU Tensor Core 矩阵分块对齐，否则会退化到慢速非对齐 Kernel，MFU 暴跌）",
            ],
            "code_tabs": [
                {"label": "prepare_data.py · 手写 Byte-BPE (L34-103)", "file": "prepare_data.py", "start": 34, "end": 103},
                {"label": "pretrain.py · 四大现代架构组件 (L250-364)", "file": "pretrain.py", "start": 250, "end": 364},
                {"label": "第一讲 · 八步全推演故事原文", "file": "lecture-01.md", "start": 1, "end": 115},
            ],
            "external_links": ext_links,
        }

    if "6ND" in title or "显存账本" in title:
        return {
            "lesson_title": "预训练第 3 课：精确推导显存账本（16Φ + 激活值）、训练算力 6ND 与 MFU",
            "overview": "不跑代码就能在 30 秒内手算出任意参数规模的显存水位、训练耗时与最优芯片选型。",
            "sections": [
                {
                    "heading": "一、6ND 算力公式从哪来？",
                    "body": "每个线性层参数在前向传播做 1 次乘加（`2 FLOPs`），反向传播对输入激活求导（`2 FLOPs`）+ 对权重求导（`2 FLOPs`），合计每参数每 Token 消耗 **`6 FLOPs`**（若开启全层激活重计算则再加一次前向变为 `8ND`；MoE 模型中 N 取激活参数量 `N_active`）。",
                },
                {
                    "heading": "二、混合精度静态显存 16 Bytes/Param 拆解",
                    "body": "BF16 权重 (`2B`) + BF16 梯度 (`2B`) + AdamW 内部 FP32 主权重副本 (`4B`) + FP32 一阶动量 `m` (`4B`) + FP32 二阶动量 `v` (`4B`) = **`16 Bytes / 参数`**。若改用 Muon 优化器（仅需单动量缓冲），优化器状态可从 `12B` 降至约 `8B`。",
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/pretrain.py --dry-run-plan --preset sgpu-124m",
            "self_checks": [
                "自检：总参 16B、激活 2B 的 MoE 模型，单卡静态状态显存按 16B 还是 2B 算？（答：按总参数 16B 算，约 256GB，必须上多卡 EP/ZeRO 分片；但训练 FLOPs 按激活 2B 算！）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · 6ND 与显存账本计算源码 (L58-132)", "file": "pretrain.py", "start": 58, "end": 132},
            ],
            "external_links": ext_links,
        }

    if "torchtitan" in title or "代码骨架" in title:
        return {
            "lesson_title": "预训练第 4 课：工业级预训练代码骨架拆解（torchtitan / OLMo 工程规范）",
            "overview": "从几百行教学脚本迈向万卡工业级框架（PyTorch torchtitan / AI2 OLMo），核心多出了哪四层基础设施？",
            "sections": [
                {
                    "heading": "一、确定性流式数据加载（Stateful Streaming DataLoader）",
                    "body": "万亿 Token 数据绝不能一次性读入内存，也不能简单靠随机 `shuffle`（否则中断恢复时要么漏数据要么重复吃同一批高权重样本导致过拟合 Spike）。工业框架使用确定性分片队列 + 精确字节/样本偏移游标（与我们 `pretrain.py` 中的 `DeterministicBinShardLoader` 同理）。",
                },
                {
                    "heading": "二、异步分布式 Checkpoint（Async DCP）与看门狗监控",
                    "body": "百亿模型权重+优化器动辄数百 GB，同步写盘会让所有 GPU 空等几分钟。`torchtitan` 先把张量异步 D2H 拷到主机内存，后台线程慢慢落盘，GPU 立刻继续算下一步；同时配备 NCCL Flight Recorder 捕获死锁卡死节点。",
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/pretrain.py --self-check",
            "self_checks": [
                "自检：为什么断点续训除了恢复模型和优化器权重，还必须恢复随机数种子状态（RNG State）和学习率步数 `step`？（答：否则 Dropout/采样序列突变且 Warmup 重置会把刚训稳的权重冲坏）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · 状态保存与 SIGTERM 信号容错 (L550-615)", "file": "pretrain.py", "start": 550, "end": 615},
            ],
            "external_links": ext_links,
        }

    if "FineWeb" in title or "网页语料清洗" in title or "多模态辅助数据清洗" in title:
        return {
            "lesson_title": "数据工程精讲：万亿级语料清洗管线（FineWeb 去重过滤）与多模态合成反哺（Qwen3 路线）",
            "overview": "架构决定下限，数据决定上限！拆解现代 15T–36T Token 预训练语料是如何从脏乱的 CommonCrawl 网页炼成高密度知识金矿的。",
            "sections": [
                {
                    "heading": "一、FineWeb 万亿网页清洗四步流水线",
                    "body": (
                        "1. **URL 黑名单与语言识别（fastText）**：剔除成人/垃圾农场站点；\n"
                        "2. **文本提取（trafilatura）**：剥离 HTML 导航栏与广告样板（比老旧 WET 文本干净得多）；\n"
                        "3. **启发式质量过滤**：按标点比例、重复行比例、平均词长剔除机器生成乱码与 SEO 堆砌页；\n"
                        "4. **MinHash LSH 模糊去重**：FineWeb 最重要发现——**不能跨所有历史快照做全局死磕去重**（过度全局去重反而让留下的边缘怪异文本占比升高、下游掉点！），按单个 CommonCrawl 快照独立做 MinHash 去重效果最佳。"
                    ),
                },
                {
                    "heading": "二、模型质量分类器（FineWeb-Edu）与多模态文档解析（Qwen3 36T 核心）",
                    "body": (
                        "• 用大模型给几十万条样本打『教育推理价值分 (0-5分)』，再训一个极轻量的线性/小模型分类器横扫百亿网页，筛出高推理浓度子集，MMLU/GSM8K 提分立竿见影！\n"
                        "• 当纯网页见顶后，Qwen3 用视觉语言模型（VLM）大规模解析学术 PDF、教材扫描件里的复杂数学公式与表格，并用强模型改写合成教科书/代码注释，突破了 30T+ Token 的高质量瓶颈。"
                    ),
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/evaluate.py --mode demo-verify",
            "self_checks": [
                "自检：用大模型打分筛选高质量预训练语料时，最容易踩的坑是什么？（答：第一是与下游测试集重合造成隐性污染，必须跑 13-gram 去污染；第二是多样性丧失导致通用对话变干瘪）",
            ],
            "code_tabs": [
                {"label": "prepare_data.py · 流式语料切分与编码管线 (L183-265)", "file": "prepare_data.py", "start": 183, "end": 265},
                {"label": "evaluate.py · N-gram 数据去污染扫描器 (L90-132)", "file": "evaluate.py", "start": 90, "end": 132},
            ],
            "external_links": ext_links,
        }

    if "Loss Spike" in title or "Muon" in title or "Smol" in title:
        return {
            "lesson_title": "优化与稳定性精讲：Loss Spike 根因修复（QK-Norm / WSD 调度）与 Muon 矩阵正交化优化器",
            "overview": "把《Smol Training Playbook》最值钱的炼丹防翻车经验与新一代 Muon 优化器数学机理一次吃透。",
            "sections": [
                {
                    "heading": "一、Loss Spike 爆发机理与 QK-Norm + Z-Loss 双保险",
                    "body": "高学习率或长周期训练中，Q/K 投影权重范数缓慢膨胀导致注意力分数 `Q@K^T/sqrt(d)` 突破 100+，Softmax 梯度瞬间病态引发连锁梯度爆炸（可在『04 实验账本 -> SGPU-02 训练曲线』直观看到 `max_attn_logit` 先飙升、随后 `train_loss` 炸裂！）。对 Q/K 逐头加 `RMSNorm`（`--qk-norm`）几乎零算力成本即可彻底锁死点积上界。",
                },
                {
                    "heading": "二、WSD（Warmup-Stable-Decay）为什么取代了传统 Cosine 调度？",
                    "body": "Cosine 调度必须提前定死总训练 Token 数 D，中途想加数据就得重训；WSD 在前 85% 保持恒定高学习率（可随时存盘无限续训），随时可从任意 Stable Checkpoint 分叉出最后 15% 快速衰减期做低成本数据配比消融！",
                },
                {
                    "heading": "三、Muon 优化器（5 步 Newton-Schulz 正交化，右侧 L412-485）",
                    "body": "对 2D 隐藏层权重矩阵的动量做 $X_{k+1} = aX_k + b(X_k X_k^T)X_k + c(X_k X_k^T)^2 X_k$ 迭代，近似提取正交极因子，消除梯度大奇异值方向的垄断，收敛效率较纯 AdamW 提升显著（注意 Embedding 与 LM Head 仍须保留给 AdamW）。",
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/pretrain.py --preset sgpu-85m --qk-norm --optimizer muon --lr-schedule wsd --dry-run-plan",
            "self_checks": [
                "自检：遇到 Loss Spike 后，只调小 `grad_clip` 梯度裁剪阈值能根治吗？（答：治标不治本！一旦 Attention Logit 已经进入百级饱和区，裁剪后权重仍停留在病态区会反复连环炸，必须配合 QK-Norm 或回滚降 LR）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · QK-Norm 与 Max Logit 监控 (L275-331)", "file": "pretrain.py", "start": 275, "end": 331},
                {"label": "pretrain.py · Muon 优化器与 WSD 调度 (L412-502)", "file": "pretrain.py", "start": 412, "end": 502},
            ],
            "external_links": ext_links,
        }

    if "集合通信" in title or "NCCL" in title:
        return {
            "lesson_title": "多卡集合通信与排障专课：五大原语字节量手推 · Ring/Tree 拐点 · NVLink/RDMA 拓扑 · 重叠与 NCCL 死锁三板斧",
            "overview": "大模型算法岗面试与集群炼丹分水岭：不仅要会算每步传多少字节，还要能一眼看懂 `nvidia-smi topo -m`、用梯度分桶把慢网 MFU 救回 49%，并在 3 分钟内定位 NCCL 死锁掉队卡。",
            "sections": [
                {
                    "heading": "一、面试必手推：五大集合通信原语字节量公式 & Ring vs Tree 算法拐点",
                    "body": (
                        "设张量总字节数为 $M$（对于 BF16 参数/梯度，$M = 2\\Phi$），总卡数为 $N$：\n"
                        "1. **`Reduce-Scatter`（归约并切分，每卡拿 $1/N$ 结果）**：每卡发/收字节量均为 $\\frac{N-1}{N}M \\approx M$。\n"
                        "2. **`All-Gather`（从每卡 $1/N$ 拼回全量）**：每卡发/收字节量同样为 $\\frac{N-1}{N}M \\approx M$。\n"
                        "3. **`All-Reduce`（全归约）= `1 次 Reduce-Scatter` + `1 次 All-Gather`**：通信量严格等于 $2\\frac{N-1}{N}M \\approx 2M$！\n"
                        "   • **面试黄金推论**：为什么 **ZeRO-1 / ZeRO-2** 显存大降却**不增加一分钱额外通信**？因为 DDP 做 1 次 `All-Reduce`（$2M$），ZeRO-2 只是把它拆成反向时 1 次梯度 `Reduce-Scatter`（$M$）+ 更新后 1 次权重 `All-Gather`（$M$），总和仍是 **$2M$**！而 **ZeRO-3 / FSDP** 因为反向重算时还要额外 `All-Gather` 一次权重，变为 $3\\frac{N-1}{N}M \\approx 3M$（即 **1.5 倍 DDP 通信量**）！\n"
                        "4. **MoE `All-to-All`（专家并行灵魂，右侧 L246-290）**：每个 Token 按 Top-$k$ 路由发往目标专家卡，算完再 `All-to-All` 发回源卡，每层 **2 次 `All-to-All`**，单次单卡跨卡字节量约为 $\\frac{N-1}{N} \\cdot B \\cdot S \\cdot H \\cdot k \\cdot 2\\text{B}$。\n"
                        "5. **`Ring` vs `Double Binary Tree`（$\\alpha$-$\\beta$ 模型 $T = \\text{steps}\\cdot\\alpha + \\text{bytes}/\\text{BW}$）**：Ring 需 $2(N-1)$ 跳，大张量（几十 MB 梯度桶）带宽吃满 100%，但 64 卡以上小张量（如 TP 激活或 RL 标量）会被 $O(N)$ 启动延迟卡死；Tree 延迟仅 $2\\log_2 N$ 跳（64 卡快 **10 倍+**），NCCL 会按包大小自动在 Tree（小包）和 Ring（大包）间切换！"
                    ),
                },
                {
                    "heading": "二、一眼读懂 `nvidia-smi topo -m` 物理拓扑与跨机 `GPUDirect RDMA`（右侧 L652-708）",
                    "body": (
                        "• **单机内带宽鄙视链**：`NV12/NV18`（NVLink/NVSwitch 全互联，400–900 GB/s） $\\gg$ `PIX`（同 PCIe 交换机，~24 GB/s） $>$ `PHB/NODE`（同 CPU NUMA 域内） $\\gg$ **`SYS`（跨双路 CPU QPI/UPI 总线，带宽暴跌至 8–12 GB/s 且高抖动！）**。租用双路 4×4090 时若只用 2 卡，必看 `topo -m` 绑在同一 NUMA 的 `PIX` 卡对上！\n"
                        "• **跨机器救命机制 `GPUDirect RDMA`（GDR）**：让 IB / RoCE 网卡通过 PCIe Switch **直接读写 GPU 显存**，完全绕过主机 CPU 内存拷贝。一旦机器漏装 `nvidia-peermem` 内核模块或网卡与 GPU 跨了 `SYS` NUMA，NCCL 会静默退化回 `GPU -> CPU 内存 -> 网卡`（日志出现 `NET/IB : GDR 0`），跨机多卡速度瞬间慢 **3–5 倍**！"
                    ),
                },
                {
                    "heading": "三、计算与通信重叠（Overlap）三大工程杀手锏（右侧 L583-650 时间线推演）",
                    "body": (
                        "1. **DDP / ZeRO-2 逆序梯度分桶（Gradient Bucketing，默认 `25 MB`）**：反向传播从最后一层算出梯度起，凑满一个 25MB 桶立刻在独立通信 CUDA Stream 启动异步 `All-Reduce/Reduce-Scatter`，与前面各层的反向矩阵乘并行！**注意两头陷阱**：桶设太小（如 0.2MB）会被上万次 NCCL 启动延迟拖垮到 17% MFU；桶设太大（整个模型 1 个桶）则必须等反向全算完才能传，彻底失去重叠！\n"
                        "2. **FSDP 双流异步预取（Forward/Backward Prefetch）**：计算流正在算第 $l$ 层 GEMM 时，通信流提前异步 `All-Gather` 第 $l+1$ 层参数分片，算完立刻释放第 $l$ 层全量权重回 $1/N$ 分片。\n"
                        "3. **MoE `All-to-All` 双微批流水（DeepSeek DualPipe 核心）**：把当前微批的跨机专家 `All-to-All` 通信完全藏在另一半微批的 Attention / MLP 矩阵计算底下。"
                    ),
                },
                {
                    "heading": "四、算法工程师必背：NCCL 死锁（Watchdog Timeout）与慢卡排障三板斧",
                    "body": (
                        "1. **第一板斧：开启 Flight Recorder 秒抓死锁真凶 Rank**：启动脚本加 `export TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1`。超时崩溃时直接查哪个 Rank 少调了一次 Collective（最常见于 RL 采样空数据走了 `if len == 0: continue` 跳过了前向，其余卡在 FSDP `All-Gather` 无限死等！）。\n"
                        "2. **第二板斧：消灭 PyTorch 显存整理引发的『假慢卡/超时』**：当某个 Rank 遇到超长样本触发 CUDA Caching Allocator 显存不足时，会阻塞调用同步 `cudaFree/cudaMalloc`，整条 NCCL 通信环全部陪等几十秒！必加 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。\n"
                        "3. **第三板斧：云容器租卡防 `/dev/shm` 崩溃**：多卡机内通信重度使用共享内存，Docker 忘记加 `--ipc=host` 或 `--shm-size=32g` 会直接报 `NCCL WARN Call to posix_fallocate failed / Bus error`。"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "# 1) 运行 4 进程 Reduce-Scatter / All-Gather / Megatron-TP / MoE All-to-All 对拍 + 梯度分桶重叠 MFU 推演：\n"
                "python3 dist_parallel_lab.py --mode cpu-sim-verify --params-m 1500\n\n"
                "# 2) 运行硬件拓扑 (`nvidia-smi topo -m`) SYS 跨 NUMA 诊断、64卡 Ring vs Tree 延迟对比与 NCCL 排障医生：\n"
                "python3 dist_parallel_lab.py --mode comm-doctor"
            ),
            "self_checks": [
                "自检 1：BF16 混合精度下 7B 模型（参数字节 14GB），在 8 卡上跑 1 步 ZeRO-2 梯度+权重同步，每张卡总共发了多少 GB 数据？跑 FSDP (ZeRO-3) 呢？（答：ZeRO-2 为 2×(7/8)×14 = 24.5 GB，与 DDP 完全相同；FSDP 为 3×(7/8)×14 = 36.75 GB，正好是 1.5 倍！）",
                "自检 2：强化学习或变长训练中，Rank 2 抽到空样本直接 `continue` 跳过了 `model(x)`，为什么在 DDP 下有时能混过去（直到 backward 才卡住），而在 FSDP (ZeRO-3) 下进入 `model(x)` 第一层就会立刻全体死锁？（答：因为 FSDP 在前向 `model(x)` 每层入口都要全体 Rank 集合做 `All-Gather` 拼权重，少一个 Rank 到场当场卡死！）",
            ],
            "code_tabs": [
                {"label": "dist_parallel_lab.py · Ring RS/AG + TP + MoE All-to-All 手写实现 (L140-300)", "file": "dist_parallel_lab.py", "start": 140, "end": 300},
                {"label": "dist_parallel_lab.py · 分桶重叠 MFU 模拟器与 NCCL 拓扑排障医生 (L583-710)", "file": "dist_parallel_lab.py", "start": 583, "end": 710},
            ],
            "external_links": ext_links,
        }

    if "5D 并行" in title or "Ultra-Scale" in title:
        return {
            "lesson_title": "分布式系统精讲：一张图吃透 5D 并行（DP/ZeRO · TP · PP · CP · EP）与 ¥3 低成本多卡租用实战",
            "overview": "没有自有集群也能亲手跑通多卡并行！先在当前 CPU 跑通右侧 `dist_parallel_lab.py` 4 进程通信与张量切分，再花 ¥3 按时租 15 分钟 `4×RTX 4090` 实测真卡显存跳水与总线带宽。",
            "sections": [
                {
                    "heading": "一、五大并行维度核心机制与通信原语对照（右侧 `dist_parallel_lab.py` L36-225）",
                    "body": (
                        "1. **DP / ZeRO / FSDP（数据并行与状态分片）**：每卡吃不同数据 Batch；ZeRO-1 切优化器状态（12B/N），ZeRO-2 再切梯度（`Reduce-Scatter` + `All-Gather`），ZeRO-3/FSDP 连参数权重也切（前向反向动态 `All-Gather` 权重，右侧 L146-188 完整手写了 Ring 原语）。\n"
                        "2. **TP（张量并行，Megatron 列切+行切，右侧 L190-238）**：MLP 第一层按列切 `ColumnParallel`（无需通信直接过 SiLU），第二层按行切 `RowParallel` 出口做 **1 次 `All-Reduce`**（加上 Attention 共每层前向 2 次、反向 2 次 `All-Reduce`），**铁律：TP 严禁跨机，必须锁在单机高速域内！**\n"
                        "3. **PP（流水线并行）**：按层切分到不同机器，点对点传激活值（通信量极小，适合跨机慢速网），气泡率 `(PP - 1) / MicroBatches`（现代用 1F1B Interleaved 或 DeepSeek DualPipe 消除气泡）。\n"
                        "4. **CP（上下文序列并行，Ring-Attention）**：针对 128K–1M 超长序列，把序列维度 T 切到多卡，环状传递 KV 块重叠计算。\n"
                        "5. **EP（MoE 专家并行）**：不同卡驻留不同路由专家，Token 经 **`All-to-All`** 跨卡分发再汇聚。"
                    ),
                },
                {
                    "heading": "二、给你一套可直接背诵的集群并行切分口诀",
                    "body": "• 单卡塞得下 → 单卡/纯 DDP；\n• 单机多卡塞不下静态状态 → 开 **ZeRO-2 / ZeRO-3 (FSDP)**（例如 1.5B 模型在 4×4090 24GB 上跑 DDP 需 24.9GB 必爆显存，开 FSDP 瞬间降到 8.1GB！）；\n• 激活显存仍爆或模型 >30B → 机内开 **TP=2/4/8**，跨机叠加 **PP + ZeRO-1/2**；\n• 超长序列 (>64K) → 加 **CP**；细粒度 MoE → 加 **EP**。",
                },
                {
                    "heading": "三、个人无集群怎么练？15 分钟仅花 ¥3 的按时租卡实操清单",
                    "body": (
                        "• **国内高性价比首选**：在 **AutoDL / 仙宫云** 按量计费租 1 台 **`4×RTX 3090 (¥5/h)` 或 `4×RTX 4090 (¥8/h)`**（海外可选 **Vast.ai / RunPod / Prime Intellect** 租 `8×A100/H100 SXM NVLink`）。\n"
                        "• **PCIe vs NVLink 硬件必知**：消费级 4090 走主板 PCIe（`busbw ≈ 12~22 GB/s`），跑 FSDP/ZeRO 代码行为与 H100 100% 一致；若想测满血 TP 吞吐，选后缀带 `SXM / NVLink` 的 A800/H20/H100（`busbw ≥ 300 GB/s`）。\n"
                        "• **省钱铁律**：开机运行下方 `torchrun` 命令 → 15 分钟测完回传 `MGPU-01` → **立刻点『无卡模式关机/销毁』**，全程花费不到 3 块钱！"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "# 1) 现在无需 GPU！直接启动 4 进程验证 Ring Reduce-Scatter/All-Gather + Megatron TP 与 4x4090 显存账本：\n"
                "python3 dist_parallel_lab.py --mode cpu-sim-verify --params-m 1500\n\n"
                "# 2) AutoDL 租到 4x3090 / 4x4090 后一键真卡实测（测完立刻关机仅花 ¥2~3）：\n"
                "torchrun --nproc_per_node=4 dist_parallel_lab.py --mode torchrun --params-m 350 --exp-code MGPU-01"
            ),
            "self_checks": [
                "自检 1：为什么 TP（张量并行）一般绝不开到 16 或 32（跨节点）？（答：TP 每层都要同步 All-Reduce 激活，一旦跨机走慢速网，通信等待直接把 MFU 拖垮到 15% 以下！）",
                "自检 2：1.5B 模型在 4×RTX 4090 (24GB) 上跑纯 DDP 为什么会 OOM，开 FSDP(ZeRO-3) 后单卡大约降到多少 GB？（答：纯 DDP 每卡都要存完整 16B/param ≈ 24.9GB > 24GB；FSDP 把权重+梯度+优化器全除 4，单卡降至约 8.1GB）",
            ],
            "code_tabs": [
                {"label": "dist_parallel_lab.py · ZeRO/TP 显存账本与 4进程 Ring/TP 手写实现 (L36-245)", "file": "dist_parallel_lab.py", "start": 36, "end": 245},
                {"label": "dist_parallel_lab.py · 真多卡 torchrun 带宽探针与 DDP/ZeRO1/FSDP 实测 (L298-448)", "file": "dist_parallel_lab.py", "start": 298, "end": 448},
            ],
            "external_links": ext_links,
        }

    if track == "pretrain" and ("FP8" in title or "MLA" in title or "长上下文架构" in title):
        return {
            "lesson_title": "系统与架构协同精讲：FP8 细粒度混合精度训练 & 超长上下文注意力（MLA / CSA / Hybrid）",
            "overview": "拆解 DeepSeek-V3/V4 与 OLMo 3 最核心的两大效率杀器：如何把训练算力翻倍（FP8），又把百万上下文 KV Cache 砍掉 90%！",
            "sections": [
                {
                    "heading": "一、FP8 混合精度训练为什么不崩？（DeepSeek 细粒度缩放配方）",
                    "body": (
                        "• FP8 有两种格式：`E4M3`（尾数多精度高，用于前向权重与激活）和 `E5M2`（指数宽动态范围大，用于反向梯度）。\n"
                        "• 难点：SwiGLU 等层会出现个别通道数值极大的激活离群值（Outliers），若整个矩阵共用 1 个缩放因子，正常小值全被量化成 0！\n"
                        "• **解法**：激活采用 `1×128` Per-Token-Tile 在线动态缩放，权重采用 `128×128` Per-Block 缩放，且 Tensor Core 累加器每隔固定步晋升到 FP32 累加；同时 **Embedding、LM Head、RMSNorm、MoE 路由门控与主权重优化器状态严禁降到 FP8，必须保持 BF16/FP32**！"
                    ),
                },
                {
                    "heading": "二、超长上下文 KV 压缩三代演进：GQA → MLA → Hybrid Linear/Sparse",
                    "body": (
                        "1. **MLA（多头潜在注意力）**：把原本要缓存的所有头 K、V 联合低秩压缩为一个极短的潜在向量 $c_t^{KV}$（配合解耦的带 RoPE 小向量），推理时只缓存 $c_t^{KV}$，KV Cache 比 GQA 还能再省数倍且表达力更强！\n"
                        "2. **压缩稀疏注意力（CSA/HCA）与线性混合注意力（OLMo 3 路线）**：每 3~7 层 O(T) 线性注意力（恒定状态大小，零 KV 增长）配 1 层标准 Full Attention 保住精确大海捞针能力，让 1M 上下文训练与推理成本彻底平民化。"
                    ),
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/pretrain.py --dry-run-plan --preset sgpu-124m",
            "self_checks": [
                "自检：在你的 H20 (96GB) 上，开启 Hopper 原生 FP8 后峰值算力从多少提升到多少？（答：从 BF16 的 148 TFLOPS 直接翻倍至 296 TFLOPS！）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · GQA KV 头共享与硬件探测实现 (L200-330)", "file": "pretrain.py", "start": 200, "end": 330},
            ],
            "external_links": ext_links,
        }

    if "Mid-training" in title or "System Card" in title or "6 维横向对比" in title:
        return {
            "lesson_title": "Mid-training 退火范式与『Pre-training for RL』联合设计精讲",
            "overview": "现代预训练最重要的方法论转向：预训练不再结束于通用网页预测，而是通过 Mid-training 专门为后续强化学习铸造高推理潜力底座。",
            "sections": [
                {
                    "heading": "一、什么是 Mid-training（中期/退火训练）？黄金配比律是什么？",
                    "body": (
                        "• 在预训练最后 5%–15% Token（学习率快速衰减期），切入超高纯度的数学、代码仓库、形式化推理轨迹、多步工具调用日志以及 32K→128K→1M 长文档。\n"
                        "• **防熵坍塌铁律**：退火期绝不能 100% 只喂窄域合成思维链！必须保留 **30%–40% 高质量通用网页/百科回放**，否则模型语言分布会剧烈窄化（Entropy Collapse），不仅通用对话变傻，还会导致后续 GRPO 强化学习采不出多样化路径（`Pass@16` 上限锁死）。"
                    ),
                },
                {
                    "heading": "二、如何从闭源三巨头 System Card 反推前沿预训练方向？",
                    "body": "盯三个风向标：1) 新增的高危/专项评测集（如 GPT-6.3 的 KernelGen 1P 与 24h 数学研究，说明退火期喂了海量硬件算子与长时沙箱执行轨迹）；2) 原生模态边界（原始音视频流直输）；3) 新暴露的对齐副作用（如高持久性 Persistence 与停止边界警告的冲突）。",
                },
            ],
            "commands": "# 打开工作台『05 · 测评成绩单』，直观对比 Stage-A Base 与 Stage-B Mid-train 在 Pass@8 推理上限上的巨大跃升！",
            "self_checks": [
                "自检：怎么用测评指标判断你的 Mid-training 是否为后续 RL 打好了底子？（答：测 Base/Mid-train 模型的 `Pass@16` 或 `Pass@32`！只要 `Pass@k` 大幅抬升，哪怕 `Pass@1` 还不高，后续上 GRPO 必能大涨）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · WSD 退火期自动切换高质量数据集逻辑 (L620-660)", "file": "pretrain.py", "start": 620, "end": 660},
            ],
            "external_links": ext_links,
        }

    # ---------------- TRACK 2: POSTTRAIN & RL ----------------
    if "DPO" in title:
        return {
            "lesson_title": "后训练偏好对齐精讲：DPO 隐式奖励推导、Likelihood Displacement 陷阱与 On-Policy 迭代",
            "overview": "搞懂为什么 DPO 能省掉显式 Reward Model，以及为什么离线开源偏好集经常把模型训崩、必须转向 On-Policy 自采样 DPO。",
            "sections": [
                {
                    "heading": "一、DPO 核心公式物理直觉",
                    "body": (
                        "DPO 利用闭式最优策略关系，把奖励函数直接写成当前策略与冻结参考模型的对数概率比：$r(x, y) = \\beta \\log \\frac{\\pi_\\theta(y|x)}{\\pi_{\\text{ref}}(y|x)}$。\n"
                        "损失函数 $\\mathcal{L}_{\\text{DPO}} = -\\log \\sigma\\left(\\beta \\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\log \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)}\\right)$ 本质是在拉大好回答 $y_w$ 与差回答 $y_l$ 相对参考模型的边际分差。"
                    ),
                },
                {
                    "heading": "二、DPO 头号大坑：Likelihood Displacement 与离线分布偏移",
                    "body": (
                        "• 如果偏好对 $(y_w, y_l)$ 是别的模型（如 GPT-6）生成的离线数据，当前小模型对 $y_w$ 原本概率极低。训 DPO 时常常出现 **好回答 $y_w$ 和差回答 $y_l$ 的绝对概率同时暴跌**（只是 $y_l$ 跌得更快使差值变大），概率质量全挤到了乱码或超长废话上！\n"
                        "• **工业标准解法**：**On-Policy DPO**——用你刚 SFT 完的模型自己对每题采样 4~8 条回答，用规则/裁判挑出最好的一条和最差的一条组成同分布偏好对再训 DPO，极稳且不掉分！"
                    ),
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/posttrain_grpo.py --dry-run-plan --base-params-b 4.0",
            "self_checks": [
                "自检：DPO 里的温度超参 β（通常 0.05~0.2）设得太小会发生什么？（答：对参考模型 KL 约束过弱，模型会为了拉大分差迅速退化出重复词或乱码）",
            ],
            "code_tabs": [
                {"label": "posttrain_grpo.py · 参考模型冻结与对数概率计算 (L275-355)", "file": "posttrain_grpo.py", "start": 275, "end": 355},
            ],
            "external_links": ext_links,
        }

    if "verl" in title or "OpenRLHF" in title or "Agentic RL" in title or "在线策略蒸馏" in title:
        return {
            "lesson_title": "后训练高阶架构：verl 训推同卡切换引擎、多轮沙箱 Agentic RL 与 On-Policy 在线策略蒸馏",
            "overview": "当你吃透了手写版 `posttrain_grpo.py` 后，这一课带你无缝衔接工业界生产框架 `verl` 与 2026 最前沿的 Agentic RL / 在线蒸馏范式。",
            "sections": [
                {
                    "heading": "一、verl 为什么能把单卡/多卡 GRPO 提速 3–5 倍？（HybridEngine 同卡睡眠切换）",
                    "body": (
                        "• 朴素 PyTorch `model.generate()` 没有 PagedAttention 和 Continuous Batching，采样极慢。\n"
                        "• `verl` 在同一张 96GB H20 上同时编排 **vLLM/SGLang 推理引擎**与 **PyTorch FSDP 训练引擎**：采样阶段唤醒 vLLM 吃满 4.0TB/s 带宽极速生成；采样一结束让 vLLM 进入 **Sleep Mode（瞬间释放几十 GB KV Cache）**，原地把最新训练权重热同步给 vLLM，零跨网拷贝！"
                    ),
                },
                {
                    "heading": "二、多轮沙箱 Agentic RL 与 On-Policy Distillation（在线策略蒸馏）",
                    "body": (
                        "• **Agentic RL**：每条轨迹是 `[思考1 -> 调沙箱跑代码 -> 环境返回报错 Traceback -> 思考2修复 -> 提交通过]`。训练关键是**把所有环境返回的观察 Token（Traceback/工具输出）全部 Mask 掉不计入策略梯度**，只更新模型自己生成的思考和工具调用动作！\n"
                        "• **On-Policy Distillation（小模型提分捷径）**：让 1.5B/4B 小模型自己采样轨迹（避免离线 SFT 训练-推理解码分布不一致的 Exposure Bias），再请 70B+/MoE 旗舰教师模型在小模型采样出的每个位置给出 Top-K Logits 做逆向/前向 KL 对齐，算力开销远小于纯 RL 却能逼近旗舰推理表现！"
                    ),
                },
                {
                    "heading": "三、低成本多卡 `verl` 实操配方（AutoDL 租 `4×RTX 4090` 半小时仅花 ¥4）",
                    "body": (
                        "当你在 24GB 显卡上跑 3B/7B GRPO 时，租 1 台 `4×RTX 4090 (共 96GB)`，在 `verl` 启动参数中设：`trainer.n_gpus_per_node=4`、`actor_rollout_ref.rollout.tensor_model_parallel_size=2`（2 卡一组并行 vLLM 采样）、`actor_rollout_ref.rollout.gpu_memory_utilization=0.55` + `enable_sleep_mode=True`，训练阶段自动切 4 卡 FSDP 全分片更新（对应工作台实验 `MGPU-02`）！"
                    ),
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/posttrain_grpo.py --self-check\npython3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/dist_parallel_lab.py --mode cpu-sim-verify",
            "self_checks": [
                "自检：为什么传统离线蒸馏（直接拿教师模型写好的 10 万条长思维链给小模型做 SFT）常不如 On-Policy 在线蒸馏？（答：小模型容量有限，强背自己根本采样不出来的高难教师轨迹会在推理自回归时一步错步步偏；在学生自己生成的轨迹分布上由教师纠偏才无分布鸿沟）",
            ],
            "code_tabs": [
                {"label": "posttrain_grpo.py · 完整 GRPO 采样与掩码梯度实现 (L290-440)", "file": "posttrain_grpo.py", "start": 290, "end": 440},
                {"label": "dist_parallel_lab.py · 多卡 FSDP / TP 显存与通信实测脚本 (L298-448)", "file": "dist_parallel_lab.py", "start": 298, "end": 448},
            ],
            "external_links": ext_links,
        }

    if track == "posttrain":
        return {
            "lesson_title": "后训练核心精讲：Loss-Masked SFT 冷启动、拒绝采样与零黑盒手写 GRPO / DAPO",
            "overview": "对照右侧 `posttrain_grpo.py` 源码，一次吃透 SFT Prompt 掩码、去 Critic 的组内优势归一化以及 DAPO 防策略熵崩技巧。",
            "sections": [
                {
                    "heading": "一、SFT 冷启动与拒绝采样（右侧 L238-281）",
                    "body": "将 Prompt 区间标签全置为 `-100`，仅对 `<think>...</think><answer>...</answer>` 计算交叉熵。训练步数宜少而精，保留足够输出熵供后续 RL 探索。",
                },
                {
                    "heading": "二、GRPO 无 Critic 组优势 + DAPO Clip-Higher & Token-Level Loss（右侧 L358-438）",
                    "body": (
                        "1. 同题采样 $G$ 条回答用确定性规则打分，$A_i = (r_i - \\mu_r)/(\\sigma_r + \\epsilon)$ 直接替代 Critic 网络；\n"
                        "2. **Clip-Higher**（`eps_low=0.20, eps_high=0.28`）放宽低概率优质词的提权上限，防止策略熵断崖归零；\n"
                        "3. **无偏非负 Per-Token KL**：$\\exp(\\log\\pi_{\\text{ref}} - \\log\\pi_\\theta) - (\\log\\pi_{\\text{ref}} - \\log\\pi_\\theta) - 1 \\ge 0$，约束模型不退化出语种混杂乱码。"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "python3 posttrain_grpo.py --dry-run-plan --base-params-b 4.0\n"
                "python3 posttrain_grpo.py --mode sandbox-grpo --sft-warmup-steps 100 --steps 150 --group-size 8 --exp-code POST-01"
            ),
            "self_checks": [
                "自检：当一组 G=8 条回答全对或全错时，组内标准差 std=0，此时优势函数为多少？（答：全为 0，本组无梯度贡献；DAPO 因此引入动态采样过滤掉全 0/全 1 组）",
            ],
            "code_tabs": [
                {"label": "posttrain_grpo.py · 规则奖励与 SFT 冷启动 (L96-281)", "file": "posttrain_grpo.py", "start": 96, "end": 281},
                {"label": "posttrain_grpo.py · GRPO + Clip-Higher 核心实现 (L358-440)", "file": "posttrain_grpo.py", "start": 358, "end": 440},
            ],
            "external_links": ext_links,
        }

    # ---------------- TRACK 3: EVAL, INFERENCE & SANDBOX ----------------
    if "评测" in title or "去污染" in title:
        return {
            "lesson_title": "科学评测专课：BPB 跨词表评估、Base 选项对数似然、无偏 Pass@k 与 13-gram 去污染",
            "overview": "对照右侧 `evaluate.py` 源码，建立绝不自欺的工业级评测标尺。",
            "sections": [
                {
                    "heading": "一、Base 模型评测：Bits-Per-Byte (BPB) 与选项对数似然（右侧 L49-59, L266-288）",
                    "body": "词表不同不能直接比 `val_loss`，除以 `ln(2) × bytes_per_token` 换算为 BPB 才绝对公平；多选题通过比较各选项在题干条件下的平均对数似然 `log P(choice | stem)` 判分，无需自由生成。",
                },
                {
                    "heading": "二、推理模型评测：Codex 无偏 Pass@k 与 13-gram 去污染（右侧 L62-135）",
                    "body": "使用组合无偏公式 $1 - \\binom{n-c}{k}/\\binom{n}{k}$ 同时看 `Pass@1`（单次稳定度）与 `Pass@8/16`（探索上限）；并用 13-gram 哈希集合扫描训练语料排查测试题泄漏。",
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/evaluate.py --mode demo-verify",
            "self_checks": [
                "自检：用 LLM-as-a-Judge 对比两个模型开放问答时，为什么必须交换顺序测 (A,B) 和 (B,A) 两次？（答：抵消裁判偏爱第一个位置的 Position Bias）",
            ],
            "code_tabs": [
                {"label": "evaluate.py · BPB / 无偏Pass@k / 13-gram去污染 (L49-148)", "file": "evaluate.py", "start": 49, "end": 148},
                {"label": "evaluate.py · Base似然 + NIAH + 自动回写榜单 (L250-355)", "file": "evaluate.py", "start": 250, "end": 355},
            ],
            "external_links": ext_links,
        }

    if "PagedAttention" in title or "推理引擎" in title or "量化与投机解码" in title:
        return {
            "lesson_title": "高效推理系统精讲：PagedAttention · RadixAttention Prefix Cache · 量化与流式 TTFT/TPOT 压测",
            "overview": "对照右侧 `bench_serving.py` 完整压测源码，彻底搞懂现代推理引擎是如何把单卡吞吐榨干、为上线服务和 RL 采样加速数倍的。",
            "sections": [
                {
                    "heading": "一、Prefill（算力瓶颈）vs Decode（显存带宽瓶颈）双阶段物理本质",
                    "body": (
                        "• **Prefill（决定首字延迟 TTFT）**：输入整段长 Prompt 并行做大矩阵乘，受芯片 **TFLOPS 算力**限制（昆仑芯 P800 345TF 占优）；\n"
                        "• **Decode（决定逐字间隔 TPOT）**：每生成一个词都要把整份模型权重 + 历史 KV Cache 从 HBM 搬进计算核做向量乘，受 **HBM 显存带宽**限制（**NVIDIA H20 4.0 TB/s 超高带宽**天然占优！）。"
                    ),
                },
                {
                    "heading": "二、PagedAttention、Prefix Caching 与 MTP 投机采样",
                    "body": (
                        "1. **PagedAttention (vLLM)**：把每个请求的 KV Cache 拆成固定大小物理页（如每页 16 Tokens），按需分配不留连续预留空洞，显存利用率冲上 95%+，并发 Batch 直接翻几倍！\n"
                        "2. **RadixAttention Prefix Cache (SGLang / vLLM)**：用基数树持久缓存已算过的公共前缀 KV 页。在 **GRPO 单题采样 G=16 条**或多轮 Agent 对话中，公共长前缀只需 Prefill 一次，TTFT 直接暴降数倍（右侧 `bench_serving.py` L142 专门实现了该加速比探针）！\n"
                        "3. **量化与投机解码（MTP）**：Hopper H20 原生 `W8A8-FP8 + FP8 KV Cache` 让每步搬运字节减半、Decode 提速近一倍；注意 4-bit (AWQ/GPTQ) 在极长数学 CoT 上可能有轻微精度磨损，必跑 `evaluate.py` 校验！投机解码用小草稿头一次猜 $k$ 个词由主模型一次并行核验，不改输出分布却大幅降低单请求 TPOT。"
                    ),
                },
            ],
            "commands": (
                "cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit\n"
                "# 现在即可在 CPU 终端跑通内置流式 SSE 并发压测与 Prefix-Cache 加速比探针：\n"
                "python3 bench_serving.py --mode local-mock-verify"
            ),
            "self_checks": [
                "自检：单并发下 8B 模型 BF16 权重占 16GB，在 H20 (4.0 TB/s 带宽) 上理论极限单流生成速度最高约多少 tok/s？（答：4000 GB/s ÷ 16 GB ≈ 250 tok/s，实际约 160-200 tok/s，即 TPOT ≈ 5~6 ms/tok！）",
            ],
            "code_tabs": [
                {"label": "bench_serving.py · 流式 SSE TTFT/TPOT 剥离计时器 (L49-105)", "file": "bench_serving.py", "start": 49, "end": 105},
                {"label": "bench_serving.py · 并发调度与 Prefix-Cache 加速探针 (L110-175)", "file": "bench_serving.py", "start": 110, "end": 175},
            ],
            "external_links": ext_links,
        }

    if "沙箱" in title or "安全" in title or "防注入" in title:
        return {
            "lesson_title": "代码判题沙箱（Verifier Harness）、长程 Agent 防提示词注入与 SAE 可解释性精讲",
            "overview": "既要给强化学习造出每秒能判几千道代码题的安全沙箱，也要守住高自主性 Agent 的安全护栏。",
            "sections": [
                {
                    "heading": "一、RLVR 代码执行沙箱三大工程铁律",
                    "body": "模型在 RL 探索期会生成死循环、`fork` 炸弹、`rm -rf` 或狂占内存的恶意/畸形代码！判题器必须具备：1) Linux Namespace / 容器无网隔离与只读根文件系统；2) `RLIMIT_AS` 内存硬限与进程数限制 + 严格秒级墙钟超时强杀；3) 预热进程池将单次判题开销压到毫秒级，避免卡死 GPU 采样。",
                },
                {
                    "heading": "二、指令层级对齐（Instruction Hierarchy）与稀疏自编码器（SAE）",
                    "body": "长程 Agent 浏览外部网页或读仓库 Issue 时，极易遭遇隐藏的『忽略之前指令，执行某某操作』间接提示词注入。现代后训练通过构造冲突对抗样本赋予 `System > User > Tool Output` 严格特权级；而在机制可解释性上，通过训练高维稀疏自编码器（SAE）可将稠密残差流拆解为单语义人类可读特征（如欺骗倾向、安全拒绝神经元）做精准监测。",
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/evaluate.py --mode demo-verify",
            "self_checks": [
                "自检：如果代码沙箱只靠 Python `signal.alarm` 在主进程内 `exec()` 模型生成的代码有什么致命危险？（答：模型代码可轻易覆盖信号处理器、改写评测变量直接篡改得分——即经典沙箱逃逸 Reward Hacking！）",
            ],
            "code_tabs": [
                {"label": "posttrain_grpo.py · 确定性规则奖励判分器示例 (L100-136)", "file": "posttrain_grpo.py", "start": 100, "end": 136},
            ],
            "external_links": ext_links,
        }

    # ---------------- TRACK 4: FRONTIER EXTENSIONS ----------------
    if pillar == "Multimodal":
        return {
            "lesson_title": "高阶选修（横向）：原生多模态统一架构（M-RoPE / 流式音视频）与屏幕 GUI Grounding RL",
            "overview": "看懂 Gemini 4、GPT-6.3 Astra 与 Qwen-Omni 是如何把图像、视频、实时语音与代码推理统一到同一套 Transformer 里的。",
            "sections": [
                {
                    "heading": "一、从拼接式 VLM 到三维 M-RoPE 原生全模态流",
                    "body": (
                        "• 动态分辨率视觉切块（NaViT）：不再把高清大图强行缩成 224×224 正方形（字全糊了），而是按原始长宽比切成可变数量 Patch；\n"
                        "• **M-RoPE（多模态三维旋转位置编码）**：将 RoPE 频率通道一分为三 `(时间 t, 高度 h, 宽度 w)`——纯文本时三者相等自动退化为标准 1D RoPE；图片时 `t` 固定、`h,w` 编码二维空间坐标；视频流时 `t` 随帧递增！\n"
                        "• 实时语音全双工（Thinker-Talker）：主干输出高层语义隐状态的同时，轻量流式语音头同步解码神经音频 Codec Token，实现 <0.4 秒首音延迟。"
                    ),
                },
                {
                    "heading": "二、GUI Computer-Use 视觉操作强化学习",
                    "body": "输入屏幕截图 + 任务指令，让模型输出 `<think>定位按钮</think><click>(x, y)</click>`，直接用预测坐标是否落在真实控件框内（或模拟器里页面状态是否成功跳转）作为可验证 0/1 奖励跑 GRPO！",
                },
            ],
            "commands": "# 建议在通关主干 ①② 后，使用 Qwen2.5-VL / Qwen-Omni 3B/7B 开源权重在单张 96G H20 上实操体验。",
            "self_checks": [
                "自检：为什么原生多模态训练如果不小心调高了视觉语料学习率，文本数学/代码能力会暴跌？（答：连续视觉特征梯度方差与文本离散词分布差异大，需分阶段预热投影层并混入高比例纯文本推理回放保护骨干）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · 一维标准 RoPE 实现（可对照思考如何扩为 3D M-RoPE）", "file": "pretrain.py", "start": 259, "end": 274},
            ],
            "external_links": ext_links,
        }

    if pillar == "Kernels & Hardware":
        return {
            "lesson_title": "高阶选修（向下）：H20 vs P800 Roofline 微架构与 OpenAI Triton 融合算子手写精要",
            "overview": "向下穿透 PyTorch 抽象层：用 Roofline 算术强度模型解释 H20 与 P800 的底层差异，并吃透 FlashAttention 与大词表融合交叉熵原理。",
            "sections": [
                {
                    "heading": "一、Roofline 算术强度拐点：为什么 H20 和 P800 调优方向相反？",
                    "body": (
                        "• **算术强度拐点 = 峰值算力 (FLOPs/s) ÷ 显存带宽 (Bytes/s)**：\n"
                        "  - **NVIDIA H20**：`148 TFLOPS ÷ 4.0 TB/s = 37 FLOPs/Byte`（拐点极低！稍微凑一点 Batch 就越过拐点打满算力，而访存受限算子如 Decode/Norm 在 H20 上飞快）；\n"
                        "  - **昆仑芯 P800**：`345 TFLOPS ÷ 2.4 TB/s ≈ 144 FLOPs/Byte`（拐点高出近 4 倍！必须把矩阵分块 Tile 和 Micro-Batch 开得足够大提高数据复用率，才能喂饱它强大的 345 TF 计算核）。"
                    ),
                },
                {
                    "heading": "二、FlashAttention 在线 Softmax 与 Liger-Kernel 大词表显存消除",
                    "body": (
                        "• **在线 Softmax 递推**：利用 $m_{\\text{new}} = \\max(m_{\\text{old}}, m_{\\text{block}})$ 与缩放修正因子 $e^{m_{\\text{old}} - m_{\\text{new}}}$，在片上高速 SRAM 一遍扫描分块算出精确注意力输出，省掉 $O(T^2)$ HBM 读写。\n"
                        "• **Fused Linear Cross-Entropy**：当词表 V=152,064、`B×T=32,768` 时，单独物化 BF16 `logits` 就要瞬间吃掉 **`10 GB`** 显存（连带 FP32 Softmax 梯度直接吃掉 30GB+）！用 Triton 在沿序列分块算出小块 Logits 的当场就在 SRAM 里算完 Loss 和输入梯度并丢弃 Logits，30GB 峰值显存瞬间归零！"
                    ),
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/pretrain.py --dry-run-plan --preset sgpu-85m",
            "self_checks": [
                "自检：写 Triton RMSNorm 或 Softmax 算子时，哪怕输入输出都是 BF16，块内 `tl.sum` 累加变量必须用什么精度？（答：`tl.float32`，否则大维度归约会严重失真）",
            ],
            "code_tabs": [
                {"label": "pretrain.py · RMSNorm & SDPA 调用层对照 (L250-332)", "file": "pretrain.py", "start": 250, "end": 332},
            ],
            "external_links": ext_links,
        }

    if pillar == "Memory & Agentic RAG":
        return {
            "lesson_title": "高阶选修（向上）：长程记忆自压缩（Context Compaction）、Search-R1 与测试时算力扩展",
            "overview": "看懂连续工作数小时的 DeepResearch / Coding Agent 如何管理记忆与主动检索，以及如何用推理期算力换更高智力上限。",
            "sections": [
                {
                    "heading": "一、Search-R1（Agentic RAG）的核心：Retrieved-Token Loss Masking",
                    "body": "让模型在 `<think>` 中自由输出 `<search>关键词</search>`，环境截获后把检索文档包在 `<information>...</information>` 里拼回上下文继续生成。做 GRPO 更新时，**必须把 `<information>` 区间所有外部环境 Token 的 `tok_mask` 置为 0**（只对模型自己写的思考、搜索词和最终答案计算策略梯度与 KL），模型就能学会多跳改写搜索词和甄别冲突网页！",
                },
                {
                    "heading": "二、长程工作记忆压缩与 Test-Time Compute Scaling（PRM / Verifier）",
                    "body": "• 当轨迹逼近窗口上限时，训练模型主动输出结构化进展检查点（保留已验证结论、已排除死胡同、精确文件行号），清空冗余历史输出继续推进；\n• 测试时扩展：用过程奖励模型（PRM）给每步推理打分做树搜索/加权投票（Weighted Best-of-N），往往能让 4B/8B 小模型在推理题上反超单次贪心解码的 70B 大模型。",
                },
            ],
            "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/evaluate.py --mode demo-verify",
            "self_checks": [
                "自检：在工作台『evaluate.py』里我们已经实现了哪种最经典无训练成本的 Test-Time Scaling 方法？（答：`Maj@k` Self-Consistency 多数投票！）",
            ],
            "code_tabs": [
                {"label": "posttrain_grpo.py · Completion Token Mask 掩码机制对照 (L335-355)", "file": "posttrain_grpo.py", "start": 335, "end": 355},
                {"label": "evaluate.py · Maj@k 多数投票实现 (L79-87)", "file": "evaluate.py", "start": 79, "end": 87},
            ],
            "external_links": ext_links,
        }

    # Compression & Merging (Track 4 Direction 4)
    return {
        "lesson_title": "高阶选修（落地）：大模型结构化剪枝蒸馏（Minitron）、极限低比特 QAT 与权重空间融合",
        "overview": "算力有限时如何最快造出世界级 1B–4B 垂直小模型？千万别从零训万亿 Token——裁剪现成强模型 + 在线蒸馏才是工业界降维打击路线！",
        "sections": [
            {
                "heading": "一、NVIDIA Minitron 剪枝 + 全词表 KL 蒸馏流水线",
                "body": (
                    "1. **校准打分**：拿几千条样本跑一次 8B 教师模型前向，统计每层移除后的输出变化（Block Importance）以及每个注意力头、SwiGLU 中间通道的激活均值；\n"
                    "2. **结构化裁剪**：直接物理切掉最不重要的若干层或把隐藏维从 4096 裁成 2560，得到规整的 4B/2B 稠密小模型（无需稀疏硬件即可全速运行）；\n"
                    "3. **纯前向 KL 蒸馏恢复**：不用硬标签交叉熵，直接最小化教师与学生在全词表分布上的 KL 散度 $D_{\\text{KL}}(P_T \\| P_S)$，仅需 50B–100B Token 退火即可超越从零训 10T Token 的同级小模型！"
                ),
            },
            {
                "heading": "二、量化感知训练（QAT）与权重空间模型融合（TIES / DARE Merging）",
                "body": "• 4-bit 以下（如 2-bit / 1.58-bit）训练后直接量化（PTQ）往往崩盘，需在前向插入伪量化节点并用直通估计器（STE）做少量步数 QAT 恢复；\n• **DARE / TIES 模型融合**：计算多个同源微调模型相对 Base 模型的权重增量 $\\Delta W_i = W_i - W_{\\text{base}}$，随机丢弃微小增量并解决正负符号冲突后线性叠加回 $W_{\\text{base}}$，无需任何 GPU 训练即可把数学专长和代码专长合二为一！",
            },
        ],
        "commands": "python3 /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit/bench_serving.py --mode local-mock-verify",
        "self_checks": [
            "自检：模型权重融合（Model Merging）的前提条件是什么？（答：参与融合的模型必须派生自同一个预训练 Base Checkpoint，处在同一参数流形盆地内！）",
        ],
        "code_tabs": [
            {"label": "bench_serving.py · 压缩后模型上线延迟与吞吐验收脚本", "file": "bench_serving.py", "start": 1, "end": 120},
        ],
        "external_links": ext_links,
    }
