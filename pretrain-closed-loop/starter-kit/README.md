# H20 / 昆仑芯 P800 按需借卡单文件预训练实战套件 (`starter-kit`)

专为**「零基础切入预训练 + 每次向公司短期按需借单张 H20 或 P800（96GB HBM3）」**设计，与闭环工作台（`http://21.130.237.217:8080`）中的 **`SGPU-01` / `SGPU-02` / `SGPU-03`** 三组实验完全配套。

## 文件组成

- `prepare_data.py`：**零第三方依赖**可在当前 CPU 开发机直接运行。内置一个 80 行从零手写的教学级 **Byte-Level BPE 分词器**（对应 CS336 阶段 1 作业），同时支持 `tiktoken` / HuggingFace 流式打包，将文本转为 `uint16` 二进制流（`train.bin` / `val.bin`）写入共享存储（CFS/NAS）。
- `pretrain.py`：**单文件现代大模型预训练主程序**（约 500 行，无任何黑盒封装）。
  - 自动识别 **NVIDIA H20 (`148 TF BF16`)** 与 **昆仑芯 P800 (`345 TF BF16`，兼容 `torch.xpu` / `torch_xmlir` 与 CUDA 映射镜像)**；
  - 内置 `RoPE + RMSNorm + SwiGLU + GQA`、`--qk-norm` 开关、`Attention Max Logit` 监控、纯 PyTorch **Muon + AdamW** 混合优化器、**WSD** 学习率调度与退火期换数据支持；
  - **防借卡回收丢进度**：每 15 分钟按墙钟时间原子写入 `ckpt_latest.pt`（含精确的数据游标 `data_cursor`），并拦截集群回收 `SIGTERM` 信号自动紧急落盘；
  - **自动回流工作台**：训练结束生成 `summary_for_workbench.json`，若借卡容器与 `21.130.237.217:8080` 内网互通，自动将实测 `Val Loss` 与 `MFU` 回写进 SQLite 工作台。

---

## 标准三段式实操命令

### 第一步：无卡期（现在就在 CPU 开发机上执行，不花借卡时间）

```bash
cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit

# 1. 跑通内置手写 Byte-BPE 分词与二进制分片生成（2秒完成）
python3 prepare_data.py --mode demo --out-dir ./data_demo --vocab-size 512

# 2. 如果共享盘上已有真实语料 txt / jsonl，提前在 CPU 上打包到共享网盘 (例如 /cfs/pretrain_data)：
# python3 prepare_data.py --mode text --input /cfs/raw.txt --out-dir /cfs/bins/sgpu01

# 3. 借卡前先核算 SGPU-01 / 02 / 03 在 H20 和 P800 上分别要借多久的卡、占多少显存：
python3 pretrain.py --dry-run-plan --preset sgpu-30m --micro-batch 32 --grad-accum 2 --max-steps 4500
```

---

### 第二步：借到 H20 或 P800 容器后（挂载共享盘直接开训）

拿到容器后，先花 **5 秒**做一次全链路 + 断点恢复自检：

```bash
python3 pretrain.py --self-check --data-dir ./data_demo --out-dir ./runs/self_check
```

确认无误后，对应工作台的三组单卡实验一键启动：

#### 1. `SGPU-01`（第 1–2 周 · 30M Mini-Llama 破冰基线，H20 约 18 分钟 / P800 约 8 分钟）
```bash
# H20 推荐加 --compile；P800 去掉 --compile 直接用官方 XPU PyTorch 镜像跑
python3 pretrain.py \
  --preset sgpu-30m \
  --arch modern \
  --micro-batch 32 --grad-accum 2 \
  --max-steps 4500 \
  --data-dir /cfs/bins/sgpu01 \
  --out-dir /cfs/runs/sgpu01 \
  --save-every-minutes 15 \
  --resume auto \
  --exp-code SGPU-01 \
  --compile
```
> **中途卡到期被回收怎么办？** 下次申请到新卡后，**原封不动再执行上面同一条命令**（因为带了 `--resume auto` 且 `--out-dir` 在共享盘上），脚本会自动加载 `ckpt_latest.pt` 并从上次断开的精确 `step` 和 `data_cursor` 无缝接着训！

#### 2. `SGPU-02`（第 3 周 · 架构演进与高学习率 Loss Spike + QK-Norm 修复实验）
```bash
# 对照组 A：高学习率 (lr=3e-3) 不开 QK-Norm，观察日志里的 max_logit 飙升与 Loss Spike
python3 pretrain.py --preset sgpu-60m --lr 3e-3 --data-dir /cfs/bins/sgpu01 --out-dir /cfs/runs/sgpu02_no_qknorm --exp-code SGPU-02

# 对照组 B：同样 lr=3e-3 加上 --qk-norm，验证 max_logit 回落稳定
python3 pretrain.py --preset sgpu-60m --lr 3e-3 --qk-norm --data-dir /cfs/bins/sgpu01 --out-dir /cfs/runs/sgpu02_with_qknorm --exp-code SGPU-02
```

#### 3. `SGPU-03`（第 4 周 · Muon 优化器 + WSD 退火期注入高质量数据）
```bash
python3 pretrain.py \
  --preset sgpu-85m \
  --qk-norm \
  --optimizer muon \
  --lr-schedule wsd \
  --data-dir /cfs/bins/general_web \
  --anneal-data-dir /cfs/bins/high_quality_math_code \
  --out-dir /cfs/runs/sgpu03_muon_wsd \
  --exp-code SGPU-03
```
