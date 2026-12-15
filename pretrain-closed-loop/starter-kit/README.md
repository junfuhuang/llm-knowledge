# H20 / 昆仑芯 P800 按需借卡全栈实战套件（预训练 + 后训练 GRPO）

专为**「零基础切入大模型全栈 + 每次向公司短期按需借单张 H20 或 P800（96GB HBM3）」**设计，与全栈闭环工作台（`http://21.130.237.217:8080`）中的预训练（`SGPU-01/02/03`）及后训练（`POST-01/02`）实验一一配套。

## 文件组成

1. `prepare_data.py`：**无卡期数据预处理 + 从零手写 Byte-Level BPE 分词器**（零外部依赖，CPU 直接跑）。
2. `pretrain.py`：**单文件现代预训练主程序**（支持 H20 / 昆仑芯 P800、`RoPE+RMSNorm+SwiGLU+GQA`、`--qk-norm` 防炸、内置 `Muon` 优化器、`WSD` 退火与 15 分钟防回收断点续训）。
3. `posttrain_grpo.py`：**从零手写后训练主程序（Assistant-Only SFT 冷启动 + GRPO / DAPO Clip-Higher 可验证强化学习）**：
   - 零黑盒纯 PyTorch 完整实现：**只对回答算 Loss 的冷启动 SFT → Group Rollout 组并发采样 → 客观规则奖励判分（格式 + 数值精确匹配） → 无 Critic 组内相对优势归一化 → DAPO Clip-Higher (`eps=[0.20, 0.28]`) 防策略熵崩 + Per-Token 无偏 KL 惩罚**；
   - 既支持**零下载内置字符级推理沙箱**（单卡 2 分钟见证推理正确率暴涨），也支持 `--mode hf-grpo --hf-model ...` 直接加载公司镜像内的 **Qwen3 / OLMo 基座**！
4. `evaluate.py`：**零黑盒训后多维测评、无偏打分与 13-gram 数据去污染套件**：
   - 完整实现：**跨词表公平指标 `BPB (Bits-Per-Byte)`**、**Base 模型选项对数似然打分（MMLU/HellaSwag 原理）**、**长上下文大海捞针（NIAH）**、**后训练 Codex 无偏 `Pass@1 / Pass@k / Maj@k`**、**13-gram 训练语料去污染扫描** 与 **双向盲评位置消偏**；
   - 跑完测评可自动将成绩单推送至工作台 **`05 · 测评成绩单 & 演进榜`**！
5. `bench_serving.py`：**零依赖流式推理服务并发压测与 Prefix-Cache 探针套件**：
   - 基于真实 OpenAI 兼容 SSE 流（`stream=True`）精确剥离 **`TTFT`（首字延迟 P50/P95）**、**`TPOT`（逐字解码间隔）**、**并发输出总吞吐 (`tok/s` / `QPS`)**，并内置 **Prefix Caching / RadixAttention 共享长前缀命中加速比探针**；
   - 无卡期在当前 CPU 终端运行 `python3 bench_serving.py --mode local-mock-verify` 即可拉起本地模拟流式引擎完成端到端压测校验！
6. `dist_parallel_lab.py`：**15 分钟低成本多卡分布式并行实验室（无自有集群也能亲手跑通多卡）**：
   - **无卡模式（`--mode cpu-sim-verify`）**：在当前 CPU 终端直接拉起 4 个真实子进程 (`rank=0..3`) 完整跑通 `Ring Reduce-Scatter + 分片更新 + All-Gather (FSDP/ZeRO-3)` 与手写 `Megatron ColumnParallel + RowParallel 张量并行` 数值对拍，并打印 `4×RTX 4090 (24GB)` 显存切分生死线大表；
   - **真多卡模式（`--mode torchrun`）**：当在 AutoDL / RunPod 按小时花 ¥2~3 租 15 分钟 `4×RTX 3090/4090` 时，一键实测卡间 `All-Reduce` 物理总线带宽（识别 PCIe vs NVLink）与 `DDP vs ZeRO-1 vs FSDP` 单卡显存阶梯下降，并自动回传工作台 `MGPU-01`！

---

## 常用实操命令

### 一、无卡期（现在就在 CPU 开发机运行，算好 H20 vs P800 时间账本）

```bash
cd /data/workspace/llm-knowledge/pretrain-closed-loop/starter-kit

# 1. 核算预训练 SGPU-01 (30M) 借卡耗时与显存
python3 pretrain.py --dry-run-plan --preset sgpu-30m

# 2. 核算后训练 4B 基座 GRPO 强化学习在单张 96GB H20 vs P800 上的显存账本与采样耗时对比
python3 posttrain_grpo.py --dry-run-plan --base-params-b 4.0 --group-size 8
```

### 二、借到 H20 / P800 容器后：预训练实验 (`SGPU-01 / 02 / 03`)

```bash
# 先做 5 秒自检
python3 pretrain.py --self-check --data-dir ./data_demo --out-dir ./runs/self_check

# 启动 SGPU-01 (自带 15 分钟自动存盘 + SIGTERM 回收紧急落盘 + --resume auto 无缝续训)
python3 pretrain.py --preset sgpu-30m --micro-batch 32 --grad-accum 2 --data-dir /cfs/bins/sgpu01 --out-dir /cfs/runs/sgpu01 --resume auto --exp-code SGPU-01
```

### 三、借到 H20 / P800 容器后：后训练 GRPO 强化学习实验 (`POST-01`)

```bash
# 1. 5 秒极速 GRPO 闭环自检
python3 posttrain_grpo.py --self-check

# 2. 零外部下载跑通内置算术推理沙箱 SFT 冷启动 -> GRPO 涌现全过程（并自动回写工作台 POST-01）
python3 posttrain_grpo.py --mode sandbox-grpo --sft-warmup-steps 100 --steps 150 --group-size 8 --exp-code POST-01

# 3. 进阶：在单张 96GB H20 上直接接入 HuggingFace / 内网镜像中的开源基座模型跑 GRPO
python3 posttrain_grpo.py --mode hf-grpo --hf-model /cfs/models/Qwen3-1.7B --sft-warmup-steps 0 --steps 200 --rl-lr 1e-6 --group-size 8 --exp-code POST-01
```

### 四、多卡分布式并行实战：无卡 4 进程预演 + AutoDL `4×RTX 4090` 15 分钟 ¥3 实测 (`MGPU-01`)

```bash
# 1. 无卡期现在即跑：4 进程通信原语 & Megatron TP 数值核验 + 4x4090 显存账本
python3 dist_parallel_lab.py --mode cpu-sim-verify --params-m 1500

# 2. 按时租到 4x3090 / 4x4090 后开机即测（15 分钟测完务必立刻切『无卡模式关机/销毁』）：
torchrun --nproc_per_node=4 dist_parallel_lab.py --mode torchrun --params-m 350 --exp-code MGPU-01
```
