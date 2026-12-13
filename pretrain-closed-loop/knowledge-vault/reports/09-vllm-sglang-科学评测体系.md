# 训推一体必修课：PagedAttention / RadixAttention 推理加速与无污染评测飞轮

- **所属赛道**：`③ 评测防污染 · 推理加速 · Agent沙箱 [核心主干]` | **模型/体系**：vLLM / SGLang & 科学评测体系
- **机构**：UC Berkeley / LMSYS / Open Eval Community | **时间**：2025–2026 | **开放层级**：`Fully-Open` | **推荐度**：`5/5`
- **原始链接**：https://github.com/vllm-project/vllm

## 1. 架构 / 算法核心范式
1) vLLM `PagedAttention` 将 KV Cache 按虚拟内存分页管理，消除显存碎片；
2) SGLang `RadixAttention` 用基数树自动复用多请求共享前缀（对 GRPO 单题 G 次采样及多轮 Agent 历史复用极度友好）。

## 2. 数据管线与可验证奖励工程
评测端从容易泄漏刷榜的静态题库（如早期 GSM8K/HumanEval）全面转向动态时间窗基准（LiveCodeBench）、百万上下文合成压力测试（RULER）与真实容器仓库修复（SWE-bench Verified / Terminal-Bench）。

## 3. 优化器、精度、KL/Clip 稳定性与防坍塌
推理与采样量化：Hopper H20 原生 FP8 (W8A8 + FP8 KV Cache) 在几乎不损长思维链准确率的前提下，将吞吐与最大并发 Batch 提升近一倍。

## 4. 分布式训练与推理引擎协同 (Infra / Rollout / MFU)
在单张 96GB H20 上，利用 4.0 TB/s 超高显存带宽 + Prefix Caching，可在几十秒内完成上百条长 CoT 采样，直接决定你每次借卡 3 小时能迭代多少步 RL。

## 5. 跨阶段衔接（Mid-training / 冷启动 / 在线策略蒸馏）
评测坏例（Badcases）通过沙箱验证归类后，自动回流生成针对性 Mid-training / SFT / RL 题目，构成完整数据飞轮。

## 6. 核心评测结论与单卡 (H20/P800) 可复现启发
【补齐大模型全栈闭环的最后两块拼图】不会推理优化就跑不快 RL；不会去污染评测就分不清真突破与假过拟合。
