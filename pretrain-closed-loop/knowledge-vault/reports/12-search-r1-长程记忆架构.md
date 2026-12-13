# 向上复杂系统：强化学习驱动的多跳检索（Agentic RAG）与 24h 长程记忆压缩机制

- **所属赛道**：`④ 高阶选修：多模态 · 底层算子 · 记忆RAG · 剪枝压缩` | **模型/体系**：Search-R1 & 长程记忆架构
- **机构**：Open Agentic Research | **时间**：2025–2026 | **开放层级**：`Fully-Open` | **推荐度**：`5/5`
- **原始链接**：https://github.com/PeterGriffinJin/Search-R1

## 1. 架构 / 算法核心范式
将搜索引擎与长期记忆库视为 RL 环境的一部分：模型自主生成 `<search>`，并对外部返回片段做 Retrieved-Token Loss Masking。

## 2. 数据管线与可验证奖励工程
使用多跳问答与调研任务，仅凭最终结论可验证奖励即可让模型涌现查询改写与冲突证据二次查证。

## 3. 优化器、精度、KL/Clip 稳定性与防坍塌
必须屏蔽外部检索返回 Token 的策略梯度，只对模型自身推理与搜索动作更新。

## 4. 分布式训练与推理引擎协同 (Infra / Rollout / MFU)
高并发异步检索缓存 + Rollout 暂停/恢复调度，避免外部 I/O 阻塞 GPU 推理批处理。

## 5. 跨阶段衔接（Mid-training / 冷启动 / 在线策略蒸馏）
结合周期性上下文摘要压缩（Context Compaction），支撑长时跨百轮工具调用不爆窗口。

## 6. 核心评测结论与单卡 (H20/P800) 可复现启发
【向上应用架构地图】看清现代 DeepResearch 与长程 Coding Agent 如何把 RAG 和 RL 无缝融为一体。
