# DeepSeek-R1 & GRPO 后训练体系：去 Critic 可验证强化学习与四阶段推理涌现

- **所属赛道**：`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` | **模型/体系**：DeepSeekMath → DeepSeek-R1
- **机构**：DeepSeek | **时间**：2025–2026 | **开放层级**：`Open-Weights-Report` | **推荐度**：`5/5`
- **原始链接**：https://github.com/deepseek-ai/DeepSeek-R1

## 1. 架构 / 算法核心范式
提出并验证 GRPO（Group Relative Policy Optimization）：对同一 Prompt 采样 G 条输出，直接用组内奖励均值/标准差计算相对优势，彻底省掉与策略同等大小的 Critic 价值网络（显存立省近半）。

## 2. 数据管线与可验证奖励工程
1) R1-Zero 证明纯规则奖励（准确性 + 格式奖励）即可涌现自我反思与长 CoT；
2) R1 正式版采用数千条精修 Long-CoT 冷启动 -> 推理专项 RL -> 60万推理+20万通用拒绝采样 SFT -> 全场景二轮 RL。

## 3. 优化器、精度、KL/Clip 稳定性与防坍塌
严防神经网络 Reward Model 被钻空子（Reward Hacking），在数学/代码/逻辑上坚持客观规则/编译器判分；通过参考模型 Per-token KL 项或动态裁剪保持语言可读性防乱码混杂。

## 4. 分布式训练与推理引擎协同 (Infra / Rollout / MFU)
Rollout 自回归生成成为主要耗时瓶颈，需结合高吞吐推理引擎批量生成 G 条长思维链（长达 16K-32K Tokens）再切回训练态做策略梯度更新。

## 5. 跨阶段衔接（Mid-training / 冷启动 / 在线策略蒸馏）
证明了『强推理大模型 RL 产出的轨迹蒸馏给小模型（1.5B–14B）』效果远超小模型自己从零硬跑 RL——这也是单卡玩家的黄金捷径！

## 6. 核心评测结论与单卡 (H20/P800) 可复现启发
【后训练必读第一篇】直接用本仓库 `starter-kit/posttrain_grpo.py` 在单张 H20 上跑通组内优势归一化闭环。
