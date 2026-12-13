# DAPO 技术报告：拆解大规模开源强化学习防熵崩与高效采样的四大核心工程技巧

- **所属赛道**：`② 后训练 & 强化学习 (SFT/DPO/GRPO) [核心主干]` | **模型/体系**：DAPO (Open-Source RLVR)
- **机构**：ByteDance Seed & Tsinghua AIR | **时间**：2025–2026 | **开放层级**：`Fully-Open` | **推荐度**：`5/5`
- **原始链接**：https://github.com/volcengine/verl

## 1. 架构 / 算法核心范式
在 GRPO 基础上针对长思维链 RL 训练中后期常见的『策略熵归零停止探索』与『梯度有效样本稀疏』做了四项关键手术级改进。

## 2. 数据管线与可验证奖励工程
提出 Dynamic Sampling（动态过采样过滤）：当一组 G 个采样全部答对（accuracy=1）或全部答错（accuracy=0）时组内优势全为 0，自动丢弃并补采有区分度的题目，维持每步有效梯度密度。

## 3. 优化器、精度、KL/Clip 稳定性与防坍塌
1) Clip-Higher（解耦上下裁剪阈值 $\epsilon_{\text{high}} > \epsilon_{\text{low}}$），给低概率优质探索词留出涨概率空间，彻底解决熵崩；
2) Token-level Policy Gradient Loss（按总 Token 而非样本均摊权重，让长推理链得到合理梯度）；
3) 针对截断超长样本的软惩罚（Overlong Reward Shaping）避免污染正确推理前缀。

## 4. 分布式训练与推理引擎协同 (Infra / Rollout / MFU)
依托 `verl` 框架公开完整可复现脚本与训练监控曲线（熵曲线、平均回答长度曲线、奖励爬升曲线）。

## 5. 跨阶段衔接（Mid-training / 冷启动 / 在线策略蒸馏）
详细展示了冷启动或 Base 直接起跳时，如何防止回答长度无意义暴涨或退化成刷格式骗分。

## 6. 核心评测结论与单卡 (H20/P800) 可复现启发
【RL 炼丹防翻车指南】自己跑 GRPO 一旦遇到 Reward 卡住不涨或 Entropy 掉到 0，按 DAPO 这四条逐一排查必见效。
