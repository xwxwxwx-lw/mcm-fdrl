# 下一步实验：在论文规模上验证 FedAvg 负结果

本文件是 `REPRODUCTION_PLAN.md` 的阶段 2 后续，也是进入阶段 3（六个基线）之前的决策关口。**先判断 FedAvg 负结果是“小规模 / 短训练假象”还是“真实且可研究的问题”，再决定是继续复现还是转向方法创新。**

## 0. 当前证据与未知

已有实现：

- 环境、单机 DQN、运行时决策、FedAvg 管线已实现，`python -m pytest` 77 项通过。
- 当前 PyTorch 为 CPU 版（`torch.cuda.is_available() == False`），大训练前需要安装 CUDA wheel。
- 小规模实验（`scripts/scale_experiment.py`，1000 m²、N=4、200 episodes）：
  - M=4 / 8 / 12 时，联邦最终 T 比非联邦高约 +214% / +168% / +152%；
  - 联邦曲线越训越差（M=4：1.76 → 2.27 s），非联邦单调下降；
  - 1000-episode、4 车实验里，联邦约 1000 episode 才勉强追平；
  - 诊断显示各 agent 的 Q 值量级可差约 4 倍，直接参数平均得到的网络“谁都不像”。

未知（本阶段要回答）：

1. 车数增加到论文的 18–82 后，FedAvg 是否能追上/反超？（H1）
2. 训练到 2000 / 7200 episodes 后，早期劣势是否只是暂态？（H2）
3. 如果规模和时间都不是原因，Q 值标定不同步是否是主要机制？（H3）
4. 是否存在实现层面的原因，例如 episode 末端的 terminal 处理、目标网络、优化器、聚合频率？（H0）

## 1. 假设

| 编号 | 假设 | 如果成立，预期看到 |
|---|---|---|
| H1 | 客户端太少，FedAvg 方差缩减不足 | M 从 20 增到 80 时，联邦与非联邦的差距明显缩小 |
| H2 | 训练太短 | 联邦在 2000/7200 episodes 追平或反超，早期差距是暂态 |
| H3 | 各车 Q 值标定不同步，直接平均破坏 Q 函数 | 大规模/长训练下仍差，且 Q 值尺度差异与 T 退化相关 |
| H0 | 实现细节与论文不一致 | 某个实现修正（如 terminal 处理、目标网络、优化器状态）即可显著改善联邦 |

## 2. 实验矩阵（先筛选，再确认）

### E1：论文形状的规模验证

每个配置使用该区域对应的 N 与 M：

| ID | 面积 | N | M | episodes | 方法 |
|---|---|---:|---:|---:|---|
| E1a | 1000×1000 | 4 | 20 | 500 → 2000 → 7200 | federated / local |
| E1b | 1500×1500 | 9 | 45 | 500 → 2000 → 7200 | federated / local |
| E1c | 2000×2000 | 16 | 80 | 500 → 2000 → 7200 | federated / local |

执行策略：

- **第一轮**：三个配置都先跑 500 episodes，每个 episode 25 steps；评估点至少包含 100、250、500。
- **第二轮**：如果 500 episodes 时联邦仍明显落后，优先把 E1c（M=80）延长到 2000，再决定是否到 7200。
- **最终**：如果 E1c 在 2000–7200 之间出现追平/反超，再补 E1a/E1b 到同样长度；不要一上来同时启动三个 7200 的长跑。
- 不把 15 个场景全部跑完作为本阶段目标；先固定每个面积一个代表场景。

### E2：隔离 M 的作用（可选，低优先级）

固定 1000 m²、N=4，只改变 M=20/45/80，各跑 500 episodes，对比 federated / local。

目的：在 N 不变的情况下单独测试 H1，并与现有 M=4/8/12 的结果衔接。注意 M=80、N=4 会明显过载，E2 只用于 H1 的方向性判断，不作为论文规模复现结果。

### 种子与对照

- 筛选阶段：1 个训练 seed，先确认运行与趋势。
- 确认阶段：3 个 seed；如时间允许，再扩展到 5 个场景 seed。
- federated 与 local 必须使用同一场景、同一初始模型、同一评估环境/种子；唯一差别是是否每 10 episode 聚合。
- 先沿用当前脚本的 `scenario seed=21`、训练 `seed=7` 以保持与 M=4/8/12 结果可比；论文形状的最终确认再使用 `config/default.yaml` 中的场景种子与 repeats。

## 3. 先做实现审计（H0），不要急着改算法

让 Codex 对照论文 Algorithm 3 审查以下文件，**先只输出问题清单，不改代码**：

- `mcmfdrl/train/federated.py`：是否只平均 online 网络、目标网络如何处理、是否权重均匀、每次聚合后是否重置优化器；
- `mcmfdrl/train/local.py`：episode 最后一步的 `done` 设置是否把 25 步当成有限时域；`is_last` 的处理会改变 Q 值含义；
- `mcmfdrl/agents/dqn.py`：目标网络同步步数、ε 衰减、Huber、Adam、共享初始化；
- `mcmfdrl/env/vec_env.py`：奖励符号（代码为 `before - after`，改善为正）与论文中“r_i 为负”的表述是否一致；
- 评估是否用同一个 runtime loop、同一 seed、同一环境。

已知需要记录的实现偏离（论文未给出）：

| 项 | 论文 | 当前实现 |
|---|---|---|
| episode 末端 | 未说明 | 最后一步视为 terminal（`done=True`），之后不 bootstrap |
| 目标网络 | 未说明 | 每 200 steps 同步，聚合后同步 |
| ε 衰减 | 未说明 | 10,000 步线性衰减 |
| 聚合频率 | 每 10 episode | 每 10 episode |
| 优化器 | 未说明 | 聚合后重置 Adam 状态 |
| 初始化 | 未说明 | 所有 agent 共享初始权重 |

如果 H0 审计发现明显问题，先用单独实验验证，再决定是否修改默认行为；任何修改都要有配置开关、测试和 README 记录。

## 4. 需要记录的诊断指标

每次运行至少保存：

- `T_train`、`T_eval`、评估时的 runtime iterations；
- 每个 agent 的 Q 值均值、标准差（在固定评估状态集上）；
- 跨 agent 的 Q 值尺度差异（均值/CV/max-min，必要时记录聚合前后的差异）；
- 聚合前后的性能变化、参数距离；
- 墙钟时间、设备（CPU/CUDA）、seed、episode 数；
- 运行命令、git commit。

建议输出：

- `T` vs episode 曲线；
- Q 值尺度差异 vs episode 曲线；
- Q 尺度差异与 T 的散点/相关性；
- 结果 JSON 和一份简短报告。

## 5. 新脚本要求

新增 `scripts/scale_length_check.py`，不要覆盖现有 `scripts/scale_experiment.py`。

建议接口：

```powershell
python -m scripts.scale_length_check --area 2000 --vehicles 80 --edges 16 \
  --episodes 500 --seed 7 --device auto --eval-every 50 --out results/scale_len_e1c.json
```

要求：

- 支持 `--both`（同时跑 federated/local）或 `--method federated|local`；
- `--device auto`：有 CUDA 用 CUDA，否则 CPU；
- 不修改 `config/default.yaml` 默认值，使用临时覆盖；
- 每 50 或 100 episode 评估并保存增量结果，崩溃后可恢复/续跑；
- 不默认启动 7200 episodes；先测 50 episodes 的单步耗时，给出 GPU 时数估算；
- 新增纯函数/辅助函数要有 pytest 覆盖，改动后 `python -m pytest` 必须全绿；
- 结果写入 `results/`，图写入 `figures/`，命令与元数据一并保存。

## 6. 决策规则

在三周时间盒内，用 500 → 2000 → 7200 的结果判断：

1. **联邦在 2000（或 7200）episodes 追平/反超 local**<br>
   → H1/H2 得到支持，之前的负结果主要是小规模/短训练；继续阶段 3 基线，更新 README 和 REPRODUCTION_PLAN 的状态。

2. **M=80、7200 仍明显落后，且 Q 尺度差异持续明显**<br>
   → H3 得到支持；停止“硬调参凑联邦优势”，把“Q 校准 / 事件触发的更新与复用”作为方法论文的切入点，进入方法设计。

3. **联邦仍落后，但 Q 尺度差异很小**<br>
   → 回到 H0 实现审计，检查 terminal、目标网络、评估口径、环境随机性；不要只怪 FedAvg。

4. **出现 NaN、T 爆炸、训练不稳定**<br>
   → 先修环境和数值/配置问题，不把不稳定的结果当作算法结论。

时间盒结束时至少要有：

- 每个面积一个 500-episode 结果；
- M=80 的 2000（最好 7200）结果；
- 一份 `reports/scale_length_report.md` 给出 H1/H2/H3 的判断和下一步。

## 7. 给 Codex 的推荐 prompt

### Prompt A：审计，不改代码

```text
请阅读 README.md、REPRODUCTION_PLAN.md、NEXT_EXPERIMENTS.md 和 git log。
然后对照论文 Algorithm 3，审查 mcmfdrl/train/federated.py、local.py、
mcmfdrl/agents/dqn.py 与 vec_env.py，列出所有可能解释“FedAvg 比非联邦差”的
实现原因，按可能性排序。不要修改代码，只输出审查结果和验证建议。
```

### Prompt B：写实验脚本

```text
请实现 scripts/scale_length_check.py，支持 --area/--vehicles/--edges/--episodes/
--seed/--both/--device auto/--eval-every/--out。
复用现有 train 与 train_federated，不修改默认 config；加入 Q 值均值和跨 agent 尺度
差异的诊断记录；每 50/100 episode 保存增量结果。
只写代码和测试，不要启动 500 集以上的训练；给出运行命令与 GPU 时数估算。
```

### Prompt C：分析结果

```text
请读取 results/scale_len_*.json 和 figures/ 下对应图，按 H1/H2/H3/H0 给出判断，
写 reports/scale_length_report.md。不要替我下结论为“复现成功”；没有证据的假设明确标注。
```

## 8. 预算与边界

- 本阶段使用本地 RTX 4060 训练，**不租云 GPU**；Codex/API 只用于设计、审查和分析。
- 若 200 预算为美元：本阶段 AI 支出控制在约 $20–$50，保留余额给后续基线和论文。
- 若 200 预算为人民币：不要购买 Plus/大量 credits；用现有 Codex/DSH + 免费额度，训练在本机完成，本阶段仍可推进。
- **在决策规则给出答案前，不要开始在线/持续联邦 RL 的方法实现**；否则是在一个尚未确认的基线上叠加创新点。

## 9. 交付物

- `scripts/scale_length_check.py` + tests；
- `results/scale_len_*.json`；
- `figures/scale_len_*.png`；
- `reports/scale_length_report.md`；
- 更新 README / REPRODUCTION_PLAN 的阶段状态；
- 一个明确的下一步：继续阶段 3，或转向“校准感知的聚合 / 更新-复用”方法。
