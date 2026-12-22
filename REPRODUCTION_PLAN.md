# MCM-FDRL 复现方案

论文：X. Chen, B. Xiao, X. Lin, Z. Chen, G. Min, "Multi-Agent Collaboration for Vehicular Task
Offloading Using Federated Deep Reinforcement Learning," *IEEE TMC*, vol. 24, no. 9, pp. 8856–8871,
Sept. 2025. DOI: 10.1109/TMC.2025.3557898

本文件是复现工作的施工图：先划清"能复现到什么程度"，再按阶段拆成可验收的步骤。

---

## 1. 先说结论：设定三档目标

| 档位 | 目标 | 可行性 | 说明 |
|---|---|---|---|
| L1 方法复现 | 环境 + DQN + FedAvg + 运行时决策能跑通，平均响应时间 T 随训练下降并收敛 | 高 | 不追求与论文数值一致 |
| L2 趋势复现 | 6 个基线全部实现，Fig.5~9、Table V/VI 的相对趋势与排序一致（MCM-FDRL 最好、B-FDQN 最差等） | 中高 | 允许绝对值有 10%~30% 偏差 |
| L3 数值复现 | 复现 "9.75%~64.90%" 等具体百分比 | 低 | 数据集镜像已找到，但原文多处实现细节未给出，仍不建议作为验收标准 |

**建议以 L2 作为验收线。** 论文原始数据链接已失效，但 2026-12-20 核查到作者页面与镜像仍可下载
（见 `data/README.md`）；不过未检索到官方开源代码，且原文多处实现细节未给出，因此"逐位对齐论文数字"
仍不现实；论文的模型、算法、超参给得足够完整，L1/L2 可达。

---

## 2. 可复现内核（速查）

### 2.1 系统模型

- 传输速率：`rt_ij = B * log2(1 + P * d_ij^(-α) / σ²)`（香农公式，注意 P 与 σ² 都以 dBm 给出，需转线性）
- 车辆（M/M/1）：`μ_vi = f_vi / (b_i s_i)`，`ρ_vi = w_vi / μ_vi`，`t_vi = 1 / (μ_vi − w_vi)`
- 边缘（M/M/n，n=4）：`μ_ej = f_ej / (b̄ s)`，`ρ_ej = w_ej / (n μ_ej)`，
  `t_ej = C(n, ρ_ej) / (n μ_ej − w_ej) + 1/μ_ej`
- Erlang-C：`C(n,ρ) = [(nρ)^n/n! · 1/(1−ρ)] / [Σ_{k=0}^{n−1} (nρ)^k/k! + (nρ)^n/n! · 1/(1−ρ)]`
- 单任务响应时间：`t_{vi,ej} = t_ej + b_i / rt_ij`；车辆响应时间 `t_i`、系统指标 `T = (1/M) Σ t_i`
- 目标：`min_O T`，s.t. `o_ij ≥ 0`，`Σ_j o_ij = λ_i`，`ρ_vi ≤ 1`，`ρ_ej ≤ 1`

### 2.2 关键超参（原文 V-A 节）

| 项 | 取值 |
|---|---|
| 场景规模 | 1000²/1500²/2000² m²，各 5 个场景；N=4/9/16，M=18~22/43~47/78~82 |
| 每车连接边数 c | 3 |
| 车辆算力 f_v | 1~2 GHz；任务 b_i ∈ [10,20] Mbit；s_i = 100 cycle/bit |
| 边缘 | 4 个同构处理器，f_e ∈ [2.5,5] GHz |
| 到达率 λ_i | 0.7（task/s，与 μ 同量纲） |
| 信道 | P=30 dBm，α=4，B=1 MHz，σ²=−100 dBm |
| 调整步长 ϑ | 0.04 × λ_i |
| 密度半径 D | 500 m |
| 网络 | 全连接 18→128→128→6（c=3 时输入 18 维、输出 6 维），ReLU |
| DQN | buffer 1e5，batch 32，γ=0.99，Adam lr=5e-4，Huber δ=1 |
| 训练 | 7200 episode × 25 step，每 10 episode 做一次 FedAvg |
| 运行时 | 阈值 τ=0.03，Q 值全低于 τ 即认为已找到局部方案 |

### 2.3 状态 / 动作 / 奖励

- 状态 `s_i = <f_i, ρ_i, rt_i, p_i, O^cur_i>`，维度 `(c+1) + (c+1) + c + c + (c+1) = 18`（c=3）
- 动作 `A_i = {add_1, dec_1, ..., add_c, dec_c}`，共 2c=6 个；每步把 ϑ 的负载在本地与某条边之间搬运
- 奖励 `r_i = t_i − t'_i`（动作前 − 动作后；响应时间下降时为正）。注意原论文随后写“r_i is a negative value”，与公式方向矛盾；以“改善为正、最大化累计改善”为准
- 边缘车辆密度 `p_ej = m_ej / n_ej`（半径 D 圆内的车辆数 / 边缘数，见 Algorithm 2）——这是论文相对
  普通分布式 DQN 的核心增量，务必实现，否则 Fig.9 无法复现

---

## 3. 分阶段施工（每阶段都有验收标准）

### 阶段 0：环境骨架（1~2 天）

产出：`mcmfdrl/env/` + `tests/test_queueing.py`

1. 实现 §2.1 全部公式，用 numpy，纯函数 + 一个 `VECEnv` 类（场景生成、状态拼装、动作合法性、状态转移、奖励）。
2. 单测：
   - n=1 时 Erlang-C 退化为 M/M/1（`C = ρ`）；
   - ρ→1 时数值不溢出（`1/(1−ρ)` 用对数域或截断保护）；
   - 负载从过载边搬到空闲边，T 必须下降（单调性冒烟测试）；
   - 小规模（M=2, N=2）随机 10 万组可行解，暴力最优与贪心/随机对比，确认目标函数尺度正确。

**验收：** 固定随机种子下，一张 1000² 场景的 T 数值稳定、量纲自洽（秒级 0.1~100 s 之间）。

### 阶段 1：单智能体 DQN + 多车协同决策（3~5 天）

产出：`mcmfdrl/agents/dqn.py`、`mcmfdrl/train/local.py`、`mcmfdrl/runtime/decision.py`

1. 实现 Algorithm 3 的单机版本（先不做联邦）：ε-greedy、经验回放、Huber 损失、目标网络软/硬更新。
2. 实现 Algorithm 4：批量算 Q、非法动作置 −∞、全部 < τ 则返回 null、否则取 argmax 执行。
3. 训练时把 M 个 agent 的网络前向拼成 batch（M×18），否则 80 车 × 7200 episode 会慢到不可接受。
4. 小场景验证：M=5, N=1 时最优解可枚举，检查学到的策略是否逼近枚举最优。

**验收：** 1000² 场景训练 500 episode 内 T 明显下降；运行时决策平均迭代步数 < 25。

### 阶段 2：联邦聚合（2~3 天）

产出：`mcmfdrl/train/federated.py`

1. 每 K=10 episode 收集全部本地 `state_dict`，按 FedAvg 求均值，下发覆盖本地模型。
2. 注意：聚合前必须保证所有 agent 结构一致；不做个性化聚合（原文是均匀平均，非加权）。
3. 复现 Fig.8：横轴 episode，纵轴 T，对比"有/无联邦"和 C-DQN 的收敛点（论文：~2000 episode 赶上，
   ~6500 稳定；C-DQN 分别 ~2500 / ~7500）。

**验收：** 收敛曲线形状与 Fig.8 一致（联邦比集中式早约 500~1000 episode 收敛）。

### 阶段 3：六个基线（4~6 天，工作量最大）

按实现难度排序：Random → Greedy → B-FDQN → B-FDDQN → PSO-GA → C-DQN

- **Random**：随机采样 1e5 个可行 O，取 T 最小者（注意这是 1e5 次全量评估，计时才是论文里"慢 99%"的来源）。
- **Greedy**：逐车做"单步最优"best-response，循环到不动点。
- **B-FDQN / B-FDDQN**：动作改成 c+1 个离散选项（本地 or 某条边，整数分配），同样接联邦；FDDQN 用 Double DQN 的目标。
- **PSO-GA**：粒子=全体车辆的完整 O，种群 100，c1=c2=0.5，w=0.8，交叉+变异。
- **C-DQN**：输入为全局拼接状态，集中式决策。**坑**：M 在不同场景不同，输入维度会变；需固定最大 M 做 padding/mask，或按规模各训一个模型，并在论文里注明你的处理方式。

**验收：** 六条基线的 T 排序为 `MCM-FDRL < PSO-GA < Random < Greedy < B-FDQN ≈ B-FDDQN`（对应原文 9.75%/52.06%/21.11%/38.53%/64.90% 的排序关系）。

### 阶段 4：实验矩阵与成图（3~4 天）

产出：`scripts/run_experiments.py`、`results/`、`figures/`

- Fig.5：15 场景 × 7 方法的 T 与执行时间（Table V）
- Fig.6/7：固定 M 扫 N、固定 N 扫 M
- Fig.8：收敛曲线
- Fig.9 + Table VI：有无 Algorithm 2 的对照
- 每个配置 ≥ 5 次随机种子，报均值±标准差；论文本身每个面积就是 5 个场景求平均。

**验收：** 全部图表可一键复现（`make all` / `python -m scripts.run_all`），结果表与论文并排对比。

---

## 4. 建议的代码结构

```
mcm-fdrl/
├── config/default.yaml          # 所有超参集中管理，禁止散落在代码里
├── mcmfdrl/
│   ├── env/vec_env.py           # 场景生成 + 状态转移 + 奖励
│   ├── env/queueing.py          # M/M/1、M/M/n、Erlang-C
│   ├── env/channel.py           # 香农速率、邻接边选择
│   ├── env/density.py           # Algorithm 2
│   ├── models/qnet.py           # 18→128→128→6
│   ├── agents/dqn.py            # 单机 DQN + DDQN 开关
│   ├── train/local.py           # Algorithm 3（分布式训练）
│   ├── train/federated.py       # FedAvg
│   ├── runtime/decision.py      # Algorithm 4
│   ├── baselines/*.py           # 6 个基线，统一 offload(env) -> O 接口
│   └── metrics.py               # T、执行时间、收敛 episode
├── scripts/                     # 场景生成、训练、实验、成图
├── tests/                       # 单测（数学正确性优先）
└── results/                     # 原始 json + 汇总表
```

要点：**所有基线共用同一个 `env` 和同一个 `metrics`**，否则对比没有意义；训练/评估用不同随机种子流。

---

## 5. 六个必须提前想清楚的坑

1. **式(11)量纲不自洽。** 原文 `t_i = max(o_i0·t_vi, o_i1·t_{vi,e1}, ...)`，o 是 tasks/s、t 是秒，乘积是"队列长度"而非时间；
   而约束 C2 又要求 `Σ o_ij = λ_i`（总量而非归一化比例）。两种解读会显著改变绝对数值。
   建议：实现里加开关 `response_time_mode: {paper_literal, fraction}`，默认 `fraction`（`o_ij/λ_i × t`，或只对
   `o_ij>0` 的分量取 max），并在 README 写明；做基线对比时所有方法必须用同一口径。
2. **数据集已找到镜像，但需人工下载。** 论文用 Shanghai 基站分布 + Shanghai 出租车轨迹抽样构图。
   原始链接已失效，但作者页面和镜像仍可下载，下载与预处理规范见 `data/README.md`。
   **优先用真实上海数据**；若下载确实失败，再用**非均匀**合成数据（高斯混合 / cluster process）替代，
   不要用均匀撒点作为最终数据，否则边缘车辆密度特征会退化。任何替换都必须记录来源和预处理。
   原始数据受条款限制，不提交到 Git。
3. **未给出的细节**（需自行拍定并记录）：非法状态的具体阈值、"25 步/episode"里 `O^cur` 如何重置、
   多 agent 的更新顺序（同步还是轮流）、C-DQN 如何适配变长 M、PSO-GA 的编码细节、Random 的采样预算。
4. **执行时间对比的公平性。** MCM-FDRL 的"决策时间"是若干次网络前向（毫秒级），PSO-GA/Random 是
   1e5 次全量评估；容易一不小心把环境评估写成 Python 循环，导致两边都慢 100 倍。计时只计决策，不计数据加载。
5. **算力估算。** 80 车 × 25 步 × 7200 episode ≈ 1440 万 agent-step/场景，15 个场景约 2 亿 step。
   必须向量化（整批 agent 一次前向）+ 单场景训练可缓存在磁盘复用；否则 CPU 上要跑几天。
6. **随机性。** 场景撒点、任务大小、ε 探索、初始化都要固定种子；论文的"5 个场景取平均"要在自己的
   实验里复刻，否则单场景波动会把 5% 的差距淹没。

---

## 6. 给 coding agent（deepcode / 本 agent）的分阶段指令模板

按阶段喂，每段都要求"先跑通再优化"，避免一次性生成上千行不可验证代码：

1. `读 REPRODUCTION_PLAN.md 第 2 节，在 mcmfdrl/env/ 实现队列模型与香农信道，写 tests/test_queueing.py（含 n=1 退化、ρ→1 数值稳定性、负载迁移单调性三个用例），运行 pytest 全绿后再继续。`
2. `实现 VECEnv：按 config 生成 1000² 场景（N=4, M=20, c=3），实现状态/动作/转移/奖励与合法性检查；给出一个脚本打印随机策略下的 T，并断言 T 在合理量级（1~100 s）。`
3. `实现 Algorithm 3 的单机 DQN 与 Algorithm 4 的运行时决策，在 M=5,N=1 场景上验证策略逼近枚举最优；输出训练曲线 png。`
4. `加入 FedAvg（每 10 episode），复现 Fig.8 的收敛曲线，与不联邦的版本画在同一张图上。`
5. `实现 6 个基线，统一 offload(env)->O 接口，跑 15 场景矩阵，生成 Fig.5/6/7/9 与 Table V/VI 的对比表。`

---

## 7. 里程碑

| 周 | 交付 |
|---|---|
| W1 | 环境 + 单测 + 日志/配置框架；随机策略基线跑通 |
| W2 | 单机 DQN 收敛；运行时决策；小场景最优性验证 |
| W3 | 联邦训练 + Fig.8；Greedy/Random 基线 |
| W4 | 剩余 4 个基线 + 15 场景矩阵 |
| W5 | 成图、与论文逐项对比、误差归因（哪些差距来自数据集/未公开细节） |

---

## 8. 进度

| 阶段 | 状态 | 交付 |
|---|---|---|
| 0 环境骨架 | ✅ 完成 | mcmfdrl/env/queueing.py, channel.py, config/default.yaml, 34 个单测全绿, scripts/sanity_check.py |
| 1 单机 DQN | ✅ 完成 | VECEnv + DQN + Algorithm 4；M=3,N=1 与枚举最优 gap 0.00%，69 项测试 |
| 2 联邦聚合 | 🟨 管线完成 | FedAvg + 8 项测试；"加速收敛"未复现（见 README 诊断） |
| 3 六个基线 | ⬜ | — |
| 4 实验矩阵 | ⬜ | — |
