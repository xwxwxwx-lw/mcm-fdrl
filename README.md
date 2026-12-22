# MCM-FDRL 复现

复现 *Multi-Agent Collaboration for Vehicular Task Offloading Using Federated Deep
Reinforcement Learning*（IEEE TMC, 24(9), 2025, DOI 10.1109/TMC.2025.3557898）。

施工图与验收标准见 [REPRODUCTION_PLAN.md](REPRODUCTION_PLAN.md)，工程约定见 [AGENTS.md](AGENTS.md)，数据来源与预处理见 [data/README.md](data/README.md)。

## 快速开始

使用 Python 3.10 或更高版本。默认合成场景可直接运行，无需另行下载数据。仓库不包含上海数据、模型权重或训练输出。缺少本地实验记录时，pytest 会跳过三项依赖这些记录的集成测试。

```powershell
git clone https://github.com/xwxwxwx-lw/mcm-fdrl.git
cd mcm-fdrl
python -m pip install -r requirements.txt          # numpy / pyyaml / matplotlib / pytest / openpyxl
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# 国内网络可用镜像（105 MB，实测比官方源快一个数量级）：
#   https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.9.1%2Bcpu-cp313-cp313-win_amd64.whl
# 注意下载后要保持完整文件名，pip 会校验 wheel 命名的各段：
#   pip install torch-2.9.1+cpu-cp313-cp313-win_amd64.whl

python -m pytest                                   # 全部单测
python -m scripts.sanity_check                     # 单任务量级体检
python -m scripts.demo_greedy                      # 1000m 场景贪心 best-response
```

需要训练微场景并与枚举最优解对比时，单独运行 `python -m scripts.train_small`。

## 目录

```
mcmfdrl/
  config.py            # YAML 加载，点号取值，不可变覆写
  metrics.py           # 式(11)(13)：单车/系统平均响应时间
  env/
    queueing.py        # 式(4)(6)(7)(9)(10)(12)：M/M/1、M/M/n、Erlang-C
    channel.py         # 式(2)：香农速率、最近 c 边
    density.py         # 式(17)：半径 D 内的车辆/边密度（Algorithm 2）
    scenario.py        # 合成或真实位置场景、参数抽样、初始方案
    vec_env.py         # 状态(5c+3 维)、动作(2c 个)、增量队列状态
  models/qnet.py       # 18 -> 128 -> 128 -> 6
  agents/dqn.py        # DQN + 目标网络 + 经验回放
  agents/replay.py     # 环形缓冲区，带 next-legal 掩码
  runtime/decision.py  # Algorithm 4：Q 值掩码 + tau 阈值
  train/local.py       # Algorithm 3 的分布式训练循环
  train/federated.py   # FedAvg 聚合与广播
  train/diagnostics.py # 聚合前后测量、固定状态探针、动作执行统计
  train/runtime_trace.py # 可选的评估逐步记录与全量重算
config/default.yaml    # 论文 V-A 节全部超参
scripts/prepare_data.py # 上海数据预处理，不启动训练
scripts/scale_length_check.py # 三组诊断实验，支持 --dry-run 和 --resume
```

## 上海真实位置场景

默认仍为 `data.source: synthetic_uniform`。本地原始数据已接入预处理，可执行下列命令重新生成共享场景清单。

```powershell
python -m scripts.prepare_data
python -m scripts.prepare_data --dry-run
```

默认以 2007-02-20 23 时前后各 10 分钟为闭区间，每辆车保留最接近中心时间的一条有效观测。当前生成 3,009 个唯一基站、4,212 个车辆位置，以及三种边长各五个场景，共 15 个场景。原始与处理后数据均被 Git 忽略。

各方法应读取相同清单中的同一个场景。以下代码只加载场景，不启动训练。

```python
from mcmfdrl.config import load_config, set_in
from mcmfdrl.env.scenario import build_scenario

cfg = set_in(load_config(), "data.source", "shanghai")
cfg = set_in(cfg, "data.scenario_id", "1000-03")
scenario = build_scenario(cfg)
```

保存的场景 seed 固定位置之外的硬件与任务抽样，训练种子仍单独设置。旧配置和默认合成路径保持原行为。真实场景缺失或规模不匹配时明确报错，可通过 `data.source` 主动选择合成来源。预处理规则、参数与数据使用条款见 [data/README.md](data/README.md)。

基站与出租车数据分别来自 2014 年和 2007 年，当前组合用于静态空间实验。已在 `1000-03` 上做过 local 与 federated 的短程对照，六基线和完整场景矩阵仍待验证。

## 个性化聚合对照实验

三个脚本依次比较 FedAvg 与软聚合、本地权重、聚合时重置 Adam 和额外同步目标网络的影响。最后一组实验的 D 方案保留 90% 本地参数并融合 10% 全局均值，保留 Adam 状态和正常的周期性目标网络同步。这是探索性的算法改动。单场景、单种子的观察还需要更多独立实验验证。

复现实验需先按 [数据说明](data/README.md) 准备上海数据并执行 `python -m scripts.prepare_data`。以下命令会启动多轮 CPU 训练，固定场景为 `1500-03`，种子为 7。请在仓库根目录按顺序执行，每一步都会读取前面的输出。最后三条去掉 `--run` 可只检查输入。脚本会校验配置、轨迹和文件摘要，请在同一环境下从头生成这组记录。

```shell
python -m scripts.scale_length_check --source shanghai --scenario-id 1500-03 --seed 7 --episodes 500 --both --device cpu --threads 24 --checkpoint-every 10 --out results/diagnostics_1500-03_seed7_ep500/diagnostics.json
python -m scripts.scale_length_check --source shanghai --scenario-id 1500-03 --seed 7 --episodes 280 --method federated --device cpu --threads 24 --checkpoint-every 10 --trace-runtime --out results/diagnostics_1500-03_seed7_ep280_runtime/diagnostics.json
python -m scripts.compare_fedavg --run
python -m scripts.compare_local_weights --run
python -m scripts.compare_soft90_controls --run
```

## 在同一场景诊断 FedAvg

在仓库根目录执行。第一行只读场景和参数，第二行启动三组实验，每组 200 轮。

```powershell
python -m scripts.scale_length_check --dry-run
python -m scripts.scale_length_check --scenario-id 1000-03 --seed 7 --episodes 200 --device cpu --method all --eval-every 20
```

脚本默认选用上海位置场景 `1000-03`（4 个基站、20 辆车）。三组共用一次加载的场景、初始化种子、探索和执行顺序的随机数种子、固定探针及评估流程。各组独立建立网络和经验回放。仓库的默认合成配置不变。

| 组别 | 每隔 K 轮做的操作（默认 K = 10） | 用途 |
|---|---|---|
| A · `local` | 仅评估 | 原本地训练对照 |
| B · `local_reset` | 各车写回自身 online 参数，同步 target、重置 Adam | B−A 观察同步和重置的合并影响 |
| C · `federated` | 原 FedAvg 参数平均与广播，同步 target、重置 Adam | C−B 观察增加参数平均后的影响 |

三组保留各车经验回放、训练步数与 ε 衰减。沿用原训练的末步 `done=True` 和奖励定义。B、C 在每个 K 的倍数轮同时测操作前后，A 同轮只测一次。另在 `--eval-every` 指定的轮次和末轮评估，重合时不重复。每次都在独立环境从全本地方案运行 Algorithm 4，默认沿用原训练评估上限 25 步和阈值 0.03。可用 `--runtime-steps 100` 单独检查步数上限的影响。不同上限的结果应分开比较。

### 复查评估时的响应时间突增

`--trace-runtime` 默认关闭。开启后，脚本在每次评估时读取初始方案和每次联合动作完成后的方案，分别记录聚合前和聚合后数据。它不额外调用策略，也不改变训练、聚合、动作顺序和停止条件。以下命令只预览 45 辆车的联邦组复查，去掉 `--dry-run` 才会开始训练。

```powershell
python -B -m scripts.scale_length_check --source shanghai --scenario-id 1500-03 --seed 7 --episodes 280 --method federated --device cpu --threads 24 --checkpoint-every 10 --trace-runtime --out "results/diagnostics_1500-03_seed7_ep280_runtime/diagnostics.json" --dry-run
```

这次复查覆盖原实验第 230、240、260、270、280 轮。建议先核对相同轮次的 `T_pre` 和 `T_eval` 是否与原实验一致，再检查下列指标。

1. CSV 中的 `peak_edge_utilisation` 仍为训练当轮峰值。新增 `runtime_` 列来自评估，后缀 `_pre` 表示聚合前。控制台显示本次评估（有聚合时取聚合后）的利用率峰值 `runtime_peak`、基站 `edge`、步号 `step` 和该站当步的纯排队时间 `wait`。相同峰值取最早一步，再取最小基站编号。CSV 的利用率以比例保存。
2. `runtime_max_T_increase_step` 是平均响应时间最大单步增幅的终点。例如 21 表示从 20 到 21，若全程无上升则留空。增幅最大的一步可能与利用率峰值出现在不同步。对照这两步的负载、排队时间和动作，检查哪些车在向同一基站卸载。
3. JSON 中每条 `evaluations` 记录的 `runtime_trace.steps` 与 `T_by_step` 一一对应，聚合前数据在 `pre.runtime_trace`。第 0 步为全车端计算，没有动作字段。仅作出停止决策时不新增步骤。车辆和基站均按场景内从 0 开始的索引排列。
4. `edge_load`、`edge_capacity` 和每车调整量 `theta` 的单位为任务/秒。`edge_utilisation` 为负载除以容量。`edge_response_s` 包含排队和处理时间，`edge_wait_s` 扣除了单任务处理时间，两者都不含传输时间。
5. `requested_actions` 和 `executed_actions` 分别记录每车请求和实际执行的动作，偶数表示增加卸载，奇数表示撤回。`requested_edges` 和 `executed_edges` 给出对应基站，`-1` 表示该项无动作或无基站。`rejected_vehicles` 列出已请求但方案未改变的车辆。零奖励也可能对应一次有效动作。
6. 每步从当前方案独立重算 `T_full`，与增量结果比较。默认 `fraction` 模式下，`vehicle_T`、`T_full`、`T_abs_error` 和 `max_vehicle_abs_error` 的单位均为秒。CSV 的 `runtime_max_T_abs_error` 和 `runtime_max_vehicle_abs_error` 分别汇总整次评估中系统均值和单车的最大绝对误差。

续跑自动继承记录设置。旧报告按关闭逐步记录处理，不能通过 `--resume` 补回未保存的轨迹。请用新路径启动复查，保留原结果。

### 保存和恢复

每次启动自动新建 `results/diagnostics_<UTC时间>/`。也可通过 `--out results/my_check/diagnostics.json` 指定新路径。已有同名 JSON、CSV 或 PT 时拒绝覆盖。控制台以英文打印组别、轮次、用时及预计剩余秒数 `ETA_all`。前几轮受模型初始化和回放预热影响，建议参考满 50 轮后的耗时估算。

- `diagnostics.json` 保存每轮的训练指标和每次评估详情，包括场景摘要、配置、运行命令、Git 版本、设备和墙钟时间。每次评估更新文件。
- `diagnostics.csv` 每个评估点一行。CSV 中的训练指标对应当轮，完整训练记录在 JSON。若 Excel 锁定 CSV，可在关闭文件后用下方续跑命令重新导出。
- `diagnostics.pt` 保存当前组最近一个中间断点，默认间隔 50 轮，可用 `--checkpoint-every 10` 缩短间隔。它包含网络、优化器、回放和随机数状态。请与 JSON 放在一起，仅恢复自己生成的文件。

中断后把下方路径替换成控制台打印的 JSON 路径。脚本读取原参数并核对配置和场景，跳过完成的组。未完成组从最近断点继续，断点后的轮次会重算。当前组尚无断点时从该组第 1 轮开始。已完成全部组时只重新导出 CSV。

```powershell
python -m scripts.scale_length_check --resume "results/my_check/diagnostics.json"
```

### 看哪些指标

1. 先看 B 的 `delta_T`、`action_change_rate`、`mean_parameter_change_l2`，写回前后都应为 0。B 的后续训练仍可能受重置影响。
2. 看 C 的 `delta_T = T_eval - T_pre` 和汇总中的 `worse_after`、`mean_delta_T`。正差表示操作后变慢，单位为秒。再看末轮的 B−A、C−B 和 C−A。单个种子只能用于初筛，B−A 也无法拆开 target 同步和 Adam 重置各自的贡献。
3. 所有网络都输入同一批状态，取全本地和按固定次序轮换发出 6、12、18 步卸载请求后的所有车辆状态。只统计合法动作。JSON 保存各网络 Q 均值和标准差，`cv` 为各网络均值的总体标准差除以总均值的绝对值，分母接近零时留空。`same_input_std` 为同一状态动作对跨网络标准差的均值。动作分歧和变化率都将停止作为一种决策。C 广播后网络相同，重点看广播前的分歧与当次 `delta_T`。
4. `stop_reason` 以及 `all_no_legal_actions`、`all_legal_q_below_tau`、`reached_max_iterations` 区分无合法动作、合法 Q 均低于阈值和步数触顶。JSON 中 `max_legal_q` 按决策和车辆排列，无合法动作记为 null。`repeated_plan_count` 和 `first_repeat_period` 记录重复方案，不提前截断评估。训练时 `rejection_rate` 表示选中动作中实际没有改变方案的比例，`reward_gap_mae` 比较车辆自身动作奖励和整步响应时间改善，反映其他车辆动作的影响。

只运行 A、C 可用 `--both`。单跑一组可用 `--method local_reset` 等。按规模选择上海场景可传 `--area 2000 --edges 16 --vehicles 80`，必须唯一匹配。合成实验另加 `--source synthetic_uniform --scenario-seed 21`。`--device auto` 在 CUDA 可用时使用 GPU，否则使用 CPU。默认沿用 PyTorch 的线程数，可用 `--threads` 显式指定。

## 联邦实验：一个未复现的结论

论文 Fig. 8 称联邦训练比集中式训练更早收敛（约 2000 episode 追平、6500 稳定）。本实现
（4 车 4 边、1000 episode、其余超参照抄）得到的是相反的趋势：

| episode | 100 | 200 | 300 | 500 | 700 | 1000 |
|---|---|---|---|---|---|---|
| 联邦 | 3.005 | 2.266 | 2.045 | 1.960 | 1.297 | 0.609 |
| 非联邦 | 1.341 | 0.720 | 0.650 | 0.588 | 0.533 | 0.535 |

联邦版前期明显更差，1000 episode 才勉强追平，始终没有反超。

早期诊断（`scripts/debug_federation3.py`）中，100 个 episode 后，4 个 agent 的 Q 值量级
相差约 4 倍（1.27 / 0.34 / 1.49 / 0.65）。平均后策略 T=1.195，比最好的单体 0.899 差。
当时各网络输入来自不同车辆，输入差异也会影响 Q 值。Q 标定差异的假设仍需用同一批状态验证。

三个可能的解释，按可信度排序：

1. **车数太少**。论文是 18~80 辆，本实验只有 4 辆。FedAvg 的方差缩减需要足够多的客户端，
   4 个高度异质的模型平均更像是强正则化，把大家拉回均值。
2. **训练步数不够**。7200 episode 对 1000 episode，前期的不稳定可能只是暂态。
3. **实现细节差异**。论文未说明是否共享初始权重、聚合后是否重置优化器；本实现两者都做了
   （见上表"与论文的偏离"），仍未能复现优势。

**规模实验结论**（`scripts/scale_experiment.py`，200 episode，4 条边）：

| 车数 | 联邦最终 T | 非联邦最终 T | 差距 |
|---|---|---|---|
| 4 | 2.266 s | 0.720 s | +214% |
| 8 | 1.853 s | 0.690 s | +168% |
| 12 | 1.625 s | 0.645 s | +152% |

差距确实随车数收窄，但幅度远不足以追平；而且联邦曲线**越训越差**（4 车：1.76 → 2.27 s），
非联邦则单调下降。此前试过每 2 或 10 轮聚合、共享初始化和聚合后重置 Adam，仍然观察到差距。
这些实验没有单独隔离同步与重置的影响。上面的三组诊断可进一步检验参数平均的作用。

## 与论文的偏离（必须记录）

| 项 | 论文 | 本实现 | 原因 |
|---|---|---|---|
| 式(11) 口径 | `t_i = max(o_ij · t_ij)` | `response_time_mode` 三选一，默认 `fraction` | 原文量纲是队列长度不是时间；另提供 `paper_literal` 与物理自洽的 `parallel_max` 便于敏感性对照 |
| C3 初始可行性 | 未说明 | 对 `(f_v, b_i)` 拒绝采样，保证 `ρ_v ≤ 0.95` | 按原文区间抽样时 `μ_v` 最低 0.5 task/s < `λ=0.7`，全本地方案本身就违反 C3 |
| 数据集 | Shanghai BS + Shanghai 出租车轨迹 | 默认均匀撒点，已支持加载 15 个上海真实位置场景 | 使用作者基站工作簿与出租车镜像，2014 年基站位置和 2007 年车辆快照组合为静态场景，详见 [data/README.md](data/README.md) |
| 随机种子 | 未说明 | 全部固定，`config.scenarios.seed` | 可复现性 |
| 训练框架 | TensorFlow 2.13 | PyTorch | 不影响算法语义 |
| 联邦初始化 | 未说明 | 所有 agent 从同一初始模型出发，探索流独立 | 不同盆地初始化的参数平均会破坏网络（已用实验验证） |
| 聚合后优化器 | 未说明 | 重置 Adam 状态 | 参数被覆盖后旧动量与新参数不匹配，会立刻发散 |

## 进度

| 阶段 | 状态 |
|---|---|
| 0 环境骨架 | ✅ 完成（56 项测试） |
| 1 单机 DQN | ✅ 完成（M=3,N=1 与枚举最优 gap 0.00%，69 项测试） |
| 2 联邦聚合 | 🟨 管线完成；**"加速收敛"未复现**（见下节诊断） |
| 3 六个基线 | ⬜ |
| 4 实验矩阵与成图 | ⬜ |
