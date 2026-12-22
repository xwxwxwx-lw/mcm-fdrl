# 数据说明与接入规范

最后核查于 2026-12-20。**仓库默认使用合成均匀撒点**，用于环境、DQN 和联邦管线的调试。上海基站和出租车的预处理及场景加载已实现，本地已生成 15 个真实位置场景，尚未启动真实数据训练。

论文原始链接目前仍不可用：

- `http://sguangwang.com/TelecomDataset.html` → 404
- `https://cse.hkust.edu.hk/scrg/` → 403

但数据本身还有作者页面和镜像。**不要把原始数据提交到 Git**：基站数据明确禁止再分发，出租车数据也有各自的使用条款。

## 1. 数据源

### 1.1 上海电信基站数据

- 作者页面：<https://wangshangguang.github.io/telecom_dataset/>
- 15 天数据直链：<https://wangshangguang.github.io/files/telecom.zip>
- 6 个月数据：页面提供百度网盘 / Google Drive 入口。

页面说明：上海电信数据，6 个月约 720 万条记录，3233 个基站、9481 部手机。**复现只需要基站经纬度，15 天数据通常已经够用**，不需要一开始下载 6 个月版本。

字段（页面表格）：Month、Date、Start Time、End Time、Base Station Location（经纬度）、Mobile Phone ID。

使用条款：免费用于教育/非商业研究；不得把数据再分发给第三方；需引用页面列出的三篇论文：

1. Yuanzhe Li, Ao Zhou, Xiao Ma, Shangguang Wang, "Profit-aware Edge Server Placement," IEEE IoT Journal, 2022.
2. Y. Guo, S. Wang, A. Zhou, J. Xu, J. Yuan, C. Hsu, "User Allocation-aware Edge Cloud Placement in Mobile Edge Computing," Software: Practice and Experience, 2020.
3. S. Wang, Y. Guo, N. Zhang, P. Yang, A. Zhou, X. Shen, "Delay-aware Microservice Coordination in Mobile Edge Computing: A Reinforcement Learning Approach," IEEE TMC, 2021.

### 1.2 上海出租车 GPS 数据

论文的第二个数据源是上海出租车位置数据。可用的镜像/入口：

- Baidu AI Studio：<https://aistudio.baidu.com/datasetdetail/87160>
- NODA：<https://noda.ac.cn/datasharing/datasetDetails/619a148a85146f1e5812b4a7>
- 大连理工镜像说明页：<http://sem.dlut.edu.cn/info/1883/16090.htm>

典型内容：约 4000 辆出租车、2007-02-20 一天、1 分钟采样；字段为车辆 ID、时间、经度、纬度、速度、载客状态等。

论文并不需要完整轨迹，只需要**某个时间、某个区域内车辆的位置**。因此一天的数据足够：选一个时间窗口（例如论文 Fig. 3 使用的 23:00 附近），每辆车取一个位置即可。下载时注意镜像自身的登录要求和使用条款；同样不要把原始数据提交到 Git。

## 2. 目录约定

```text
data/
  raw/                 # 不提交；放官方下载文件
    telecom/           # 基站压缩包解压后的文件
    taxi/              # 出租车轨迹文件
  processed/           # 不提交；由 prepare_data.py 生成
    edges.csv
    vehicles.csv
    scenarios.json
  README.md            # 本文件（提交）
```

在 `.gitignore` 中已忽略 `data/raw/` 和 `data/processed/`。只提交下载说明、预处理脚本和场景生成逻辑。

## 3. 预处理后的最小格式

### `data/processed/edges.csv`

```csv
edge_id,lon,lat
e0001,121.4511,31.2289
```

- 一行一个唯一基站/边缘；
- 经纬度保留原始坐标，后续再投影到局部米制坐标。

### `data/processed/vehicles.csv`

```csv
vehicle_id,lon,lat,time
v0001,121.4502,31.2277,2007-02-20 23:00:00
```

- 一行一个车辆在该时间窗口的代表位置；
- 允许同一车辆在完整轨迹中多次出现，但生成场景时应先按车辆聚合到时间点。

### `data/processed/scenarios.json`

实际文件使用版本化的清单结构。以下片段展示主要字段，完整文件还保存过滤统计、输入路径、工作簿 SHA256、投影和采样规则。

```json
{
  "version": 1,
  "source": "shanghai_telecom_taxi",
  "seed": 2025,
  "time_window": {
    "center": "2007-02-20 23:00:00",
    "minutes_each_side": 10
  },
  "projection": "local_equirectangular",
  "scenarios": [
    {
      "scenario_id": "1000-03",
      "area_m": 1000,
      "n_edges": 4,
      "m_vehicles": 20,
      "seed": 42,
      "center_lon_lat": [121.45, 31.23],
      "edges": ["e0001", "..."],
      "edge_pos": [[100, 200], [300, 400]],
      "vehicles": ["10001", "..."],
      "vehicle_pos": [[300, 400], [500, 600]]
    }
  ]
}
```

所有基线必须使用同一份场景文件，禁止各自重新撒点。

## 4. 预处理规则

1. **基站**：去重、去除非法经纬度；按上海范围做粗略过滤（约东经 120.8–122.2，北纬 30.6–31.9）。只保留经纬度即可，论文不需要手机记录字段。
2. **出租车**：解析时间；过滤掉经纬度缺失/越界记录；在 23:00 附近取一个时间窗口；每个车辆 ID 取该窗口内的一个位置（或取窗口中心最近的一条）。
3. **坐标投影**：以区域中心为原点，把经纬度转成局部米制坐标（等距圆柱投影即可；1 km 范围内误差可忽略）。
4. **场景**：按论文设置 3 种区域大小，每种 5 个场景：
   - 1000×1000 m²：4 个边缘，18–22 辆车；
   - 1500×1500 m²：9 个边缘，43–47 辆车；
   - 2000×2000 m²：16 个边缘，78–82 辆车。
   在上海范围内寻找满足“边缘数/车辆数足够”的候选方框，每个方框随机抽取相应数量的点；每个车辆连接最近的 3 个边缘。若真实数据在某个方框内数量不足，换方框或放宽范围，并记录调整。
5. **密度特征**：真实出租车分布是非均匀的，正好用于 Algorithm 2 的边缘车辆密度；不要在最终论文里改用均匀撒点，否则这个核心特征会退化。
6. **可复现性**：固定随机种子，保存场景 JSON、过滤条件、坐标范围和时间窗口。

## 5. 已实现的数据接入

### 5.1 生成本地文件

在仓库根目录执行下列命令。它只进行预处理，不启动训练，也不修改 `results/` 或 `figures/`。

```powershell
python -m scripts.prepare_data
# 只检查过滤和场景可行性，不写文件
python -m scripts.prepare_data --dry-run
# 参数示例
python -m scripts.prepare_data --time "2007-02-20 23:00:00" --window-minutes 10 --areas 1000 1500 2000 --seed 2025 --grid-step-m 250
```

默认路径是 `data/raw/telecom/dataset-telecom/data_6.1~6.30_.xlsx` 和 `data/raw/taxi/taxi/Taxi_070220/`。可通过 `--telecom`、`--taxi-dir`、`--output-dir` 覆写。默认生成三种面积，每种五个场景，也可使用 `--scenarios-per-area 1` 至 `5`。M 按配置中心值加 `index - repeats // 2` 计算，单场景对应配置的中心车数。

预处理流式读取工作簿的全部工作表，按数值经纬度去重，不导出手机 ID。车辆文件按名称排序读取，仅处理 `Taxi_<数字>`，每个车辆 ID 在闭区间 22 时 50 分至 23 时 10 分内保留最接近中心时刻的有效位置。等距时优先较早时间，同一时间戳重复时保留首先读取的一条。时间按数据文件中的上海本地时间解释，不进行时区转换。

候选方框中心使用 250 m 网格，原点是过滤范围的中点。各方框使用自身中心纬度进行局部等距圆柱投影，地球半径取 6,371,000 m，再平移半边长，使坐标落在 `[0, area_m]`。每种边长先安排车数最多的场景，再优先选择与该组已选方框重叠面积最小的候选。同组中心互异，方框仍可能重叠，也可能复用部分原始基站或车辆。每个场景内部无放回抽样，不通过补造位置满足数量要求。数据不足时明确报错，在解析和可行性检查完成前保留已有输出。

### 5.2 加载同一场景供各方法使用

`config/default.yaml` 的 `data.source` 默认是 `synthetic_uniform`，旧配置缺少 `data` 时也沿用合成路径。选择真实数据时使用 `shanghai`。以下示例只构造场景。

```python
from mcmfdrl.config import load_config, set_in
from mcmfdrl.env.scenario import build_scenario

cfg = set_in(load_config(), "data.source", "shanghai")
cfg = set_in(cfg, "data.scenario_id", "1000-03")
scenario = build_scenario(cfg)
# 将同一个 scenario 传给所有待比较方法
```

也可保持 `data.scenario_id: null` 并给 `build_scenario(cfg, area)` 传入 `size_m`、`n_edges` 和 `m_vehicles`，按三者精确匹配。显式 ID 与 area 同时传入时，两者都必须匹配，防止静默改变实验规模。文件缺失、匹配数量不等于一、损坏坐标或重复 ID 都会报错。需要合成数据时显式使用 `synthetic_uniform`，选择真实来源后不会静默生成替代位置。

`data.processed_dir` 相对仓库根目录解析，也支持绝对路径。各方法读取同一份 `scenarios.json` 中的同一个 `scenario_id`，直接使用保存的 ID 和米制坐标。场景清单中保存的 seed 固定 CPU、任务大小等随机抽样，此时 `build_scenario` 的调用方 seed 不改变场景，训练随机种子仍由训练接口单独控制。在同一配置下，各方法得到相同的坐标、连接、信道、任务和硬件参数。

基站记录来自 2014 年，车辆快照来自 2007 年。这是基于真实空间位置组合的静态实验场景，不能据此声称重建了同一时刻的历史网络。

## 6. 如果下载仍失败

优先排查镜像/登录/网络，不要马上放弃真实数据。若确实拿不到，可用**非均匀**合成数据替代：

- 基站：OpenCelliD 上海蜂窝基站，或出租车热点中心；
- 车辆：高斯混合 / Poisson cluster process / 热点+稀疏区域；
- 也可用其他城市的公开出租车轨迹（Porto、Rome、Chicago、Didi GAIA 等），但要在论文中注明城市替换。

不要用“区域内均匀撒点”作为最终论文数据；它会让边缘密度近似常数，无法检验论文的核心增量。

## 7. 给 Codex 的数据接入 prompt

先让 Codex 读 `data/README.md`、`README.md`、`REPRODUCTION_PLAN.md`，然后发：

```text
请先读 data/README.md、README.md 和 REPRODUCTION_PLAN.md，不要改现有算法和已有 results。

任务：为真实上海数据增加接入路径，保留现有合成数据作为 fallback。
1. 新增 scripts/prepare_data.py：
   - 读取 data/raw/telecom/ 和 data/raw/taxi/；
   - 生成 data/processed/edges.csv、vehicles.csv、scenarios.json；
   - 支持时间窗口、区域大小、场景 seed 等参数；
   - 对缺失/越界数据做过滤并打印统计信息。
2. 在 config/default.yaml 增加 data.source，默认仍为 synthetic_uniform；
3. 让 mcmfdrl/env/scenario.py 支持从 processed 数据加载场景，而不是只做随机撒点；
4. 所有基线必须共用同一场景文件；
5. 不要提交 data/raw/ 和 data/processed/，不要改坏现有 77 个测试；
6. 只写代码和测试，不实际下载数据，不启动训练；说明还需要人工确认的数据条款。
```

## 8. 本地已下载文件与校验（2026-12-20）

原始数据只放在本地，未提交 Git。

### 基站数据

- 文件：`data/raw/telecom/telecom.zip`
- 大小：53,432,897 bytes
- SHA256：`2BBE3D87F46BC647244643D0131FD940B0874DAC0CFF207C92AAC70812AE0C32`
- 解压后：`data/raw/telecom/dataset-telecom/data_6.1~6.30_.xlsx`
- xlsx 大小：54,853,902 bytes，SHA256：`0E47FCA84DFF0801EB33D7C6DA689A4993DDE5D89EC819EE92026072E25262AC`
- 实际文件名是 `data_6.1~6.30_.xlsx`（2014 年 6 月），不是 15 天；预处理时请统计实际日期覆盖范围。
- 表头：`month, date, start time, end time, location(latitude/lontitude), user id`；位置列是 `纬度/经度` 字符串。
- 来源：作者页面 <https://wangshangguang.github.io/telecom_dataset/>；原始链接已失效，当前从作者 GitHub Pages 对应仓库的 `files/telecom.zip` 获取。

### 出租车数据

- 文件：`data/raw/taxi/taxi.zip`
- 大小：40,393,177 bytes
- SHA256：`E76B7B5904582E0383546FEC4AE994D5AA36BD86E6FF5AAA060974F9064097CB`
- 解压后：`data/raw/taxi/taxi/Taxi_070220/`，共 4316 个车辆文件（约 330 MB），另有 `LogViewPro.exe`（不要运行）。
- 样例格式：`车辆ID,时间,经度,纬度,速度,角度,状态`
  ```text
  10001,2007-02-20 00:02:27,121.423167,31.165233,  7,116,3
  ```
- 来源：GitCode 上的第三方镜像 <https://gitcode.com/open-source-toolkit/659ba>；原始描述来自 HKUST 的 Shanghai taxi 数据。**第三方镜像只用于本地研究，论文引用应指向 HKUST 原始数据，并在投稿前核对原数据使用条款。**

### 预处理依赖

读取 `.xlsx` 使用 `openpyxl>=3.1` 的只读模式，已加入 `requirements.txt`。当前本地环境已安装。新环境可执行下列命令。

```powershell
python -m pip install -r requirements.txt
```

### 实际预处理统计

使用默认参数得到下列结果。CSV 记录数不含表头。

| 项目 | 数量 |
|---|---|
| 基站工作表数据行 | 611,506 + 617,629 = 1,229,135 |
| 缺失位置 | 97,680 |
| 上海范围外位置 | 14,196 |
| 有效位置记录 | 1,117,259 |
| 唯一基站 / edges.csv 记录 | 3,009 |
| 出租车文件 | 4,316 |
| 出租车原始行 | 6,075,587 |
| 出租车上海范围外行 | 4,775 |
| ±10 分钟内有效观测 | 89,338 |
| 每车一个位置 / vehicles.csv 记录 | 4,212 |
| 保存的场景 | 15 |

工作簿有两个工作表，统计日期覆盖 2014 年 6 月 1 至 30 日。实际起止时间列另行统计并保存在清单中，部分记录的起始时间在 5 月 31 日。出租车文件均为无表头的七列 CSV 文本。

| 场景 ID | 边长 / m | N | M |
|---|---|---|---|
| 1000-01 至 1000-05 | 1000 | 4 | 18、19、20、21、22 |
| 1500-01 至 1500-05 | 1500 | 9 | 43、44、45、46、47 |
| 2000-01 至 2000-05 | 2000 | 16 | 78、79、80、81、82 |

## 9. 状态

- [x] 下载基站数据并解压到 `data/raw/telecom/`
- [x] 下载上海出租车数据并解压到 `data/raw/taxi/`
- [x] 运行 `scripts/prepare_data.py` 生成 `data/processed/`
- [x] 接入共享场景加载并增加不依赖原始数据的测试
- [ ] 用真实数据重跑关键场景和图表
- [x] 在 README 中记录数据引用、过滤条件、场景数量和组合方式
- [ ] 在最终论文中核对原数据使用条款并补齐数据引用
