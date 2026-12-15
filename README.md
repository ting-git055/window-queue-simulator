# 窗口排队模拟器

> 用 SimPy 做 M/M/c 离散事件仿真，再用 Erlang C 稳态公式对照：开几个窗口，等待才能达标？

[GitHub 仓库](https://github.com/ting-git055/window-queue-simulator) ·
[![CI](https://github.com/ting-git055/window-queue-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/ting-git055/window-queue-simulator/actions/workflows/ci.yml)

`Python 3.11` · `SimPy 4.1.2` · `NumPy 2.4.6` · `pandas 2.3.3` · `Plotly 7.1.0` · `Streamlit 1.68.0` · `59 项测试通过`

![窗口排队模拟器界面](docs/images/app-overview.png)

这是一个面向排队论 / 运筹学学习的交互式仿真项目。输入平均到达率、平均服务时间和开放窗口数，
SimPy 驱动“到达 → 排队 → 接受服务 → 离开”的离散事件过程；页面实时给出平均等待、最长等待、
窗口利用率和等待超时概率，并比较不同窗口数的配置。项目同时实现 Erlang C 稳态公式做对照，
并根据可配置的服务目标给出最小达标窗口数建议。

## 核心功能

- **自定义 M/M/c 场景**：平均到达率 `lambda`（人/分钟）、平均服务时间 `s`（分钟/人）、当前窗口数 `c`、
  仿真时长、预热时长、重复次数、随机种子、超时阈值和目标超时概率。
- **离散事件仿真**：NumPy 生成泊松到达和指数服务时间样本，SimPy 的 `Resource` 处理排队、服务占用与释放。
- **多次重复与公共随机数**：默认 `200` 次独立重复；对每次重复只生成一次顾客流并在所有窗口数之间复用，
  即公共随机数；第 `r` 次重复使用种子 `base_seed + r`。
- **关键指标**：平均等待、最长等待（批次极值）、窗口利用率、等待超过阈值的概率、系统负载 `rho`，
  并给出近似 95% 置信区间。
- **配置对比与建议**：比较 1–8 个窗口，画出平均等待、理论值、超时概率、目标准线和排队过程时间线；
  在“系统稳定且超时概率不超过目标”的条件下推荐最小窗口数。
- **理论对照**：实现 Erlang C、稳态平均等待 `Wq` 和超时概率 `P(Wq > t)`，与有限时域仿真结果并排展示。
- **可复现工程**：固定依赖版本、CLI 实验脚本（支持 `--check` 校验）、59 项 pytest / Streamlit AppTest、
  GitHub Actions 工作流、真实运行截图和 10 秒演示 GIF。

## 演示

![调整目标概率与窗口数的演示](docs/demo.gif)

> 演示内容：将目标超时概率从 10% 放宽到 15%，推荐窗口数从 4 变为 3；将当前窗口数依次调到 3 和 2，
> 对比当前指标与排队过程，并在当前窗口数不足时看到“不稳定”提示。动图为 10.0 秒、7 帧。

更多截图：

| 窗口配置对比与建议 | 单次仿真的排队过程 |
| --- | --- |
| [![窗口配置对比界面](docs/images/app-comparison.png)](docs/images/app-comparison.png) | [![排队过程界面](docs/images/app-process.png)](docs/images/app-process.png) |

## 问题与模型

一个服务场所有 `c` 个同质窗口，顾客按平均速率 `lambda` 到达，每个窗口对一位顾客的平均服务时间为 `s`。
设单窗口服务率 `mu = 1/s`，则：

- 提供的负载（offered load）：`a = lambda / mu = lambda * s`（erlang）
- 服务强度：`rho = a / c = lambda / (c * mu)`

**M/M/c 假设**：

1. 到达是泊松过程，即到达间隔服从均值为 `1/lambda` 的指数分布；
2. 服务时间服从均值为 `s` 的指数分布；
3. `c` 个窗口同质、并联，共用一条先到先服务（FCFS）队列；
4. 队列容量无限，顾客不放弃、不插队，也没有优先级；
5. 初始时刻系统为空，仿真用预热时段减轻初始瞬态的影响。

只有 `rho < 1` 时，稳态才存在。若 `rho >= 1`，平均到达速率不低于总服务能力，
长期平均等待和队列长度会持续增长；此时 Erlang C 的稳态公式不适用，只能看有限时域仿真的趋势。

### Erlang C 稳态公式

在 `rho < 1` 时，等待概率由 Erlang C 公式给出：

$$
C(c,a)=
\frac{\dfrac{a^c}{c!\,(1-\rho)}}
{\displaystyle\sum_{k=0}^{c-1}\dfrac{a^k}{k!}+\dfrac{a^c}{c!\,(1-\rho)}}.
$$

由此得到稳态平均排队等待时间、平均逗留时间、等待超过 `t` 的概率和窗口利用率：

$$
W_q=\frac{C(c,a)}{c\mu-\lambda},
\qquad
W=W_q+\frac{1}{\mu},
\qquad
\Pr(W_q>t)=C(c,a)e^{-(c\mu-\lambda)t},
\qquad
\rho=\frac{\lambda}{c\mu}.
$$

### 仿真与统计口径

- **等待时间**：开始服务时刻 − 到达时刻（不含服务时间本身）。
- **观测时段**：`[warmup, duration]`。只有到达时间不早于预热结束的顾客进入等待统计；预热期到达的顾客
  仍会影响系统状态，其服务占用时间也计入日历时间利用率。
- **窗口利用率**：各窗口在观测时段内的忙碌时间之和 ÷ `(c * (duration - warmup))`。
- **超时概率**：观测顾客中等待时间严格大于阈值的比例。
- **最长等待**：本批所有重复中观测到的最大值（批次极值，随重复次数增加通常会增大）。
- **95% CI**：对每个窗口数先计算每次重复的指标，再用 `mean ± 1.96 * s / sqrt(R)` 做正态近似。
- **配置建议**：在比较的 1–8 个窗口中，取满足 `rho < 1` 且仿真 `P(W > threshold) <= target` 的最小 `c`。
  建议依据是仿真点估计，不是对现实服务水平的保证。

## 默认实验与结果

默认场景：

| 参数 | 值 |
| --- | ---: |
| 平均到达率 `lambda` | 1.2 人/分钟 |
| 平均服务时间 | 2.0 分钟/人（`mu = 0.5` 人/分钟/窗口） |
| 比较窗口数 | 1–8 |
| 仿真时长 / 预热 | 240 / 30 分钟 |
| 重复次数 / 随机种子 | 200 / 2026 |
| 超时阈值 / 目标 | 5 分钟 / `P(W>5) <= 10%` |

每个窗口数在 200 次重复中有 `57,561` 个到达记录，其中 `50,250` 个是观测时段内到达的顾客；
因为使用公共随机数，各窗口数的观测顾客数相同。

### 各窗口数对比

数据来自 [`results/window_comparison.csv`](results/window_comparison.csv)：

| 窗口 `c` | 平均等待（分钟） | 最长等待（分钟） | 利用率 | 仿真 `P(W>5)` | 理论 `Wq`（分钟） | 理论 `P(W>5)` | 判定 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 189.8 | 466.3 | 100.0% | 100.0% | — | — | 不稳定 |
| 2 | 30.56 | 118.4 | 99.3% | 92.5% | — | — | 不稳定 |
| 3 | 1.99 | 23.53 | 79.9% | 12.7% | 2.16 | 14.4% | 未达标 |
| 4 | 0.357 | 9.64 | 60.0% | 0.56% | 0.359 | 0.53% | **推荐** |
| 5 | 0.088 | 5.29 | 48.0% | 0.0098% | 0.087 | 0.0171% | 达标 |
| 6 | 0.0225 | 4.57 | 40.0% | 0（未观测到） | 0.0222 | 0.000493% | 达标 |
| 7 | 0.00525 | 3.04 | 34.3% | 0（未观测到） | 0.00546 | 0.0000127% | 达标 |
| 8 | 0.00107 | 1.48 | 30.0% | 0（未观测到） | 0.00126 | 0.000000294% | 达标 |

> `c=1,2` 时 `rho >= 1`，稳态不存在，因此理论列留空；它们的仿真数值只是有限时长内的积压趋势。
> 表格中 `0（未观测到）` 指这 50,250 个观测样本中没有出现等待超过 5 分钟的顾客，不代表真实概率严格为零。
> `最长等待` 是 200 次重复中的最大值；更多细节和 95% CI 见 [`results/README.md`](results/README.md) 和
> [`docs/experiment_report.md`](docs/experiment_report.md)。

### 关键观察

1. **默认目标下推荐 4 个窗口**。`c=3` 虽然稳定（`rho=0.80`），但仿真超时概率约 12.7%，高于 10%；
   `c=4` 后降到约 0.56%，是最小达标配置。
2. **增加窗口有清晰的代价**。从 3 个窗口增加到 4 个，超时概率从 12.7% 降到 0.56%，
   同时窗口利用率从 79.9% 降到 60.0%；再增加到 5 个窗口，超时概率约 0.0098%，利用率约 48.0%。
   结果帮助权衡“等待体验”和“窗口空闲成本”。
3. **仿真值与 Erlang C 理论值相互印证**。`c=4` 时，仿真平均等待为 `0.357 ± 0.032` 分钟
   （理论 0.359），仿真 `P(W>5)` 为 `0.56% ± 0.25%`（理论 0.53%）；利用率仿真值 60.0%，理论值 60.0%。
4. **建议依赖服务水平目标**。同一批仿真数据下，目标为 15% 时最小达标窗口数变为 3，
   目标为 5% 或 10% 时仍为 4。
5. **最长等待和超时概率不是同一件事**。`c=4` 时 200 次重复中的最长等待为 9.64 分钟，
   但超时顾客占比只有 0.56%；前者是批次极值，后者是比例，解释时需要区分。
6. **不稳定配置不能按稳态解读**。`c=1,2` 时有限时域内仍能得到数值，但队列在持续积压；
   它们被明确标记为“不稳定”，不会进入推荐候选。

## 快速开始

要求 Python 3.11（本项目在 Python 3.11.8、Windows 11 下开发和验证）。

```bash
git clone https://github.com/ting-git055/window-queue-simulator.git
cd window-queue-simulator

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

浏览器打开 <http://localhost:8501>。默认参数需要模拟 8 个窗口数 × 200 次重复，
首次计算会花费几秒，之后结果会由 Streamlit 缓存；更快的实验可以在侧边栏减少重复次数。

### 运行测试

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

当前本地结果：**59 passed**。

### 复现实验

```bash
# 重新计算并覆盖 results/ 中的 CSV / JSON
python scripts/run_experiments.py

# 只重新计算并与已提交结果比较（CI 使用）
python scripts/run_experiments.py --check
```

`--check` 会按与当前代码相同的随机种子、重复次数和公式重新运行，随后按容差比较数值列
（相对误差 `1e-7`、绝对误差 `1e-12`，允许 NaN 对齐），并要求文本/布尔列一致。
它不依赖网络。

### 可选：重新生成截图和 GIF

先启动应用，再另开终端：

```bash
python scripts/capture_assets.py --url http://127.0.0.1:8501
```

脚本需要 Selenium 4 和本机 Edge（可用 `--browser chrome` 切换浏览器），由 Selenium Manager
首次运行时解析对应驱动。没有浏览器环境不影响应用运行、测试或实验复现；仓库内已提交现成截图和 GIF。

## 项目结构

```text
window-queue-simulator/
├── app.py                          # Streamlit 页面
├── assets/style.css                # 页面样式
├── queue_lab/
│   ├── model.py                    # 配置、指标和验证
│   ├── simulation.py               # NumPy 顾客流 + SimPy 事件仿真
│   ├── theory.py                   # Erlang C / M/M/c 稳态公式
│   ├── analysis.py                 # 重复汇总、理论对照和推荐
│   ├── plotting.py                 # Plotly 图形
│   └── scenarios.py                # 默认场景与比较范围
├── scripts/
│   ├── run_experiments.py          # 生成 / 校验可复现实验数据
│   └── capture_assets.py           # 截屏与 10 秒 GIF
├── tests/                          # 59 项测试
├── results/                        # 汇总、逐次重复、参考时间线和元数据
├── docs/
│   ├── demo.gif                    # 10 秒演示动图
│   ├── experiment_report.md        # 完整实验报告
│   ├── resume_bullets.md           # 简历描述、术语与面试要点
│   └── images/                     # 真实运行截图
├── requirements.txt                # 运行时依赖（固定版本）
├── requirements-dev.txt            # 测试与截图工具
├── .streamlit/config.toml          # 主题和本地配置
├── .github/workflows/ci.yml        # CI 工作流
└── README.md
```

## 工程与验证

- **分层实现**：数值随机输入和 SimPy 队列仿真相分离，Erlang C 理论、重复汇总、推荐规则和绘图分别在
  `queue_lab/` 的模块中；Streamlit 页面逻辑在 `app.py`。理论、仿真和页面可以独立测试。
- **理论测试**：M/M/1 的闭式结果、M/M/4 的手算结果、`rho=1` 的稳定性边界、`P(W>0)=Erlang C`、
  超时概率随阈值单调下降、非法输入。
- **仿真测试**：确定性顾客流下的单窗口排队和双窗口并行；预热期对等待统计与利用率的影响；
  没有观测顾客和空输入；时间线采样；同一随机种子的可复现性；不同窗口数共享同一顾客流；
  非法流、非法窗口数和非法配置。
- **分析测试**：从逐次重复正确汇总均值、最大值、利用率和概率；不稳定配置无稳态理论值；
  推荐规则取最小稳定达标窗口数；目标列和推荐标记；公共随机数下各窗口数的到访数一致。
- **界面测试**：Streamlit `AppTest` 覆盖默认推荐（4 个窗口）、目标概率变化使推荐变为 3、
  当前窗口数变化、当前窗口不稳定时的警告、自定义到达率触发重算、恢复默认、非法预热区间、
  超大预计顾客数拦截、CSV 列结构。
- **可复现性**：`scripts/run_experiments.py --check` 已在本地通过；GitHub Actions 工作流
  在每次 push / PR 时运行 `pytest` 和 `--check`。
- **依赖固定**：`requirements.txt` 固定 `numpy==2.4.6`、`pandas==2.3.3`、`plotly==7.1.0`、
  `simpy==4.1.2`、`streamlit==1.68.0`。

本地实测结果（Windows、Python 3.11.8、上述依赖）：

```text
python -m pytest -q
59 passed

python scripts/run_experiments.py --check
OK：已有结果与重新计算结果一致
```

## 模型边界与局限性

- **只支持 M/M/c**：指数到达间隔、指数服务时间、同质窗口、单一 FCFS 队列、无限容量，
  顾客不放弃、不插队、无优先级。不是 M/G/c 或一般排队系统的精确求解器。
- **时齐参数**：`lambda` 和 `s` 在仿真期间固定；没有建模午高峰/晚高峰等时变到达率。
- **稳态理论只对 `rho < 1` 有意义**：不稳定时的仿真数字只反映有限时域趋势，不能外推到长期平均。
- **仿真不确定性与稀有事件**：超时概率很小时，有限重复次数可能低估或高估尾部；
  `c>=6` 时默认样本没有观测到超时顾客，不等于真实概率为零。95% CI 使用正态近似。
- **最长等待是批次极值**：它对重复次数敏感，不是稳态期望，也不能替代平均等待或分位数。
- **建议不是成本最优解**：推荐规则只看“稳定 + 超时概率达标”，没有把工资、场地、等待体验折算成金额；
  利用率只是成本代理。目标概率和阈值改变时建议会变，应结合场景理解。
- **不用于真实运营承诺**：真实服务时间往往不是指数分布，窗口可能不同质，顾客可能放弃或换队；
  此时结果只能作为近似。项目不调用在线模型或外部 API，也没有部署为线上服务。

## 简历与面试

可改写的简历条目、术语约定、面试讲法和“表述红线”见
[`docs/resume_bullets.md`](docs/resume_bullets.md)。

其中特别提醒：

- 本仓库是**个人项目**，当前没有使用“独立完成”的表述。若代码和文档有他人的实际参与，或使用了生成工具，
  请不要写“独立完成”，并确保自己能解释每个模块。
- M/M/c 和 Erlang C 是经典模型，不是本项目“提出”的新算法或新公式。
- 项目是固定假设下的 M/M/c 仿真与达标建议实验台，不是“通用排队求解器”或“生产级优化平台”。
- 所有引用的数字都来自已提交的 `results/` 和真实运行截图；不要补造用户量、上线地址或成本节省数字。

## 后续可扩展

- 加入时变到达率（分时段泊松过程）和非指数服务时间（如 Erlang / 对数正态分布），并重新检验理论近似。
- 加入顾客放弃、换队、优先级、多队列等行为，比较不同排队规则。
- 做窗口数量的成本模型：工资 + 等待时间惩罚项，给出真正的成本最优配置。
- 研究 batch means、置信区间覆盖率和更稳定的尾部概率估计。
- 部署为在线演示，并增加批量参数扫描和结果图表导出。

## 参考

- L. Kleinrock. *Queueing Systems, Volume I: Theory*. Wiley, 1975.
- M. Harchol-Balter. *Performance Modeling and Design of Computer Systems: Queueing Theory in Action*.
  Cambridge University Press, 2013.
- SimPy documentation: <https://simpy.readthedocs.io/>
- Streamlit documentation: <https://docs.streamlit.io/>
- Plotly Python documentation: <https://plotly.com/python/>

## License

MIT License，见 [LICENSE](LICENSE)。
