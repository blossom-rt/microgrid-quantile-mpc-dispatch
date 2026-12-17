# 非孤岛式微网分位数安全裕度规划与多时刻缩减时域滚动调控

**Quantile-Safe Margin Planning and Multi-Epoch Shrinking-Horizon Rolling Dispatch for Grid-Connected Microgrids**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](submission/code/requirements.txt)
[![Solver](https://img.shields.io/badge/Solver-HiGHS%20Convex%20LP-0072B2)](src/microgrid_core.py)
[![Control](https://img.shields.io/badge/Control-Shrinking--Horizon%20Quantile--MPC-009E73)](src/benchmark_jan.py)
[![Audit](https://img.shields.io/badge/Physical%20%26%20Billing%20Audit-47%2C096%20Passed%20%280%20Errors%29-brightgreen)](results/audit_report.json)
[![Leakage](https://img.shields.io/badge/Causal%20Leakage-0.0%20kWh%20Verified-blue)](results/metrics.json)
[![Paper](https://img.shields.io/badge/Paper-51%20Pages%20XeLaTeX-CC79A7)](paper/main.tex)

> **Single-Source-of-Truth Numerical Discipline**: Every metric reported below is programmatically traced to [results/metrics.json](results/metrics.json), [results/optimization_extensions.json](results/optimization_extensions.json), [results/eda_stats.json](results/eda_stats.json), and [results/audit_report.json](results/audit_report.json), and verified against the audited submission workbooks (`result1.xlsx`–`result4-3.xlsx`).

---

## 1. 研究背景与方法论架构 / Overview & Methodology

针对高比例分布式光伏并网下的非孤岛式微网（Grid-Connected Microgrid）经济调度问题，系统按标准当地时钟以 10 min 步长（ $\Delta t = 1/6$ h，自然日 0:00–24:00 共 $T = 144$ 步）运行，需同时协调**单向购电边界**（ $p_t, q_t, e_t \ge 0$，禁止倒卖）、**双向损耗锂电池储能**（额定容量 12,000 kWh，运行边界 [1,200, 10,800] kWh，最大功率 5,000 kW，充放电效率 $\eta_c = \eta_d = 0.90$）以及**三重非对称惩罚机制**：

- **下调违约扣费**：日内削减原计划购电（ $q_t < p_t$）需承担交易时刻电价 0.5× 的违约沉没成本；
- **上调超额购电**：日内追加购电（ $q_t > p_t$）按交易时刻电价的 1.5× 结算；
- **实时紧急购电**：运行中供电缺口超出储能最大可放电力时，按交易时刻电价的 5.0× 强制紧急兜底购电。

围绕信息结构从**确定性静态 → 固定分时日前随机 → 四时刻滚动追索 → 实时波动电价协同调控**的四阶段演进脉络，本项目构建了“**严格因果预测—报童临界分位数理论—异方差动态分位数缩减时域模型预测控制（Shrinking-Horizon Quantile-MPC）**”一体化求解框架：

1. **问题 1（确定性稳态基准）**：构建连续凸线性规划（Opt-1A），内生联合寻优周期边界储电量 $E_0 = E_{144}$，实现零弃电与零同时充放；
2. **问题 2（日前分位数安全裕度规划）**：在 2025-01 窗口锁定因果冠军路线 A（异方差动态分位数 LP），以 Lag-7 同星期负荷基线（1 月 $R^2 = 0.9848$）叠加近 28 日滚动残差分位数缓冲及晚峰前动态 SOC 安全底线，对冲 5 倍紧急风险；
3. **问题 3（缩减时域 Quantile-MPC）**：耦合附件 3 在 {00:00, 06:00, 12:00, 18:00} 发布的未来 24 h 整点预报与次日晨间 12 h（72 步）前瞻尾窗，构建无重复计费的分段线性凸追索模型；
4. **问题 4（源荷价耦合与波动电价调控）**：识别实时电价与去周期净负荷的强正相关（评估期日均相关性 $r = 0.9036$，10 min 时点相关性 $r = 0.6726$）及正午“鸭子曲线”深谷（12:40 均价低至 0.398 元/kWh），设计“星期基线 + 岭回归净负荷耦合 + 日内 AR(1) 残差滤波”因果电价预测器，并驱动日前（P4-2）与滚动（P4-3）双充双放套利。

![System Architecture](paper/figures/system_architecture.png)

---

## 2. 核心理论与算法亮点 / Key Theoretical & Algorithmic Highlights

1. **双向损耗储能无整数互补松弛的 KKT 对偶严格证明**
   在允许柔性弃电（ $w_t \ge 0$）的非严格供电平衡下，基于拉格朗日函数、KKT 平稳性条件与互补松弛条件证明：只要购电电价 $c_t > 0$ 或往返效率 $\eta_c \eta_d = 0.81 < 1$，最优解对偶乘子严格满足 $\lambda_t^{\mathrm{bal}} \ge c_t > 0$，从而必然排除同时充放电（ $u_{c,t} u_{d,t} = 0$）。无需引入 0-1 整数变量即可保证物理唯一性，纯连续稀疏 LP 经 HiGHS 求解单日仅需 **11.9 ms**（问题 2）与 **113.5 ms**（问题 3）。

2. **非对称报童临界分位数与多期积分偏差（MPIB）对冲机理**
   考虑储能往返效率 $\eta^2 = 0.81$ 的跨期回收价值，推导出问题 2 日前单阶段理论临界分位数 $\alpha_{\mathrm{P2}}^{\ast} = (5-1)/[(5-1)+(1-\eta^2)]$（约 **95.47%**，无储能情形为 **80.00%**）；而在问题 3 日内 1.5× 追索与 0.5× 违约的精确对称成本结构下，日前临界分位数 $\alpha_{\mathrm{P3}}^{\ast}$ 收敛至 **50.00%** 中位数。针对多步前瞻规划中上分位点逐期累加引起的“一阶过备电偏差”与“二阶反射壁路径触底偏差”，提出**时点分档阻尼系数 + 光伏主导时段折扣 + 晚峰前（17:30）动态 SOC 蓄水底线**的三重校正机制。

3. **缩减时域 Quantile-MPC 与截断记忆仿射决策规则（LDR）对比**
   在 1 月严格因果验证集（2025-01-08 至 2025-01-31，24 天）上将路线 A 与全仿射 LDR（3 h / 6 h 截断记忆）及购电仿射混合 LDR 横向对标：Quantile-MPC 总费用为 **1,231,749.30 元**（Oracle 遗憾率 **5.84%**，开环 SOC 合规率 **100.00%**，日均求解 **36.8 ms**）；而全仿射 LDR（ $L_{\mathrm{mem}} = 6$ h）费用高出 **+63,486.56 元**（Regret **11.29%**），开环 SOC 合规率仅 **92.53%**，日均求解耗时 **4,634.1 ms**（慢约 **126×**）。

4. **合作博弈论 Shapley 值精确归因与额外预测时刻价值量化**
   针对 {06:00, 12:00, 18:00} 全部 $2^3 = 8$ 种组合（M0–M7）在 334 天评估期计算精确 Shapley 值：三时刻联盟较纯日前基准（M0，14,381,453.43 元）总净省 **834,521.66 元**（**5.80%**），削减紧急购电 **163,515.68 kWh**。其中 18:00 节点 Shapley 贡献高达 **766,907.40 元**（占总降本的 **91.90%**、紧急电量降幅的 **98.66%**），12:00 贡献 **136,511.36 元**（**16.36%**），06:00 为 **-68,897.10 元**（**-8.26%**），三者超模协同溢价达 **+1,001,570.54 元**（**120.02%**）。此外，增设 09:00/15:00 纯实测状态闭环重优化（M8a）无需新增气象预报即可额外降本 **164,067.13 元**（捕获完美光伏预报上界 M8c **213,540.10 元** 的 **76.8%**）。

5. **源荷价正相关广义报童偏移、均值-CVaR 对标与双目标退化 Pareto 前沿**
   推导出 $\mathrm{Cov}(c_t, \xi_t) > 0$ 条件下的广义报童临界分位数 $\alpha_{\mathrm{P4}}^{\ast}(\rho)$：在 334 天评估期实测归一化抬升比 $\rho_{\mathrm{norm}} = 1.1019$（高净负荷尾段 1.1283）下，临界分位数由 95.47% 上移至 **95.87%**（实际紧急时刻 $\rho_{\mathrm{emg}} = 1.4258$ 对应 **96.78%**）；电价均值与 $\mathrm{CVaR}_{0.90}$ 扩展实验证实因果净负荷耦合点预测在期望成本与日 $\mathrm{CVaR}_{0.90}$ 上同时占优。在问题 3 引入等效电池循环退化单价 $c_{\mathrm{deg}} \in [0, 0.20]$ 元/kWh 扫描双目标 Pareto 前沿，精准识别出**黄金拐点** $c_{\mathrm{deg}} \in [0.08, 0.12]$ 元/kWh：在 $c_{\mathrm{deg}} = 0.12$ 处日均等效循环次数下降 **8.31%**（1.835 → 1.682 次/天，吞吐量从 11,831.54 MWh 降至 10,847.82 MWh），电网实际纯购电费反而微降 **19,410.79 元**（紧急电量降至 92,821.72 kWh），同时保持 **99.7%** 的双循环覆盖率。

---

## 3. 核心定量结果总览 / Main Quantitative Results

### 3.1 2025.2.1–12.31（334 天正式评估期）及问题 1 全周期总览

| 问题情景 | 计划/执行购电量 (kWh) | 紧急购电量 (kWh) | 紧急购电费 (元) | 实际总购电费 (元) | 全知 Oracle 下界 (元) | Oracle Regret | 日均等效循环 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **问题 1**（典型日 Opt-1A， $E_0 = E_{144} = 8{,}550$ kWh） | 59,482.70 | — | — | **35,118.60** | 35,118.60 | 0.00% | — |
| **问题 2**（固定分时 + 日前计划，v2） | 20,637,655.18 / 20,637,655.18 | 307,356.04 (438 次) | 1,902,265.53 | **14,571,055.06** | 12,228,080.52 | 19.16% | 1.77 |
| **问题 3**（固定分时 + 4 时刻滚动，v2） | 20,328,670.05 / 20,545,159.54 | 110,477.82 (526 次) | 604,176.87 | **13,546,931.77** | 12,228,394.52 | 10.78% | 1.83 |
| **问题 4-2**（波动电价 + 日前计划，v2） | 20,681,504.90 / 20,681,504.90 | 305,016.21 (488 次) | 1,949,712.57 | **15,234,996.42** | 12,780,027.91 | 19.21% | 1.76 |
| **问题 4-3**（波动电价 + 4 时刻滚动，v2） | 20,328,005.03 / 20,527,687.96 | 132,847.44 (602 次) | 729,105.58 | **14,301,451.68** | 12,780,247.82 | 11.90% | 1.82 |

- **日内滚动追索核心收益**：固定分时情景下（问题 3 vs 问题 2），4 时刻滚动调控净节省 **1,024,123.28 元**（**-7.03%**），紧急购电量锐减 **64.06%**；实时波动电价情景下（问题 4-3 vs 问题 4-2），日内滚动调控净节省 **933,544.74 元**（**-6.13%**）。
- **v1 → v2 策略全局帕累托占优**：四大情景全年总费用从 **58,037,096.58 元** 降至 **57,654,434.93 元**（累计净省 **382,661.65 元 / -0.66%**），总紧急购电费削减 **569,942.38 元**（**-9.90%**），总紧急购电量下降 **10.39%**（问题 2/3/4-2/4-3 总费分别降低 **0.42% / 0.92% / 0.38% / 0.94%**，紧急费分别降低 **4.75% / 23.07% / 4.45% / 21.79%**）。
- **1 月冷启动离线赛马（2025-01-08–01-31，24 天）**：在问题 2/3 离线三流派对比中，路线 A（**1,271,401.17 元** / **1,231,749.30 元**，Regret **9.25%** / **5.84%**）全面优于历史联合轨迹 SAA-CVaR 路线 B（**1,316,691.01 元** / **1,308,023.03 元**）及滚动盒子鲁棒路线 C（**1,308,418.79 元** / **1,290,044.92 元**）。
- **反事实因果与物理审计验证**：反事实未来扰动测试全路线最大偏差严格为 **0.0 kWh**；独立审计脚本 [src/audit.py](src/audit.py) 对全部 5 份 `.xlsx`（`result1.xlsx` 500 项、`result2.xlsx` 10,860 项、`result3.xlsx` 11,934 项、`result4-2.xlsx` 11,253 项、`result4-3.xlsx` 12,549 项）累计通过 **47,096 项**物理守恒、SOC 边界、模板一致性及分段计费逐格核验（**0 Error, 0 Warning**）。

### 3.2 关键可视化成果 / Key Visualizations

| 全年累计购电费与紧急购电演进（334 天） | v1 → v2 策略帕累托升级与冬至晚峰对比 |
| :---: | :---: |
| ![Cumulative Cost Evolution](paper/figures/fig7_cumulative_cost_evolution.png) | ![v1 vs v2 Comparison](paper/figures/fig12_v1_v2_comparison.png) |
| **合作博弈 Shapley 值归因与 LDR 对标** | **电池循环退化与购电经济性 Pareto 前沿** |
| ![Shapley Attribution and LDR Benchmark](paper/figures/fig10_shapley_and_ldr.png) | ![Degradation Pareto Frontier](paper/figures/fig9_pareto_degradation.png) |

---

## 4. 项目目录结构 / Repository Structure

```text
.
├── 附件/                         # 原始竞赛数据集与附件 5 官方 .xlsx 模板（严格只读）
├── C题.pdf / problem.md          # 赛题原文与规范化的数学约束梳理
├── AGENTS.md                     # 物理边界、防未来泄露、单源真相与交付工程规范
├── data_processed/               # 清洗对齐后的 10 min CSV、模板元数据及调度轨迹 .npz 缓存
├── src/                          # 模块化求解、审计、扩展实验与单源制表/绘图源码（13 个脚本）
│   ├── preprocess.py             # 附件 1–4 清洗、10 min 栅格对齐、附件 3 分段插值与模板解析
│   ├── eda_stats.py              # 因果周期/相关性/误差塌缩诊断与 paper/eda_metrics.tex 生成
│   ├── benchmark_jan.py          # 1 月（1.8–1.31）三流派赛马与反事实零未来泄露单测
│   ├── microgrid_core.py         # 因果预测引擎、HiGHS 稀疏 LP 求解器、物理仿真与模板导出
│   ├── problem1_lp.py            # 问题 1 确定性稳态周期凸 LP 求解（Opt-1A vs Opt-1B）
│   ├── problem2_saa.py           # 问题 2 日前分位数安全裕度 LP 求解（生成 result2.xlsx）
│   ├── problem3_mpc.py           # 问题 3 缩减时域 Quantile-MPC 及 M0–M8c 全年消融实验
│   ├── problem4_price.py         # 问题 4 净负荷耦合电价预测与 P4-2/P4-3 求解
│   ├── run_sensitivity.py        # 334 天安全分位数与滑动窗口全局灵敏度扫描
│   ├── audit.py                  # 零求解器依赖的 47,096 项独立物理/计费逐格审计脚本
│   ├── build_tables.py           # 单源自动生成 19 张基础 LaTeX 表片段与 paper/metrics.tex
│   ├── plot_figures.py           # 渲染 10 幅 300 DPI 基础科研图件（含 v1→v2 对比图，PNG + PDF）
│   └── optimization_extensions.py# LDR 对标、Shapley 归因、电价 Mean-CVaR 与退化 Pareto 扫描（支持 --from-json 轻量重绘 3 幅扩展图）
├── results/                      # 5 份过审 .xlsx、metrics.json、audit_report.json 与扩展实验缓存
├── paper/                        # 51 页 XeLaTeX 课程结课论文（独立封面/双页摘要/单页目录/四问三级小结/结论与展望/DOI 参考文献/附录 A-B/独立声明页；19 张基础表 + 3 张扩展表、13 幅图件）
└── submission/                   # 最终干净交付包（paper.pdf + 5 份 .xlsx + 可一键复现的 code/）
```

---

## 5. 环境依赖与一键复现流程 / Quickstart & Reproducibility

### 5.1 环境准备（Conda + TeX Live）

核心依赖见 [submission/code/requirements.txt](submission/code/requirements.txt)（`numpy==2.4.6`、`pandas==3.1.2`、`scipy==1.17.1`、`openpyxl==3.1.5`、`matplotlib==3.11.2`；PDF 编译需配备 `xelatex` 与 `latexmk`）：

```powershell
conda create -n cumcm2026 python=3.11 -y
conda activate cumcm2026
pip install -r submission/code/requirements.txt
```

### 5.2 一键端到端复现（推荐）

在仓库根目录激活 `cumcm2026` 环境后，运行 [submission/code/run_all.py](submission/code/run_all.py) 即可按严格因果依赖顺序完成全部数据预处理、求解、审计、制表绘图与论文编译：

```powershell
python -B submission/code/run_all.py --with-pdf
```

*(若需快速校验核心 5 份 `.xlsx` 与独立物理审计，可附加 `--skip-sensitivity` 并省略 `--with-pdf`。)*

### 5.3 分步手动运行（完整流水线）

```powershell
# 1. 原始数据只读清洗与 10 min 栅格对齐
python -B src/preprocess.py

# 2. 1 月冷启动三流派赛马与零泄露反事实单测
python -B src/benchmark_jan.py

# 3. 问题 1–4 主求解（生成 results/result*.xlsx 与 results/metrics.json）
python -B src/problem1_lp.py
python -B src/problem2_saa.py
python -B src/problem3_mpc.py
python -B src/problem4_price.py

# 4. 数据机制诊断统计与 334 天全局灵敏度扫描
python -B src/eda_stats.py
python -B src/run_sensitivity.py

# 5. 独立物理守恒与分段计费逐格审计（预期：47,096 passed, 0 errors, 0 warnings）
python -B src/audit.py

# 6. 单源自动制表、基础绘图、理论扩展实验与 51 页 XeLaTeX 论文编译
python -B src/build_tables.py
python -B src/plot_figures.py
python -B src/optimization_extensions.py
latexmk -xelatex -interaction=nonstopmode -cd paper/main.tex
```

*(仅需调整扩展图视觉排版时，可运行 `python -B src/optimization_extensions.py --from-json` 从缓存 JSON 无损重绘。)*

---

## 6. 开源与学术声明 / Academic Integrity & License

- **原始数据只读与零泄露承诺**：仓库内 `附件/` 目录与 `C题.pdf` 保持原始只读状态不被修改；所有预测模型、分位数标定、回归系数与残差滑窗均经严格因果时间戳隔离，确保在任意决策时刻 $(d, h)$ 绝不读取任何未来载荷、光伏或电价信息（反事实扰动测试误差为 0.0 kWh）。
- **单源真相与结果核验**：论文 [paper/main.tex](paper/main.tex) 中的核心数值均由 [src/eda_stats.py](src/eda_stats.py)、[src/build_tables.py](src/build_tables.py) 与 [src/optimization_extensions.py](src/optimization_extensions.py) 自动导出为宏与表格片段，并与 [src/audit.py](src/audit.py) 的独立复算结果严格一致。
- **学术用途说明**：本项目为《最优化原理与方法》课程结课研究与数学建模算法实现归档，代码与文档可供学术交流与方法复现参考；如需引用相关模型设计或实验结论，请遵循学术规范标明出处。
