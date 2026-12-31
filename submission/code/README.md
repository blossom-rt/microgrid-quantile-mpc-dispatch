# 2026 CUMCM C 题完整复现说明

本目录包含问题 1–4 的全部建模求解、因果检验、独立审计、LaTeX 制表、科研绘图源码与论文排版源文件，采用严格“单源真相（Single Source of Truth）”流水线，支持在干净环境下端到端一键复现 `result1.xlsx`–`result4-3.xlsx` 与 `paper.pdf`。

## 1. 目录结构

```text
submission/code/
├── README.md                 # 本复现指南
├── requirements.txt          # Python 精确依赖版本
├── run_all.py                # 一键端到端流水线脚本
├── src/                      # 核心算法、扩展分析与审计源码（共 13 个模块）
│   ├── preprocess.py         # 附件 1–4 清洗、10min 栅格对齐、附件 3 插值、附件 5 模板解析
│   ├── eda_stats.py          # 因果机制统计诊断与 paper/eda_metrics.tex 生成
│   ├── benchmark_jan.py      # 1 月冷启动（1.8–1.31）三流派赛马与零泄露反事实单测
│   ├── microgrid_core.py     # 因果预测引擎、HiGHS 凸 LP 求解器、物理仿真与模板导出器
│   ├── problem1_lp.py        # 问题 1 确定性周期稳态 LP 求解（生成 result1.xlsx）
│   ├── problem2_saa.py       # 问题 2 日前分位数安全裕度 LP 求解（生成 result2.xlsx）
│   ├── problem3_mpc.py       # 问题 3 缩减时域 MPC 求解及 M0–M8c 消融（生成 result3.xlsx）
│   ├── problem4_price.py     # 问题 4 实时波动电价耦合求解（生成 result4-2.xlsx 与 result4-3.xlsx）
│   ├── run_sensitivity.py    # 334 天全局双参数灵敏度扫描（生成 results/sensitivity_cache.json）
│   ├── audit.py              # 独立物理守恒、储能边界与分段计费逐格审计脚本（47,096 项检验）
│   ├── build_tables.py       # 自动生成基础结果 LaTeX 表格片段与 paper/metrics.tex
│   ├── plot_figures.py       # 生成 10 幅 300 DPI 基础科研图表（PDF + PNG）
│   └── optimization_extensions.py # LDR 对标、Shapley 归因、电价 CVaR 与退化 Pareto 前沿（生成 3 张扩展表、3 幅扩展图与 ext_metrics.tex）
└── paper/                    # 论文 LaTeX 源文件（不含编译中间产物）
    ├── main.tex              # 论文主文档（《最优化原理与方法》课程结课论文版）
    ├── cumcmthesis.cls       # 论文排版基础类
    ├── cumcm2026.sty         # 自定义宏包与代码/表格样式
    ├── metrics.tex           # 自动化数值宏（由 build_tables.py 生成）
    ├── eda_metrics.tex       # 探索性分析统计宏（由 eda_stats.py 生成）
    ├── ext_metrics.tex       # 扩展实验数值宏（由 optimization_extensions.py 生成）
    ├── tables/               # 自动生成的表格 .tex 片段（连同正文符号表共 19 张基础表 + 3 张扩展表）
    └── figures/              # 自动生成的 13 幅科研图件（PNG/PDF）
```

## 2. 运行环境准备

建议使用 Conda 环境 `cumcm2026`（Python 3.11+）与 TeX Live 2025（含 `xelatex` 与 `latexmk`）：

```powershell
conda create -n cumcm2026 python=3.11 -y
conda activate cumcm2026
pip install -r requirements.txt
```

激活 `cumcm2026` 环境后即可直接调用 `python` 执行下述命令。

## 3. 一键复现流程

### 方式 A：在项目根目录（已包含只读 `附件/` 与 `src/`）运行
```powershell
python -B submission/code/run_all.py --with-pdf
```

### 方式 B：在全新隔离空目录中从零复现
1. 创建工作目录（如 `repro_run/`），将本目录下的 `src/`、`paper/`、`run_all.py` 以及竞赛原始只读目录 `附件/`（含 `附件1.xlsx`–`附件4.xlsx` 与 `附件5/`）放入 `repro_run/`。
2. 在 `repro_run/` 下执行一键全流程（含求解、灵敏度扫描、独立审计、制表绘图与 PDF 编译）：
```powershell
python -B run_all.py --with-pdf
```
（若仅需验证核心 5 份 `.xlsx` 与审计，可附加 `--skip-sensitivity` 并省略 `--with-pdf`。）

## 4. 分步运行命令

如需逐模块运行，请在工作目录根目录依次执行：

```powershell
python -B src/preprocess.py
python -B src/benchmark_jan.py
python -B src/problem1_lp.py
python -B src/problem2_saa.py
python -B src/problem3_mpc.py
python -B src/problem4_price.py
python -B src/eda_stats.py
python -B src/run_sensitivity.py
python -B src/audit.py
python -B src/build_tables.py
python -B src/plot_figures.py
python -B src/optimization_extensions.py
latexmk -xelatex -interaction=nonstopmode -cd paper/main.tex
```

## 5. 预期验收标准

1. `src/audit.py` 输出 `total_checks_passed=47096, total_errors=0, total_warnings=0`，且 `results/result1.xlsx`–`result4-3.xlsx` 与模板格式、物理守恒及 `results/metrics.json` 完全一致（最大浮点偏差 $< 10^{-8}$）。
2. `latexmk -xelatex -interaction=nonstopmode -cd paper/main.tex` 返回退出码 `0`，生成 51 页完整论文 `paper/main.pdf`，且 `paper/main.log` 无错误、无缺失字符、零 Overfull 表格与公式溢出。
