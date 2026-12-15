# Progress Log

## Session: 2026-12-14 (Setup & Preprocessing)
- **Actions**:
  - 初始化 `task_plan.md`、`findings.md`、`progress.md`，创建 `data_processed/`、`src/`、`results/figures/`、`paper/tables/`、`submission/code/`。
  - 使用 `cumcm2026` 环境 `pymupdf` 提取 `C题.pdf` 至 `problem.md`。
  - 编写并运行 `src/preprocess.py`，完成 `附件1-4` 清洗、10 分钟插值、窗口切分、残差与电价统计及 `附件5` 模板元数据解析。
- **Verification**:
  - `"D:\Anoconda3\envs\cumcm2026\python.exe" src/preprocess.py` 退出码 0，生成 `data_processed/` 下 9 个文件与 `results/eda_report.md`。

## Session: 2026-12-14 (January Benchmark & Ablation)
- **Actions**:
  - 编写并运行 `src/benchmark_jan.py`，完成 1 月验证集（`1.8–1.31` 24 天逐日扩展窗口滚动前向赛马）全部 3 流派（A/B/C 共 12 组策略）、问题 1（1A vs 1B）对照及问题 3 预报时刻消融实验。
  - 修复首轮测试三处失真（B 组 CVaR 过度风险放大、C 组 DRO 质量重叠及 P3-A 日内分位数跳变），重跑输出 `results/jan_benchmark.md` 与 `results/jan_benchmark.json`。
- **Verification**:
  - 反事实未来扰动不变性单测全路线通过（`max_abs_diff = 0.0e+00 kWh`）。
  - 路线 A 在 P2、P3、P4-2、P4-3 均获得最低 24 天实际总购电费与最低 Oracle 遗憾率（`9.30% / 5.92% / 10.24% / 6.12%`）。

## Session: 2026-12-14 (Full-Year Solvers, Sensitivity, Audit, Paper & Submission)
- **Actions**:
  - 实现并运行 `src/problem1_lp.py`、`src/problem2_saa.py`、`src/problem3_mpc.py`、`src/problem4_price.py`、`src/eda_stats.py` 与 `src/run_sensitivity.py`，产出全部 5 份 `.xlsx` 与 `results/metrics.json`。
  - 完善单源真相制表脚本 `src/build_tables.py`（补全 5 项衍生宏并调整表列距）、科研绘图脚本 `src/plot_figures.py`（修复图 5 `晚高峰尖峰` 标注遮挡并清理非匿名注释）及 `paper/main.tex`（修复命题环境、反引号转义、双行标题、长公式折行与 `代码清单` 名称）。
  - 运行 `latexmk -xelatex -interaction=nonstopmode -cd paper/main.tex` 编译生成 31 页 `paper/main.pdf`，逐页视觉检查全部 31 页排版及 `main.log`（0 错误、0 Overfull、0 警告）。
  - 整理 `submission/` 交付目录：复制 `paper.pdf`、5 份 `.xlsx`、干净的 `submission/code/`（12 个源码文件、`paper/` 源文件、`requirements.txt`、`run_all.py`、`README.md`）。
- **Verification**:
  - `& "D:\Anoconda3\envs\cumcm2026\python.exe" -B src/audit.py` 与 `src/audit.py --target-dir submission` 均以退出码 0 通过全部 `48,686` 项检查（`0` 错误、`0` 警告）。
  - 在独立临时空目录执行 `run_all.py --with-pdf` 端到端全流程复现测试（含 11 个 Python 脚本 + `latexmk` 编译 31 页 PDF），耗时 `1043.14 s` 完整通过，退出码 0；已清理临时测试目录，无残留垃圾文件。
