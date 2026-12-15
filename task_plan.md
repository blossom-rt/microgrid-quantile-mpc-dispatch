# Task Plan: 2026 CUMCM C 题 — 微网与外部电网电力调控策略

## Goal
完成 2026 年全国大学生数学建模竞赛 C 题（问题 1–4）的数学建模、严格防泄露求解、5 份模板 `.xlsx` 生成与独立审计、`paper/main.tex` 编译及 `submission/` 完整交付。

## Next Step
全部交付标准与复现验证均已完成，无待办阻塞项。

## Current Phase
Complete (All Phases 1–5 Finished)

## Phases

### Phase 1: Requirements & Discovery
- [x] 阅读 `AGENTS.md` 与 `C题.pdf`（无损提取为 `problem.md`）
- [x] 核对物理硬约束（10 分钟步长 $\Delta t = 1/6\text{ h}$、储能容量 $[1200, 10800]\text{ kWh}$、充放电功率 $\le 5000\text{ kW}$、效率 $90\%$、单向购电与弃电松弛、5 倍紧急购电、问题 3 违约/超额计费口径、严防未来信息泄露）
- [x] 探查 `附件1-4` 及 `附件5/` 下 5 个模板结构
- **Status:** complete

### Phase 2: Data Preprocessing & Overall Route Planning
- [x] 创建 `data_processed/`、`src/`、`results/figures/`、`paper/tables/`、`submission/code/` 目录
- [x] 运行 `src/preprocess.py` 生成清洗数据、`data_processed/templates_meta.json` 与 `results/eda_report.md`
- [x] 开展深度数据特征诊断，设计问题 1–4 多流派候选算法方案、严格因果边界与 1 月验证集赛马实验（已保存至 Plan Artifact 并同步至 `findings.md`）
- [x] 用户审阅并批准参赛路线及边界口径
- **Status:** complete

### Phase 3: Modeling & Solver Implementation (Problems 1–4)
- [x] 编写并运行 1 月历史验证集赛马脚本 `src/benchmark_jan.py`（通过 `0.0e+00` 反事实零泄露单测，生成 `results/jan_benchmark.md` 与 `results/jan_benchmark.json`）
- [x] 执行问题 1–4 全年求解（`src/problem1_lp.py`、`src/problem2_saa.py`、`src/problem3_mpc.py`、`src/problem4_price.py`）并生成 `result1.xlsx`、`result2.xlsx`、`result3.xlsx`、`result4-2.xlsx`、`result4-3.xlsx` 与 `results/metrics.json`；完成 `src/eda_stats.py` 与 `src/run_sensitivity.py`
- **Status:** complete

### Phase 4: Audit, Figures & LaTeX Paper Compilation
- [x] 编写并运行独立审计脚本 `src/audit.py`，对全部 5 份 `.xlsx` 与 `results/metrics.json` 进行物理约束、计费口径与模板一致性验收（`48,686` 项检查，`0` 错误，`0` 警告）
- [x] 运行 `src/build_tables.py` 自动生成 `paper/tables/*.tex`（17 份）与 `paper/metrics.tex`（单源真相，禁止手写结果数字）
- [x] 生成 6 幅 300 DPI 科研图表至 `results/figures/` 与 `paper/figures/`，并执行 `latexmk -xelatex -cd paper/main.tex` 编译生成 31 页完整论文 `paper/main.pdf`（0 错误、0 Overfull、0 警告）
- **Status:** complete

### Phase 5: Delivery & Reproducibility Verification
- [x] 整理 `submission/`（仅含 `paper.pdf`、5 份 `.xlsx`、干净的 `code/` 目录含 `README.md`、`requirements.txt`、`run_all.py`、`src/*.py` 与 `paper/` 源文件，无临时垃圾文件与 `__pycache__`）
- [x] 对 `submission/` 下 5 份 `.xlsx` 运行 `src/audit.py --target-dir submission`（`48,686` 项检查全通过，0 错误）
- [x] 在全新隔离目录从零运行 `run_all.py --with-pdf`，端到端复现全部中间数据、`.xlsx`、审计、`tables/*.tex`、图件及 31 页 `paper/main.pdf`（退出码 0）
- **Status:** complete

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| 电力平衡采用 $\ge$ 不等式（允许弃电） | 遵循 `AGENTS.md` 硬约束，防止光伏过剩且储能满容时无解 |
| 2025.1.1–1.31 仅作冷启动/训练，2025.2.1–12.31 作填报评估 | 严格匹配 `附件5` 模板范围并防止未来信息泄露 |
| 严格通过 `src/audit.py` + `src/build_tables.py` 连接求解与论文 | 保证数值零幻觉与单源真相 |
| `submission/code/` 保留 `src/*.py` + `paper/` + `run_all.py` | 与论文附录 B 模块名完全对应，并支持一键从零独立复现 |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| `paper/main.tex` 初次编译出现未定义 `proposition`、Markdown 反引号及少数表格/公式溢出 | 补全定理环境与双行标题、`build_tables.py` 自动加 `\resizebox{\textwidth}{!}` 与宏定义、长公式折行及 `\nolinkurl` 断行，最终 0 错误 0 Overfull |
| `fig2_soc_dual_cycle.png` 晚高峰标签与橙色 SOC 曲线轻微遮挡 | 在 `src/plot_figures.py` 调整注释坐标至 `(18.3, 1.62)` 并加白底边框，重绘后图面清晰无遮挡 |
