# 2026 CUMCM C 题项目交付与工程规范

## 1. 最终交付形态（严格执行）
- 论文仅需基于国赛模板（`paper/cumcmthesis.cls` 与 `cumcm2026.sty`）通过 `xelatex` 编译生成的 `submission/paper.pdf`，**无需生成 Word (.docx)**。
- 随附文件必须包含：5 个严格基于 `附件/附件5/` 模板生成的 `.xlsx` 文件（`result1.xlsx`、`result2.xlsx`、`result3.xlsx`、`result4-2.xlsx`、`result4-3.xlsx`），以及整理完毕、可一键复现的 `submission/code/`。
- 严格遵守全国大学生数学建模竞赛匿名格式规范：正文中不得出现任何个人姓名、学校、指导教师或队伍编号信息。

## 2. 数值零幻觉与单源真相（Single Source of Truth）
- 禁止在 `.tex` 文件中手写或手动修改计算结果数字。
- 流程强制为：求解脚本 → 生成 5 个 `.xlsx` 与 `results/metrics.json` → 独立脚本 `src/audit.py` 验收通过 → `src/build_tables.py` 自动生成 `paper/tables/*.tex` 与 `paper/metrics.tex` → `latexmk -xelatex -cd paper/main.tex` 编译 PDF。
- 论文中表 1、表 2、表 3（含 `2025.3.20`、`2025.6.21`、`2025.9.23`、`2025.12.21` 四个指定日期结果）与对应 `.xlsx` 文件的小数位必须完全一致。

## 3. 物理与因果硬约束
- **原始目录只读**：严禁修改、移动或直接覆盖 `附件/`（尤其是 `附件/附件5/` 下的 5 个原始模板）与 `C题.pdf`，所有生成文件统一输出到 `data_processed/`、`results/`、`paper/` 或 `submission/`。
- **时间步长与量纲**：数据时间间隔为 10 分钟（$\Delta t = 1/6\text{ h}$），功率（$\text{kW}$）转换为时段电量（$\text{kWh}$）必须乘以 $1/6$；表格中的 `0:00+1` 表示当天 `24:00`（次日凌晨 `0:00`）。
- **储能设备约束**：最大容量 $12000\text{ kWh}$，运行电量必须严格保持在 $[1200, 10800]\text{ kWh}$ 之间；最大充放电功率 $5000\text{ kW}$（单步 10 分钟最大充/放电电量不超过 $5000/6\text{ kWh}$）；充放电效率均为 $90\%$（充电入库电量 $=$ 充电端口电量 $\times 0.9$，放电出库电量 $=$ 放电端口电量 $/ 0.9$）；`2025.1.1 0:00` 初始储电量为 $6000\text{ kWh}$；问题 1 必须满足 `0:00` 与 `24:00` 储电量严格相等。
- **电力平衡与单向购电**：微网只能向外网购电（购电量 $\ge 0$，不可向外网倒卖）；每一时段微网提供的电能必须满足 $\ge$ 小区负载（当光伏与购电过剩且储能满容或受功率限制无法吸纳时允许弃电，切勿写成严格等式导致求解无解）。
- **防未来信息泄露**：问题 2–4 填报范围为 `2025.2.1–2025.12.31`（`2025.1.1–2025.1.31` 仅作为历史训练与冷启动窗口）；制定 $t$ 时刻计划或调整购电量时，严禁读取任何 $t$ 时刻之后的真实负载、光伏功率或电价（包括标准化/归一化统计量也不得跨期使用未来数据）。
- **惩罚电价与计费口径**：
  1. 紧急购电按交易时刻外网电价的 **5 倍** 计费；
  2. 问题 3 中，设计划购电量为 $p_t$、调整后购电量为 $q_t$、交易时刻电价为 $c_t$：当 $q_t < p_t$ 时，按 $c_t q_t + 0.5 c_t (p_t - q_t)$ 计费（违约部分按 50% 计费）；当 $q_t > p_t$ 时，按 $c_t p_t + 1.5 c_t (q_t - p_t)$ 计费（超出部分按 1.5 倍计费），严禁重复计费。

## 4. 任务完成定义（Definition of Done）
只有当以下 4 项全部满足时才可视为交付完成：
1. 独立审计脚本 `"D:\Anoconda3\envs\cumcm2026\python.exe" src/audit.py` 对全部 5 个 `.xlsx` 返回 0 报错；
2. `latexmk -xelatex -cd paper/main.tex` 编译返回 0 Error 且无严重 Overfull 表格溢出；
3. `submission/` 目录下仅包含 1 份 `paper.pdf` + 5 份 `.xlsx` + 干净的 `code/` 文件夹，无临时垃圾文件；
4. 所有代码在干净虚拟环境下可按 `submission/code/README.md` 完整复现。

## 5. Python 运行环境（严格执行）
- 本项目使用独立的 Conda 环境 `cumcm2026`，**禁止使用系统默认 Python 或 base 环境，禁止再创建 `.venv`**。
- 解释器绝对路径：`"D:\Anoconda3\envs\cumcm2026\python.exe"`（若实际路径拼写有差异，以 `python -c "import sys; print(sys.executable)"` 实测为准）。
- 所有运行脚本或安装依赖的终端命令，必须直接调用该解释器绝对路径（例如 `"D:\Anoconda3\envs\cumcm2026\python.exe" src/preprocess.py`），或使用 `conda run -n cumcm2026 --no-capture-output python <脚本>`。

## 6. 论文排版、文献核验与轻量刷新规范
- **时间表述与坐标轴风格**：全系统时间序列与图表默认采用标准当地时钟，自然日以 `0:00` 至 `24:00` 为界；论文正文、假设、图注及绘图脚本坐标轴中不得加入多余时区强调词（如“北京时间”“东八区”“UTC+8”“夏令时”）。
- **参考文献与超链接规范**：
  1. 参考文献须逐条核验真实存在性与准确出版年份、篇名及卷期页码，严禁在条目末尾附加非标准括号说明；
  2. 英文期刊条目规范补充可点击的 `\href{https://doi.org/...}{DOI: ...}`，英文混排斜体变量优先使用 `\textit{n}-Person`、`\allowbreak` 与不换行空格 `~`（如 `Volume~II`），防止断行失衡；
  3. 导言区使用学术蓝色超链接 `\hypersetup{colorlinks=true, linkcolor=blue!65!black, citecolor=blue!65!black, urlcolor=blue!70!black}`，且不得写入私有 GitHub 仓库链接。
- **图表安全刷新与交付同步**：
  1. 仅调整扩展图样式或标签时，运行 `"D:\Anoconda3\envs\cumcm2026\python.exe" src/optimization_extensions.py --from-json` 从缓存 JSON 重绘，避免无谓重算或篡改数值；
  2. 新增或删改图件后须同步更新 `paper/main.tex` 附录 B 图表计数，使用 `latexmk -xelatex -interaction=nonstopmode -cd paper/main.tex` 编译并抽检修改页 PDF 图像确认无标签重叠与 `Overfull`；
  3. 每次更新论文或绘图脚本后，必须同步更新 `submission/paper.pdf` 及 `submission/code/` 下的对应 `.tex`、`.py` 与 `paper/figures/` 图件并校验一致。

## 7. Windows 沙箱与终端执行排错经验
- **沙箱边界与最小权限重试**：
  1. 工作区外的本地工具链（TeX Live `texmf.cnf` 与 Conda 解释器 `"D:\Anoconda3\envs\cumcm2026\python.exe"`）在标准沙箱下会因路径隔离触发 `Permission denied` / `Access is denied`；应按规范先沙箱尝试，遇阻后仅对该单条外部工具命令切至非沙箱重试并保持任务摘要一致，切勿将普通文件/哈希/`git` 操作捆绑提权；
  2. 工作区内的只读 `git`、`Copy-Item`、`Get-FileHash` 等命令均可在标准沙箱运行；沙箱内 PowerShell 提示无法加载 `profile.ps1`（`UnauthorizedAccessException`）属无害警告，不影响命令执行结果。
- **PowerShell 5.1 语法、编码与引号避坑**：
  1. 严禁使用 `&&` 或 `||` 拼接命令，须用 `;` 分隔或分行书写；
  2. 使用 `Select-String` / `Get-Content` 检索或读取含中文的 UTF-8 文件（`.tex`、`README.md`）时必须显式指定 `-Encoding UTF8`，避免默认系统编码导致漏检；
  3. 避免在 PowerShell 中用 `python -c "..."` 传递含 f-string、嵌套引号或大括号的多行代码（极易被 Shell 拆词报错），应先写入临时 `.py` 文件再执行；
  4. 编写路径正则过滤时，排除 `http` 须用负向前瞻 `(?!https?://)` 而非字符类 `[^http]`（后者会误杀 `paper/` 等含 `p/t/h` 的合法路径）。
- **Windows 文件锁与增量重绘**：
  1. 批量覆盖 `paper/figures/*.pdf` 时，未被修改但遭系统索引/预览短暂锁定的文件可能触发 `OSError: [Errno 22] Invalid argument`；仅微调部分图表时，优先单独调用对应绘图函数（或扩展图使用 `--from-json`）增量重绘，避免无谓覆写未改动 PDF；
  2. 修改绘图脚本前先核对顶部导入别名（如 `matplotlib.patches as mpatches`），避免因误用未定义别名（如 `patches`）导致 `NameError`。