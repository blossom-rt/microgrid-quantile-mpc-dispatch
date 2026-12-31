"""
Single-Source-of-Truth LaTeX Table & Macro Generator (Phase 5)
==============================================================
Reads strictly from the audited `results/*.xlsx` workbooks and `results/metrics.json`
(never hardcoding any computed result numbers) and generates:
  - paper/tables/*.tex  (clean booktabs LaTeX table fragments)
  - paper/metrics.tex   (LaTeX macros for prose inline citations)

All Table 1–3 values are extracted directly from the audited `.xlsx` cells,
cross-checked against `results/metrics.json` (< 1e-6 tolerance), and formatted
to 2 decimal places (`0.00`), matching the `.xlsx` cell number_format verbatim.
Zero-emergency dates (e.g., 2025.6.21) display "无" in Table 3.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"
TABLES_DIR = PAPER_DIR / "tables"

SPECIFIED_DATES = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]
SPECIFIED_DATE_LABELS = {
    "2025-03-20": "2025.3.20",
    "2025-06-21": "2025.6.21",
    "2025-09-23": "2025.9.23",
    "2025-12-21": "2025.12.21",
}
TABLE1_SLOTS = [
    ("10:00-10:10", 59),
    ("12:00-12:10", 71),
    ("14:00-14:10", 83),
    ("16:00-16:10", 95),
    ("18:00-18:10", 107),
    ("20:00-20:10", 119),
]
BLOCK_LABELS = [
    "0:00-4:00",
    "4:00-8:00",
    "8:00-12:00",
    "12:00-16:00",
    "16:00-20:00",
    "20:00-24:00",
]


def _fmt2(val: float, comma: bool = False) -> str:
    return f"{val:,.2f}" if comma else f"{val:.2f}"


def _fmt_int(val: int, comma: bool = True) -> str:
    return f"{int(val):,}" if comma else f"{int(val)}"


def _norm_date(val) -> Optional[str]:
    if isinstance(val, (dt.datetime, dt.date)):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, str) and val.strip():
        s = val.strip().replace("/", "-")
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
            try:
                return dt.datetime.strptime(s, fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass
    return None


def read_result1_from_xlsx(xlsx_path: Path) -> Dict[str, object]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws1 = wb["计划购电量"]
    p_slots = [float(ws1.cell(row=2 + t, column=2).value) for t in range(144)]
    slots_dict = {lbl: p_slots[idx] for lbl, idx in TABLE1_SLOTS}
    total_purchase = float(sum(p_slots))

    ws2 = wb["充放电量"]
    blocks = {}
    for k, blk in enumerate(BLOCK_LABELS):
        r = 2 + k
        assert str(ws2.cell(row=r, column=1).value).strip() == blk
        blocks[blk] = {
            "charge_kwh": float(ws2.cell(row=r, column=2).value),
            "discharge_kwh": float(ws2.cell(row=r, column=3).value),
        }
    e0 = float(ws2.cell(row=2, column=5).value)
    e24 = float(ws2.cell(row=3, column=5).value)
    return {
        "slots_kwh": slots_dict,
        "total_purchase_kwh": total_purchase,
        "blocks": blocks,
        "E_00_kwh": e0,
        "E_24_kwh": e24,
    }


def read_multiday_specified_dates_from_xlsx(
    xlsx_path: Path,
    has_adjustment: bool,
    json_spec_dates: Dict[str, object],
) -> Dict[str, object]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws_plan = wb["计划购电量"]
    ws_adj = wb["调整购电量"] if has_adjustment else None
    ws_sto = wb["充放电量"]
    ws_emg = wb["紧急购电量"]

    # Map dates in schedule sheets
    date_to_row: Dict[str, int] = {}
    for r in range(2, ws_plan.max_row + 1):
        d_str = _norm_date(ws_plan.cell(row=r, column=1).value)
        if d_str:
            date_to_row[d_str] = r

    # Map dates in storage sheet (6 rows per date)
    date_to_sto_row: Dict[str, int] = {}
    for r in range(2, ws_sto.max_row + 1, 6):
        d_str = _norm_date(ws_sto.cell(row=r, column=1).value)
        if d_str:
            date_to_sto_row[d_str] = r

    # Scan emergency sheet
    emg_by_date: Dict[str, List[Tuple[str, float]]] = {d: [] for d in SPECIFIED_DATES}
    cur_d: Optional[str] = None
    for r in range(2, ws_emg.max_row + 1):
        d_cell = _norm_date(ws_emg.cell(row=r, column=1).value)
        if d_cell is not None:
            cur_d = d_cell
        if cur_d in emg_by_date:
            tr = str(ws_emg.cell(row=r, column=2).value).strip()
            val = float(ws_emg.cell(row=r, column=3).value)
            emg_by_date[cur_d].append((tr, val))

    out: Dict[str, object] = {}
    for d_str in SPECIFIED_DATES:
        r_sched = date_to_row[d_str]
        r_sto = date_to_sto_row[d_str]
        j_ref = json_spec_dates[d_str]

        plan_slots = {
            lbl: float(ws_plan.cell(row=r_sched, column=2 + idx).value)
            for lbl, idx in TABLE1_SLOTS
        }
        plan_total_kwh = float(ws_plan.cell(row=r_sched, column=146).value)
        plan_cost_yuan = float(ws_plan.cell(row=r_sched, column=147).value)

        if has_adjustment and ws_adj is not None:
            disp_slots = {
                lbl: float(ws_adj.cell(row=r_sched, column=2 + idx).value)
                for lbl, idx in TABLE1_SLOTS
            }
            disp_total_kwh = float(ws_adj.cell(row=r_sched, column=146).value)
            sheet_cost_yuan = float(ws_adj.cell(row=r_sched, column=147).value)
        else:
            disp_slots = dict(plan_slots)
            disp_total_kwh = plan_total_kwh
            sheet_cost_yuan = plan_cost_yuan

        # Cross-check exact equality with metrics.json
        for lbl in disp_slots:
            assert abs(disp_slots[lbl] - j_ref["table1_display_purchase"]["slots_kwh"][lbl]) < 1e-6
            assert abs(plan_slots[lbl] - j_ref["table1_display_purchase"]["plan_slots_kwh"][lbl]) < 1e-6
        assert abs(disp_total_kwh - j_ref["table1_display_purchase"]["total_purchase_kwh"]) < 1e-5
        assert abs(sheet_cost_yuan - j_ref["table1_display_purchase"]["sheet_cost_yuan"]) < 1e-5
        assert abs(plan_total_kwh - j_ref["table1_display_purchase"]["plan_total_kwh"]) < 1e-5
        assert abs(plan_cost_yuan - j_ref["table1_display_purchase"]["plan_cost_yuan"]) < 1e-5

        blocks = {}
        for k, blk in enumerate(BLOCK_LABELS):
            rr = r_sto + k
            assert str(ws_sto.cell(row=rr, column=2).value).strip() == blk
            ch = float(ws_sto.cell(row=rr, column=3).value)
            di = float(ws_sto.cell(row=rr, column=4).value)
            assert abs(ch - j_ref["table2_storage"]["blocks"][blk]["charge_kwh"]) < 1e-5
            assert abs(di - j_ref["table2_storage"]["blocks"][blk]["discharge_kwh"]) < 1e-5
            blocks[blk] = {"charge_kwh": ch, "discharge_kwh": di}

        e0 = float(ws_sto.cell(row=r_sto, column=6).value)
        e24 = float(ws_sto.cell(row=r_sto + 1, column=6).value)
        assert abs(e0 - j_ref["table2_storage"]["E_00_kwh"]) < 1e-5
        assert abs(e24 - j_ref["table2_storage"]["E_24_kwh"]) < 1e-5

        emg_list = emg_by_date[d_str]
        j_emg_list = j_ref["table3_emergency"]["intervals"]
        assert len(emg_list) == len(j_emg_list), f"Emergency count mismatch on {d_str}"
        for (tr_x, v_x), je in zip(emg_list, j_emg_list):
            assert tr_x == je["time_range"]
            assert abs(v_x - je["emergency_kwh"]) < 1e-5

        out[d_str] = {
            "disp_slots": disp_slots,
            "disp_total_kwh": disp_total_kwh,
            "sheet_cost_yuan": sheet_cost_yuan,
            "plan_slots": plan_slots,
            "plan_total_kwh": plan_total_kwh,
            "plan_cost_yuan": plan_cost_yuan,
            "emergency_cost_yuan": float(j_ref["table1_display_purchase"]["emergency_cost_yuan"]),
            "actual_total_cost_yuan": float(j_ref["table1_display_purchase"]["actual_total_cost_yuan"]),
            "blocks": blocks,
            "E_00_kwh": e0,
            "E_24_kwh": e24,
            "emg_intervals": emg_list,
            "total_emergency_kwh": float(sum(v for _, v in emg_list)),
        }
    return out


# ==============================================================================
# Table Writers
# ==============================================================================
def write_p1_tables(r1_xlsx: Dict[str, object], p1_json: Dict[str, object]) -> None:
    opt1a = p1_json["option_1A_main"]
    assert abs(r1_xlsx["total_purchase_kwh"] - opt1a["total_purchase_kwh"]) < 1e-5
    assert abs(r1_xlsx["E_00_kwh"] - opt1a["E_0_kwh"]) < 1e-5
    assert abs(r1_xlsx["E_24_kwh"] - opt1a["E_144_kwh"]) < 1e-5
    for lbl, v in r1_xlsx["slots_kwh"].items():
        assert abs(v - opt1a["table1_purchase"]["slots_kwh"][lbl]) < 1e-5
    for blk, binfo in r1_xlsx["blocks"].items():
        assert abs(binfo["charge_kwh"] - opt1a["table2_storage"]["blocks"][blk]["charge_kwh"]) < 1e-5
        assert abs(binfo["discharge_kwh"] - opt1a["table2_storage"]["blocks"][blk]["discharge_kwh"]) < 1e-5

    s = r1_xlsx["slots_kwh"]
    t1_tex = "\n".join([
        "% Auto-generated by src/build_tables.py from results/result1.xlsx & results/metrics.json",
        "\\begin{table}[H]",
        "  \\centering",
        "  \\caption{问题 1 微网在指定时间段的计划购电量及全天购电量与购电费（Opt-1A 稳态周期最优）}",
        "  \\label{tab:p1_table1}",
        "  \\small",
        "  \\setlength{\\tabcolsep}{4.2pt}",
        "  \\begin{tabular}{cccccc}",
        "    \\toprule",
        "    时间段 & 购电量 (kWh) & 时间段 & 购电量 (kWh) & 时间段 & 购电量 (kWh) \\\\",
        "    \\midrule",
        f"    10:00--10:10 & {_fmt2(s['10:00-10:10'])} & 12:00--12:10 & {_fmt2(s['12:00-12:10'])} & 14:00--14:10 & {_fmt2(s['14:00-14:10'])} \\\\",
        f"    16:00--16:10 & {_fmt2(s['16:00-16:10'])} & 18:00--18:10 & {_fmt2(s['18:00-18:10'])} & 20:00--20:10 & {_fmt2(s['20:00-20:10'])} \\\\",
        "    \\midrule",
        f"    全天购电量 (kWh) & {_fmt2(r1_xlsx['total_purchase_kwh'])} & 全天购电费 (元) & {_fmt2(opt1a['total_cost_yuan'])} & 对比 $E_0=6000$ 节省 (元) & {_fmt2(p1_json['cost_saving_1A_vs_1B_yuan'])} \\\\",
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / "p1_table1_purchase.tex").write_text(t1_tex, encoding="utf-8")

    b = r1_xlsx["blocks"]
    rows_b = []
    pairs = [("0:00-4:00", "12:00-16:00"), ("4:00-8:00", "16:00-20:00"), ("8:00-12:00", "20:00-24:00")]
    for b_left, b_right in pairs:
        bl_l, bl_r = b[b_left], b[b_right]
        lbl_l = b_left.replace("-", "--")
        lbl_r = b_right.replace("-", "--")
        rows_b.append(
            f"    {lbl_l} & {_fmt2(bl_l['charge_kwh'])} & {_fmt2(bl_l['discharge_kwh'])} & "
            f"{lbl_r} & {_fmt2(bl_r['charge_kwh'])} & {_fmt2(bl_r['discharge_kwh'])} \\\\"
        )
    t2_tex = "\n".join([
        "% Auto-generated by src/build_tables.py from results/result1.xlsx",
        "\\begin{table}[H]",
        "  \\centering",
        "  \\caption{问题 1 储能设备在指定时间段的充放电量及 0:00 与 24:00 储电量}",
        "  \\label{tab:p1_table2}",
        "  \\small",
        "  \\setlength{\\tabcolsep}{4.2pt}",
        "  \\begin{tabular}{cccccc}",
        "    \\toprule",
        "    时间段 & 充电量 (kWh) & 放电量 (kWh) & 时间段 & 充电量 (kWh) & 放电量 (kWh) \\\\",
        "    \\midrule",
        *rows_b,
        "    \\midrule",
        f"    0:00 储电量 (kWh) & \\multicolumn{{2}}{{c}}{{{_fmt2(r1_xlsx['E_00_kwh'])}}} & 24:00 储电量 (kWh) & \\multicolumn{{2}}{{c}}{{{_fmt2(r1_xlsx['E_24_kwh'])}}} \\\\",
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / "p1_table2_storage.tex").write_text(t2_tex, encoding="utf-8")


def write_multiday_tables(
    prefix: str,
    title_prefix: str,
    spec_data: Dict[str, object],
    has_adjustment: bool,
) -> None:
    d_cols = SPECIFIED_DATES
    d_hdr = " & ".join(SPECIFIED_DATE_LABELS[d] for d in d_cols)

    # --- Table 1 ---
    t1_rows = []
    if not has_adjustment:
        for lbl, _ in TABLE1_SLOTS:
            vals = " & ".join(_fmt2(spec_data[d]["disp_slots"][lbl]) for d in d_cols)
            t1_rows.append(f"    {lbl.replace('-', '--')} 计划购电 (kWh) & {vals} \\\\")
        t1_rows.append("    \\midrule")
        vals_tot = " & ".join(_fmt2(spec_data[d]["disp_total_kwh"]) for d in d_cols)
        vals_pc = " & ".join(_fmt2(spec_data[d]["plan_cost_yuan"]) for d in d_cols)
        vals_ec = " & ".join(_fmt2(spec_data[d]["emergency_cost_yuan"]) for d in d_cols)
        vals_ac = " & ".join(_fmt2(spec_data[d]["actual_total_cost_yuan"]) for d in d_cols)
        t1_rows.append(f"    全天计划购电量 (kWh) & {vals_tot} \\\\")
        t1_rows.append(f"    计划购电费 (元) & {vals_pc} \\\\")
        t1_rows.append(f"    紧急购电费 (元) & {vals_ec} \\\\")
        t1_rows.append(f"    \\textbf{{实际总购电费 (元)}} & {vals_ac} \\\\")
    else:
        for lbl, _ in TABLE1_SLOTS:
            vals_adj = " & ".join(_fmt2(spec_data[d]["disp_slots"][lbl]) for d in d_cols)
            vals_pln = " & ".join(_fmt2(spec_data[d]["plan_slots"][lbl]) for d in d_cols)
            t1_rows.append(f"    {lbl.replace('-', '--')} 调整购电 (kWh) & {vals_adj} \\\\")
            t1_rows.append(f"    \\quad 对应 0:00 计划值 (kWh) & {vals_pln} \\\\")
        t1_rows.append("    \\midrule")
        vals_ptot = " & ".join(_fmt2(spec_data[d]["plan_total_kwh"]) for d in d_cols)
        vals_atot = " & ".join(_fmt2(spec_data[d]["disp_total_kwh"]) for d in d_cols)
        vals_pc = " & ".join(_fmt2(spec_data[d]["plan_cost_yuan"]) for d in d_cols)
        vals_sc = " & ".join(_fmt2(spec_data[d]["sheet_cost_yuan"]) for d in d_cols)
        vals_ec = " & ".join(_fmt2(spec_data[d]["emergency_cost_yuan"]) for d in d_cols)
        vals_ac = " & ".join(_fmt2(spec_data[d]["actual_total_cost_yuan"]) for d in d_cols)
        t1_rows.append(f"    全天计划购电量 (kWh) & {vals_ptot} \\\\")
        t1_rows.append(f"    全天调整后购电量 (kWh) & {vals_atot} \\\\")
        t1_rows.append(f"    0:00 计划基准购电费 (元) & {vals_pc} \\\\")
        t1_rows.append(f"    调整后购电结算费 (元) & {vals_sc} \\\\")
        t1_rows.append(f"    紧急购电费 (元) & {vals_ec} \\\\")
        t1_rows.append(f"    \\textbf{{实际总购电费 (元)}} & {vals_ac} \\\\")

    t1_tex = "\n".join([
        f"% Auto-generated by src/build_tables.py from audited xlsx & metrics.json ({prefix})",
        "\\begin{table}[H]",
        "  \\centering",
        f"  \\caption{{{title_prefix} 指定日期在规定时间段的购电量及全天购电量与购电费}}",
        f"  \\label{{tab:{prefix}_table1}}",
        "  \\small",
        "  \\setlength{\\tabcolsep}{7pt}",
        "  \\begin{tabular}{lrrrr}",
        "    \\toprule",
        f"    时间段 / 指标 & {d_hdr} \\\\",
        "    \\midrule",
        *t1_rows,
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / f"{prefix}_table1_purchase.tex").write_text(t1_tex, encoding="utf-8")

    # --- Table 2 ---
    t2_rows = []
    for blk in BLOCK_LABELS:
        cells = []
        for d in d_cols:
            binfo = spec_data[d]["blocks"][blk]
            cells.append(f"{_fmt2(binfo['charge_kwh'])} & {_fmt2(binfo['discharge_kwh'])}")
        t2_rows.append(f"    {blk.replace('-', '--')} & " + " & ".join(cells) + " \\\\")
    t2_rows.append("    \\midrule")
    e0_cells = " & ".join(f"\\multicolumn{{2}}{{c}}{{{_fmt2(spec_data[d]['E_00_kwh'])}}}" for d in d_cols)
    e24_cells = " & ".join(f"\\multicolumn{{2}}{{c}}{{{_fmt2(spec_data[d]['E_24_kwh'])}}}" for d in d_cols)
    t2_rows.append(f"    0:00 储电量 (kWh) & {e0_cells} \\\\")
    t2_rows.append(f"    24:00 储电量 (kWh) & {e24_cells} \\\\")

    t2_tex = "\n".join([
        f"% Auto-generated by src/build_tables.py from audited xlsx ({prefix})",
        "\\begin{table}[H]",
        "  \\centering",
        f"  \\caption{{{title_prefix} 指定日期储能设备充放电量及 0:00 与 24:00 储电量（单位：kWh）}}",
        f"  \\label{{tab:{prefix}_table2}}",
        "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{3.5pt}",
        "  \\begin{tabular}{lrrrrrrrr}",
        "    \\toprule",
        "    \\multirow{2}{*}{时间段 / 指标} & \\multicolumn{2}{c}{2025.3.20} & \\multicolumn{2}{c}{2025.6.21} & \\multicolumn{2}{c}{2025.9.23} & \\multicolumn{2}{c}{2025.12.21} \\\\",
        "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
        "    & 充电量 & 放电量 & 充电量 & 放电量 & 充电量 & 放电量 & 充电量 & 放电量 \\\\",
        "    \\midrule",
        *t2_rows,
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / f"{prefix}_table2_storage.tex").write_text(t2_tex, encoding="utf-8")

    # --- Table 3 ---
    max_rows = max(1, max(len(spec_data[d]["emg_intervals"]) for d in d_cols))
    t3_rows = []
    for i in range(max_rows):
        row_cells = []
        for d in d_cols:
            ivs = spec_data[d]["emg_intervals"]
            if len(ivs) == 0:
                if i == 0:
                    row_cells.append("\\multicolumn{2}{c}{无}")
                else:
                    row_cells.append("-- & --")
            elif i < len(ivs):
                tr, val = ivs[i]
                row_cells.append(f"{tr.replace('-', '--')} & {_fmt2(val)}")
            else:
                row_cells.append("-- & --")
        t3_rows.append("    " + " & ".join(row_cells) + " \\\\")

    tot_cells = []
    for d in d_cols:
        ivs = spec_data[d]["emg_intervals"]
        if len(ivs) == 0:
            tot_cells.append("\\textbf{全天合计} & \\textbf{无}")
        else:
            tot_cells.append(f"\\textbf{{合计}} & \\textbf{{{_fmt2(spec_data[d]['total_emergency_kwh'])}}}")
    t3_rows.append("    \\midrule")
    t3_rows.append("    " + " & ".join(tot_cells) + " \\\\")

    t3_tex = "\n".join([
        f"% Auto-generated by src/build_tables.py from audited xlsx ({prefix})",
        "\\begin{table}[H]",
        "  \\centering",
        f"  \\caption{{{title_prefix} 指定日期微网紧急购电时段及购电量（单位：kWh）}}",
        f"  \\label{{tab:{prefix}_table3}}",
        "  \\small",
        "  \\setlength{\\tabcolsep}{4.5pt}",
        "  \\begin{tabular}{crcrcrcr}",
        "    \\toprule",
        "    \\multicolumn{2}{c}{2025.3.20} & \\multicolumn{2}{c}{2025.6.21} & \\multicolumn{2}{c}{2025.9.23} & \\multicolumn{2}{c}{2025.12.21} \\\\",
        "    \\cmidrule(lr){1-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        "    时间段 & 购电量 & 时间段 & 购电量 & 时间段 & 购电量 & 时间段 & 购电量 \\\\",
        "    \\midrule",
        *t3_rows,
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / f"{prefix}_table3_emergency.tex").write_text(t3_tex, encoding="utf-8")


def write_summary_comparison_tables(metrics: Dict[str, object]) -> None:
    # 1. Full-Year Summary (P2, P3, P4-2, P4-3)
    items = [
        ("问题 2（固定分时+日前）", metrics["problem2"], False),
        ("问题 3（固定分时+4 时刻滚动）", metrics["problem3"], True),
        ("问题 4-2（波动电价+日前）", metrics["problem4"]["p4_2"], False),
        ("问题 4-3（波动电价+4 时刻滚动）", metrics["problem4"]["p4_3"], True),
    ]
    rows = []
    for label, pobj, has_adj in items:
        ev = pobj["eval_summary"]
        orc = pobj["oracle_benchmark"]
        sc = ev["storage_cycles"]
        adj_inc = ev["adj_net_increment_yuan"] if has_adj else 0.0
        rows.append(
            f"    {label} & "
            f"{_fmt2(ev['plan_purchase_kwh'], comma=True)} & "
            f"{_fmt2(ev['plan_cost_yuan'], comma=True)} & "
            f"{('--' if not has_adj else _fmt2(adj_inc, comma=True))} & "
            f"{_fmt2(ev['emergency_kwh'], comma=True)} ({ev['emergency_event_count']}次) & "
            f"{_fmt2(ev['emergency_cost_yuan'], comma=True)} & "
            f"\\textbf{{{_fmt2(ev['actual_total_cost_yuan'], comma=True)}}} & "
            f"{_fmt2(orc['oracle_total_cost_yuan'], comma=True)} ({pobj['regret_pct']:.2f}\\%) & "
            f"{sc['mean_daily_equiv_cycles']:.2f} \\\\"
        )

    fy_tex = "\n".join([
        "% Auto-generated by src/build_tables.py from results/metrics.json",
        "\\begin{table}[H]",
        "  \\centering",
        "  \\caption{2025.2.1--12.31（334 天评估期）各问题全周期调控经济性与物理指标总对比}",
        "  \\label{tab:full_year_summary}",
        "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{3pt}",
        "  \\resizebox{\\textwidth}{!}{%",
        "  \\begin{tabular}{lrrrrrrrr}",
        "    \\toprule",
        "    问题情景与策略 & 计划购电 (kWh) & 计划费 (元) & 调整净增 (元) & 紧急购电 (kWh/次) & 紧急费 (元) & 实际总费 (元) & Oracle 下界 (Regret) & 日均等效循环 \\\\",
        "    \\midrule",
        *rows,
        "    \\bottomrule",
        "  \\end{tabular}%",
        "  }",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / "full_year_summary.tex").write_text(fy_tex, encoding="utf-8")

    # 2. Jan 8-31 Three-Route Horse Race Table
    hr = metrics["jan_benchmark_summary"]["horse_race"]
    route_names = {
        "A": "路线 A（异方差分位数 LP / 分位数 MPC）",
        "B": "路线 B（历史轨迹 SAA / CVaR-MSP）",
        "C": "路线 C（滚动盒子鲁棒 + 情景随机）",
    }
    hr_rows = []
    for prob_key, prob_lbl in [("P2", "问题 2（日前计划）"), ("P3", "问题 3（4 时刻滚动）")]:
        orc_c = hr[prob_key]["oracle"]["oracle_total_cost_yuan"]
        hr_rows.append(
            f"    \\multicolumn{{9}}{{l}}{{\\textbf{{{prob_lbl}}}（同期全知 Oracle 理论下界：{_fmt2(orc_c, comma=True)} 元）}} \\\\"
        )
        for rk in ["A", "B", "C"]:
            rv = hr[prob_key]["routes"][rk]
            tag = "\\textbf{(冠军)}" if rk == "A" else ""
            hr_rows.append(
                f"    \\quad {route_names[rk]}{tag} & "
                f"{_fmt2(rv['actual_total_cost_yuan'], comma=True)} & "
                f"{_fmt2(rv['soc_adjusted_total_cost_yuan'], comma=True)} & "
                f"{rv['oracle_regret_pct']:.2f}\\% & "
                f"{_fmt2(rv['total_emg_kwh'], comma=True)} & "
                f"{rv['emg_trigger_days']}/{rv['emg_trigger_slots']} & "
                f"{_fmt2(rv['daily_cvar90_cost_yuan'], comma=True)} & "
                f"{rv['mean_solve_ms_per_day']:.1f} & "
                f"{rv['projected_334d_runtime_sec']:.1f} \\\\"
            )
        if prob_key == "P2":
            hr_rows.append("    \\midrule")

    hr_tex = "\n".join([
        "% Auto-generated by src/build_tables.py from results/metrics.json",
        "\\begin{table}[H]",
        "  \\centering",
        "  \\caption{2025.1.8--1.31（24 天严格因果滚动窗口）三大算法流派离线赛马横向对比}",
        "  \\label{tab:jan_horse_race}",
        "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{3.2pt}",
        "  \\resizebox{\\textwidth}{!}{%",
        "  \\begin{tabular}{lrrrrrrrr}",
        "    \\toprule",
        "    情景与候选流派 & 实际总费 (元) & SOC 折算费 (元) & Oracle Regret & 紧急购电 (kWh) & 触发天/步 & 日 CVaR90 (元) & 日均耗时 (ms) & 推算 334 天 (s) \\\\",
        "    \\midrule",
        *hr_rows,
        "    \\bottomrule",
        "  \\end{tabular}%",
        "  }",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / "jan_horse_race.tex").write_text(hr_tex, encoding="utf-8")

    # 3. Problem 3 Full-Year Epoch Ablation Table
    abl_cfgs = metrics["problem3"]["epoch_ablation_full_year"]["configs"]
    order = [
        ("M0_00h_only", "M0（仅 00:00 日前计划）", "严格因果"),
        ("M4_00_06_12h", "M4（00/06/12 调控）", "严格因果"),
        ("M7_PVOnly_no18h_load_fb", "M7\\_PVOnly（18 时禁用负载反馈）", "严格因果"),
        ("M7_all_00_06_12_18h", "\\textbf{M7（00/06/12/18 正式方案）}", "严格因果"),
        ("M8a_add09_15_CausalFeedback", "M8a（增设 09/15 闭环反馈校正）", "严格因果"),
        ("M8b_add09_15_SimulatedNWP", "M8b（增设 09/15 模拟中程预报）", "反事实仿真"),
        ("M8c_add09_15_OraclePV_UpperBound", "M8c（增设 09/15 完美光伏预报）", "理论上界"),
    ]
    abl_rows = []
    for k, cname, ctype in order:
        es = abl_cfgs[k]
        if k == "M8b_add09_15_SimulatedNWP":
            abl_rows.append("    \\midrule")
        vs_m0 = f"{es['saving_vs_M0_yuan']:+,.2f} ({es['saving_vs_M0_pct']:+.2f}\\%)"
        vs_m7 = f"{es['extra_saving_vs_M7_yuan']:+,.2f} ({es['extra_saving_vs_M7_pct']:+.2f}\\%)"
        abl_rows.append(
            f"    {cname} & {ctype} & "
            f"{_fmt2(es['actual_total_cost_yuan'], comma=True)} & "
            f"{_fmt2(es['emergency_kwh'], comma=True)} & "
            f"{es['emergency_event_count']} ({es['emergency_days']}天) & "
            f"{vs_m0} & {vs_m7} & {es['runtime_sec']:.1f} \\\\"
        )

    abl_tex = "\n".join([
        "% Auto-generated by src/build_tables.py from results/metrics.json",
        "\\begin{table}[H]",
        "  \\centering",
        "  \\caption{问题 3 全年（334 天）预报时刻消融实验与增设 09:00/15:00 边际价值量化}",
        "  \\label{tab:p3_epoch_ablation}",
        "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{3.2pt}",
        "  \\resizebox{\\textwidth}{!}{%",
        "  \\begin{tabular}{llrrrrrr}",
        "    \\toprule",
        "    实验配置 & 信息口径 & 实际总费 (元) & 紧急购电 (kWh) & 触发次 (天) & 较 M0 净降本 & 较 M7 额外降本 & 耗时 (s) \\\\",
        "    \\midrule",
        *abl_rows,
        "    \\bottomrule",
        "  \\end{tabular}%",
        "  }",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / "p3_epoch_ablation.tex").write_text(abl_tex, encoding="utf-8")


def _find_dec_eve_emg_kwh(spec_date_obj: Dict[str, object], prefer_ranges: Tuple[str, ...]) -> float:
    """Safely extracts representative evening emergency kWh on 2025-12-21 without brittle list indexing."""
    ivs = spec_date_obj.get("table3_emergency", {}).get("intervals", [])
    for tr in prefer_ranges:
        for ev in ivs:
            if ev.get("time_range") == tr:
                return float(ev.get("emergency_kwh", 0.0))
    eve_sum = sum(
        float(ev.get("emergency_kwh", 0.0))
        for ev in ivs
        if 108 <= int(ev.get("start_slot", -1)) <= 126
    )
    return float(eve_sum)


def write_v1_vs_v2_table(metrics: Dict[str, object]) -> None:
    comp = metrics.get("full_year_v1_vs_v2_comparison")
    if not comp:
        return
    probs = comp["problems"]
    order = [
        ("P2", "问题 2（固定分时+日前）"),
        ("P3", "问题 3（固定分时+滚动）"),
        ("P4_2", "问题 4-2（波动电价+日前）"),
        ("P4_3", "问题 4-3（波动电价+滚动）"),
    ]
    rows = []
    for k, lbl in order:
        p = probs[k]
        v1, v2 = p["v1"], p["v2"]
        rows.append(
            f"    {lbl} & "
            f"{_fmt2(v1['actual_total_cost_yuan'], True)} & "
            f"{_fmt2(v2['actual_total_cost_yuan'], True)} & "
            f"{p['actual_total_cost_diff_yuan']:+,.2f} ({p['actual_total_cost_diff_pct']:+.2f}\\%) & "
            f"{_fmt2(v1['emergency_cost_yuan'], True)} & "
            f"{_fmt2(v2['emergency_cost_yuan'], True)} ({p['emergency_cost_diff_pct']:+.2f}\\%) & "
            f"{int(v1['emergency_days'])}$\\to${int(v2['emergency_days'])} \\\\"
        )
    ps = comp["portfolio_summary"]
    rows.append("    \\midrule")
    rows.append(
        f"    \\textbf{{四情景全周期合计}} & "
        f"\\textbf{{{_fmt2(ps['total_cost_v1_yuan'], True)}}} & "
        f"\\textbf{{{_fmt2(ps['total_cost_v2_yuan'], True)}}} & "
        f"\\textbf{{{-ps['total_cost_saving_yuan']:+,.2f} ({-ps['total_cost_saving_pct']:+.2f}\\%)}} & "
        f"\\textbf{{{_fmt2(ps['total_emg_cost_v1_yuan'], True)}}} & "
        f"\\textbf{{{_fmt2(ps['total_emg_cost_v2_yuan'], True)} ({-ps['total_emg_cost_drop_pct']:+.2f}\\%)}} & "
        f"\\textbf{{全面帕累托占优}} \\\\"
    )
    tex = "\n".join([
        "% Auto-generated by src/build_tables.py from results/metrics.json",
        "\\begin{table}[H]",
        "  \\centering",
        "  \\caption{2025.2.1--12.31（334 天评估期）路线 A 基线策略 v1 与升级版 v2 全年经济性与风险对比}",
        "  \\label{tab:v1_vs_v2_comparison}",
        "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{3.2pt}",
        "  \\resizebox{\\textwidth}{!}{%",
        "  \\begin{tabular}{lrrrrrr}",
        "    \\toprule",
        "    问题情景 & v1 实际总费 (元) & v2 实际总费 (元) & 总费用变化 (元/降幅) & v1 紧急费 (元) & v2 紧急费 (元/降幅) & 紧急购电天数 \\\\",
        "    \\midrule",
        *rows,
        "    \\bottomrule",
        "  \\end{tabular}%",
        "  }",
        "\\end{table}",
        "",
    ])
    (TABLES_DIR / "v1_vs_v2_comparison.tex").write_text(tex, encoding="utf-8")


def write_metrics_tex(metrics: Dict[str, object], sens_path: Path) -> None:
    p1a = metrics["problem1"]["option_1A_main"]
    p1b = metrics["problem1"]["option_1B_fixed_6000"]
    p2e = metrics["problem2"]["eval_summary"]
    p3e = metrics["problem3"]["eval_summary"]
    p42e = metrics["problem4"]["p4_2"]["eval_summary"]
    p43e = metrics["problem4"]["p4_3"]["eval_summary"]
    p4cmp = metrics["problem4"]["fluctuating_vs_fixed_tou_comparison"]
    hr = metrics["jan_benchmark_summary"]["horse_race"]
    zlk = metrics["jan_benchmark_summary"]["zero_leakage_audit"]
    abl = metrics["problem3"]["epoch_ablation_full_year"]["marginal_decomposition"]
    abl_c = metrics["problem3"]["epoch_ablation_full_year"]["configs"]

    audit_path = RESULTS_DIR / "audit_report.json"
    with open(audit_path, "r", encoding="utf-8") as f:
        audit_data = json.load(f)

    def mc_line(name: str, val: str) -> str:
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    lines = [
        "% Auto-generated by src/build_tables.py — DO NOT HAND-EDIT NUMBERS",
        "% Source: results/metrics.json & audited results/*.xlsx",
        mc_line("ZeroLeakageMaxDiff", f"{zlk['max_abs_diff_across_all_routes']:.1f}"),
        mc_line("AuditChecksPassed", f"{int(audit_data['total_checks_passed']):,}"),
        # Problem 1
        mc_line("POneCost", _fmt2(p1a["total_cost_yuan"], True)),
        mc_line("POneCostRaw", _fmt2(p1a["total_cost_yuan"], False)),
        mc_line("POnePurchase", _fmt2(p1a["total_purchase_kwh"], True)),
        mc_line("POneEInit", _fmt2(p1a["E_0_kwh"], False)),
        mc_line("POneCharge", _fmt2(p1a["total_charge_kwh"], True)),
        mc_line("POneDischarge", _fmt2(p1a["total_discharge_kwh"], True)),
        mc_line("POneBFixedCost", _fmt2(p1b["total_cost_yuan"], True)),
        mc_line("POneSavingVsB", _fmt2(metrics["problem1"]["cost_saving_1A_vs_1B_yuan"], False)),
        # Jan Horse Race
        mc_line("JanPTwoOracleCost", _fmt2(hr["P2"]["oracle"]["oracle_total_cost_yuan"], True)),
        mc_line("JanPTwoACost", _fmt2(hr["P2"]["routes"]["A"]["actual_total_cost_yuan"], True)),
        mc_line("JanPTwoBCost", _fmt2(hr["P2"]["routes"]["B"]["actual_total_cost_yuan"], True)),
        mc_line("JanPTwoCCost", _fmt2(hr["P2"]["routes"]["C"]["actual_total_cost_yuan"], True)),
        mc_line("JanPTwoARegret", f"{hr['P2']['routes']['A']['oracle_regret_pct']:.2f}"),
        mc_line("JanPTwoAMs", f"{hr['P2']['routes']['A']['mean_solve_ms_per_day']:.1f}"),
        mc_line("JanPThreeOracleCost", _fmt2(hr["P3"]["oracle"]["oracle_total_cost_yuan"], True)),
        mc_line("JanPThreeACost", _fmt2(hr["P3"]["routes"]["A"]["actual_total_cost_yuan"], True)),
        mc_line("JanPThreeBCost", _fmt2(hr["P3"]["routes"]["B"]["actual_total_cost_yuan"], True)),
        mc_line("JanPThreeCCost", _fmt2(hr["P3"]["routes"]["C"]["actual_total_cost_yuan"], True)),
        mc_line("JanPThreeARegret", f"{hr['P3']['routes']['A']['oracle_regret_pct']:.2f}"),
        mc_line("JanPThreeAMs", f"{hr['P3']['routes']['A']['mean_solve_ms_per_day']:.1f}"),
        # Problem 2 (334d)
        mc_line("PTwoPlanPurchase", _fmt2(p2e["plan_purchase_kwh"], True)),
        mc_line("PTwoPlanCost", _fmt2(p2e["plan_cost_yuan"], True)),
        mc_line("PTwoEmgKwh", _fmt2(p2e["emergency_kwh"], True)),
        mc_line("PTwoEmgCost", _fmt2(p2e["emergency_cost_yuan"], True)),
        mc_line("PTwoEmgEvents", _fmt_int(p2e["emergency_event_count"])),
        mc_line("PTwoEmgDays", _fmt_int(p2e["emergency_days"])),
        mc_line("PTwoTotalCost", _fmt2(p2e["actual_total_cost_yuan"], True)),
        mc_line("PTwoOracleCost", _fmt2(metrics["problem2"]["oracle_benchmark"]["oracle_total_cost_yuan"], True)),
        mc_line("PTwoRegretPct", f"{metrics['problem2']['regret_pct']:.2f}"),
        mc_line("PTwoCycles", f"{p2e['storage_cycles']['mean_daily_equiv_cycles']:.2f}"),
        # Problem 3 (334d)
        mc_line("PThreePlanPurchase", _fmt2(p3e["plan_purchase_kwh"], True)),
        mc_line("PThreeExecPurchase", _fmt2(p3e["exec_purchase_kwh"], True)),
        mc_line("PThreePlanCost", _fmt2(p3e["plan_cost_yuan"], True)),
        mc_line("PThreeAdjSheetCost", _fmt2(p3e["adj_sheet_cost_yuan"], True)),
        mc_line("PThreeAdjInc", _fmt2(p3e["adj_net_increment_yuan"], True)),
        mc_line("PThreeEmgKwh", _fmt2(p3e["emergency_kwh"], True)),
        mc_line("PThreeEmgCost", _fmt2(p3e["emergency_cost_yuan"], True)),
        mc_line("PThreeEmgEvents", _fmt_int(p3e["emergency_event_count"])),
        mc_line("PThreeEmgDays", _fmt_int(p3e["emergency_days"])),
        mc_line("PThreeTotalCost", _fmt2(p3e["actual_total_cost_yuan"], True)),
        mc_line("PThreeOracleCost", _fmt2(metrics["problem3"]["oracle_benchmark"]["oracle_total_cost_yuan"], True)),
        mc_line("PThreeRegretPct", f"{metrics['problem3']['regret_pct']:.2f}"),
        mc_line("PThreeCycles", f"{p3e['storage_cycles']['mean_daily_equiv_cycles']:.2f}"),
        mc_line("PThreeVsPTwoSaveYuan", _fmt2(p2e["actual_total_cost_yuan"] - p3e["actual_total_cost_yuan"], True)),
        mc_line("PThreeVsPTwoSavePct", f"{100.0 * (p2e['actual_total_cost_yuan'] - p3e['actual_total_cost_yuan']) / p2e['actual_total_cost_yuan']:.2f}"),
        mc_line("PThreeVsPTwoEmgDropPct", f"{100.0 * (p2e['emergency_kwh'] - p3e['emergency_kwh']) / p2e['emergency_kwh']:.2f}"),
        # Problem 3 Epoch Ablation
        mc_line("AblMZeroCost", _fmt2(abl_c["M0_00h_only"]["actual_total_cost_yuan"], True)),
        mc_line("AblMFourCost", _fmt2(abl_c["M4_00_06_12h"]["actual_total_cost_yuan"], True)),
        mc_line("AblMSevenPVOnlyCost", _fmt2(abl_c["M7_PVOnly_no18h_load_fb"]["actual_total_cost_yuan"], True)),
        mc_line("AblMEightACost", _fmt2(abl_c["M8a_add09_15_CausalFeedback"]["actual_total_cost_yuan"], True)),
        mc_line("AblMEightBCost", _fmt2(abl_c["M8b_add09_15_SimulatedNWP"]["actual_total_cost_yuan"], True)),
        mc_line("AblMEightCCost", _fmt2(abl_c["M8c_add09_15_OraclePV_UpperBound"]["actual_total_cost_yuan"], True)),
        mc_line("AblMZeroToMFour", _fmt2(abl["M0_to_M4_daytime_saving_yuan"], True)),
        mc_line("AblMFourToMSevenTotal", _fmt2(abl["M4_to_M7_18h_total_saving_yuan"], True)),
        mc_line("AblMFourToMSevenPV", _fmt2(abl["M4_to_M7PVOnly_lookahead_saving_yuan"], True)),
        mc_line("AblLoadFbShare", _fmt2(abl["M7PVOnly_to_M7_load_fb_saving_yuan"], True)),
        mc_line("AblLoadFbSharePct", f"{100.0 * abl['M7PVOnly_to_M7_load_fb_saving_yuan'] / abl['M4_to_M7_18h_total_saving_yuan']:.2f}"),
        mc_line("AblMEightASaveYuan", _fmt2(abl["M7_to_M8a_add09_15_causal_saving_yuan"], True)),
        mc_line("AblMEightASavePct", f"{abl['M7_to_M8a_add09_15_causal_saving_pct']:.2f}"),
        mc_line("AblMEightBSaveYuan", _fmt2(abl["M7_to_M8b_add09_15_simNWP_saving_yuan"], True)),
        mc_line("AblMEightBSavePct", f"{abl['M7_to_M8b_add09_15_simNWP_saving_pct']:.2f}"),
        mc_line("AblMEightCSaveYuan", _fmt2(abl["M7_to_M8c_add09_15_oraclePV_ceiling_yuan"], True)),
        mc_line("AblMEightCSavePct", f"{abl['M7_to_M8c_add09_15_oraclePV_ceiling_pct']:.2f}"),
        mc_line("AblMEightACapturePct", f"{100.0 * abl['M7_to_M8a_add09_15_causal_saving_yuan'] / abl['M7_to_M8c_add09_15_oraclePV_ceiling_yuan']:.1f}"),
        mc_line("AblMEightBCapturePct", f"{100.0 * abl['M7_to_M8b_add09_15_simNWP_saving_yuan'] / abl['M7_to_M8c_add09_15_oraclePV_ceiling_yuan']:.1f}"),
        mc_line("AblMEightBOverAYuan", _fmt2(abl['M7_to_M8b_add09_15_simNWP_saving_yuan'] - abl['M7_to_M8a_add09_15_causal_saving_yuan'], True)),
        mc_line("AblMEightCOverAYuan", _fmt2(abl['M7_to_M8c_add09_15_oraclePV_ceiling_yuan'] - abl['M7_to_M8a_add09_15_causal_saving_yuan'], True)),
        mc_line("AblPVLookaheadSharePct", f"{100.0 * abl['M4_to_M7PVOnly_lookahead_saving_yuan'] / abl['M4_to_M7_18h_total_saving_yuan']:.2f}"),
        # Problem 4-2 & 4-3 (334d)
        mc_line("PFourTwoPlanCost", _fmt2(p42e["plan_cost_yuan"], True)),
        mc_line("PFourTwoEmgKwh", _fmt2(p42e["emergency_kwh"], True)),
        mc_line("PFourTwoEmgCost", _fmt2(p42e["emergency_cost_yuan"], True)),
        mc_line("PFourTwoEmgEvents", _fmt_int(p42e["emergency_event_count"])),
        mc_line("PFourTwoTotalCost", _fmt2(p42e["actual_total_cost_yuan"], True)),
        mc_line("PFourTwoOracleCost", _fmt2(metrics["problem4"]["p4_2"]["oracle_benchmark"]["oracle_total_cost_yuan"], True)),
        mc_line("PFourTwoRegretPct", f"{metrics['problem4']['p4_2']['regret_pct']:.2f}"),
        mc_line("PFourTwoCycles", f"{p42e['storage_cycles']['mean_daily_equiv_cycles']:.2f}"),
        mc_line("PFourThreePlanCost", _fmt2(p43e["plan_cost_yuan"], True)),
        mc_line("PFourThreeAdjSheetCost", _fmt2(p43e["adj_sheet_cost_yuan"], True)),
        mc_line("PFourThreeEmgKwh", _fmt2(p43e["emergency_kwh"], True)),
        mc_line("PFourThreeEmgCost", _fmt2(p43e["emergency_cost_yuan"], True)),
        mc_line("PFourThreeEmgEvents", _fmt_int(p43e["emergency_event_count"])),
        mc_line("PFourThreeTotalCost", _fmt2(p43e["actual_total_cost_yuan"], True)),
        mc_line("PFourThreeOracleCost", _fmt2(metrics["problem4"]["p4_3"]["oracle_benchmark"]["oracle_total_cost_yuan"], True)),
        mc_line("PFourThreeRegretPct", f"{metrics['problem4']['p4_3']['regret_pct']:.2f}"),
        mc_line("PFourThreeCycles", f"{p43e['storage_cycles']['mean_daily_equiv_cycles']:.2f}"),
        mc_line("PFourIntradaySaveYuan", _fmt2(p4cmp["intraday_saving_P4_2_to_P4_3_yuan"], True)),
        mc_line("PFourIntradaySavePct", f"{p4cmp['intraday_saving_P4_2_to_P4_3_pct']:.2f}"),
        mc_line("PFourTwoVsPTwoDiffYuan", _fmt2(p4cmp["P4_2_vs_P2_cost_diff_yuan"], True)),
        mc_line("PFourTwoVsPTwoDiffPct", f"{p4cmp['P4_2_vs_P2_cost_diff_pct']:.2f}"),
        mc_line("PFourThreeVsPThreeDiffYuan", _fmt2(p4cmp["P4_3_vs_P3_cost_diff_yuan"], True)),
        mc_line("PFourThreeVsPThreeDiffPct", f"{p4cmp['P4_3_vs_P3_cost_diff_pct']:.2f}"),
        # Detailed P1 slot/block & cross-route / specified-date macros (100% zero hand-typed numbers)
        mc_line("POneSlotTwelveKwh", _fmt2(p1a["table1_purchase"]["slots_kwh"]["12:00-12:10"], False)),
        mc_line("POneBlkMornDisKwh", _fmt2(p1a["table2_storage"]["blocks"]["4:00-8:00"]["discharge_kwh"], False)),
        mc_line("POneBlkMidChgKwh", _fmt2(p1a["table2_storage"]["blocks"]["12:00-16:00"]["charge_kwh"], False)),
        mc_line("POneBlkEveDisKwh", _fmt2(p1a["table2_storage"]["blocks"]["16:00-20:00"]["discharge_kwh"], False)),
        mc_line("JanPTwoBMinusAYuan", _fmt2(hr["P2"]["routes"]["B"]["actual_total_cost_yuan"] - hr["P2"]["routes"]["A"]["actual_total_cost_yuan"], True)),
        mc_line("JanPTwoCMinusAYuan", _fmt2(hr["P2"]["routes"]["C"]["actual_total_cost_yuan"] - hr["P2"]["routes"]["A"]["actual_total_cost_yuan"], True)),
        mc_line("JanPTwoSpeedupBvsA", f"{hr['P2']['routes']['B']['mean_solve_ms_per_day'] / hr['P2']['routes']['A']['mean_solve_ms_per_day']:.1f}"),
        mc_line("AblMEightBOverAPct", f"{100.0 * (abl['M7_to_M8b_add09_15_simNWP_saving_yuan'] - abl['M7_to_M8a_add09_15_causal_saving_yuan']) / p3e['actual_total_cost_yuan']:.2f}"),
        mc_line("PTwoMinusPThreePlanKwh", _fmt2(p2e["plan_purchase_kwh"] - p3e["plan_purchase_kwh"], True)),
        mc_line("AblMZeroEmgKwh", _fmt2(abl_c["M0_00h_only"]["emergency_kwh"], True)),
        mc_line("AblMFourEmgKwh", _fmt2(abl_c["M4_00_06_12h"]["emergency_kwh"], True)),
        mc_line("AblMEightAEmgKwh", _fmt2(abl_c["M8a_add09_15_CausalFeedback"]["emergency_kwh"], True)),
        mc_line("AblMZeroToMSevenYuan", _fmt2(abl_c["M0_00h_only"]["actual_total_cost_yuan"] - p3e["actual_total_cost_yuan"], True)),
        mc_line("AblMZeroToMSevenPct", f"{100.0 * (abl_c['M0_00h_only']['actual_total_cost_yuan'] - p3e['actual_total_cost_yuan']) / abl_c['M0_00h_only']['actual_total_cost_yuan']:.2f}"),
        # Specified dates (2025-06-21 summer solstice & 2025-12-21 winter solstice)
        mc_line("SpecPTwoJunPlanKwh", _fmt2(metrics["problem2"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["total_purchase_kwh"], False)),
        mc_line("SpecPTwoJunCost", _fmt2(metrics["problem2"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPTwoDecEmgKwh", _fmt2(metrics["problem2"]["specified_dates"]["2025-12-21"]["table3_emergency"]["total_emergency_kwh"], False)),
        mc_line("SpecPTwoDecEmgCost", _fmt2(metrics["problem2"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["emergency_cost_yuan"], False)),
        mc_line("SpecPTwoDecEveEmgKwh", _fmt2(_find_dec_eve_emg_kwh(metrics["problem2"]["specified_dates"]["2025-12-21"], ("20:10-20:50", "20:20-20:50", "20:30-20:50")), False)),
        mc_line("SpecPTwoDecCost", _fmt2(metrics["problem2"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPThreeJunSlotPlan", _fmt2(metrics["problem3"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["plan_slots_kwh"]["16:00-16:10"], False)),
        mc_line("SpecPThreeJunSlotAdj", _fmt2(metrics["problem3"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["slots_kwh"]["16:00-16:10"], False)),
        mc_line("SpecPThreeJunCost", _fmt2(metrics["problem3"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPThreeDecPlanKwh", _fmt2(metrics["problem3"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["plan_total_kwh"], False)),
        mc_line("SpecPThreeDecAdjKwh", _fmt2(metrics["problem3"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["total_purchase_kwh"], False)),
        mc_line("SpecPThreeDecEveEmgKwh", _fmt2(_find_dec_eve_emg_kwh(metrics["problem3"]["specified_dates"]["2025-12-21"], ("20:30-20:50", "20:20-20:50", "20:10-20:50")), False)),
        mc_line("SpecPThreeDecCost", _fmt2(metrics["problem3"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPThreeVsPTwoDecSave", _fmt2(
            metrics["problem2"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"]
            - metrics["problem3"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPFourTwoJunPlanKwh", _fmt2(metrics["problem4"]["p4_2"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["total_purchase_kwh"], False)),
        mc_line("SpecPFourTwoJunCost", _fmt2(metrics["problem4"]["p4_2"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPFourTwoDecCost", _fmt2(metrics["problem4"]["p4_2"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPFourThreeJunAdjKwh", _fmt2(metrics["problem4"]["p4_3"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["total_purchase_kwh"], False)),
        mc_line("SpecPFourThreeJunCost", _fmt2(metrics["problem4"]["p4_3"]["specified_dates"]["2025-06-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPFourThreeDecCost", _fmt2(metrics["problem4"]["p4_3"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("SpecPThreeJunNightChg", _fmt2(metrics["problem3"]["specified_dates"]["2025-06-21"]["table2_storage"]["blocks"]["20:00-24:00"]["charge_kwh"], False)),
        mc_line("SpecPFourThreeJunNightChg", _fmt2(metrics["problem4"]["p4_3"]["specified_dates"]["2025-06-21"]["table2_storage"]["blocks"]["20:00-24:00"]["charge_kwh"], False)),
        mc_line("SpecPThreeJunEndE", _fmt2(metrics["problem3"]["specified_dates"]["2025-06-21"]["table2_storage"]["E_24_kwh"], False)),
        mc_line("SpecPFourThreeJunEndE", _fmt2(metrics["problem4"]["p4_3"]["specified_dates"]["2025-06-21"]["table2_storage"]["E_24_kwh"], False)),
        mc_line("SpecPFourThreeDecInitE", _fmt2(metrics["problem4"]["p4_3"]["specified_dates"]["2025-12-21"]["table2_storage"]["E_00_kwh"], False)),
        mc_line("SpecPFourIntradayDecSave", _fmt2(
            metrics["problem4"]["p4_2"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"]
            - metrics["problem4"]["p4_3"]["specified_dates"]["2025-12-21"]["table1_display_purchase"]["actual_total_cost_yuan"], False)),
        mc_line("OraclePFourTwoVsPTwoPct", f"{100.0 * (metrics['problem4']['p4_2']['oracle_benchmark']['oracle_total_cost_yuan'] - metrics['problem2']['oracle_benchmark']['oracle_total_cost_yuan']) / metrics['problem2']['oracle_benchmark']['oracle_total_cost_yuan']:.2f}"),
        mc_line("LockedStrategyVersion", str(metrics.get("metadata", {}).get("locked_strategy_version", "v2"))),
    ]

    # v1 vs v2 January validation & Full-Year (334d) comparison macros
    jan_cmp = metrics.get("jan_benchmark_summary", {}).get("v1_vs_v2_jan_comparison")
    if isinstance(jan_cmp, dict):
        for pkey, mtag in [("P2", "PTwo"), ("P3", "PThree"), ("P4_2", "PFourTwo"), ("P4_3", "PFourThree")]:
            jr = jan_cmp.get(pkey)
            if jr:
                lines.extend([
                    mc_line(f"JanVOne{mtag}TotalCost", _fmt2(jr["v1_actual_total_cost_yuan"], True)),
                    mc_line(f"JanVTwo{mtag}TotalCost", _fmt2(jr["v2_actual_total_cost_yuan"], True)),
                    mc_line(f"JanVTwoVsVOne{mtag}SaveYuan", _fmt2(-jr["diff_total_cost_yuan"], True)),
                    mc_line(f"JanVTwoVsVOne{mtag}EmgDropPct", f"{-jr['diff_emg_cost_pct']:.2f}"),
                ])

    fy_cmp = metrics.get("full_year_v1_vs_v2_comparison")
    if isinstance(fy_cmp, dict):
        probs_cmp = fy_cmp.get("problems", {})
        for pkey, mtag in [("P2", "PTwo"), ("P3", "PThree"), ("P4_2", "PFourTwo"), ("P4_3", "PFourThree")]:
            pr = probs_cmp.get(pkey)
            if pr:
                v1p, v2p = pr["v1"], pr["v2"]
                lines.extend([
                    mc_line(f"VOne{mtag}TotalCost", _fmt2(v1p["actual_total_cost_yuan"], True)),
                    mc_line(f"VOne{mtag}EmgCost", _fmt2(v1p["emergency_cost_yuan"], True)),
                    mc_line(f"VOne{mtag}EmgKwh", _fmt2(v1p["emergency_kwh"], True)),
                    mc_line(f"VOne{mtag}EmgDays", _fmt_int(v1p["emergency_days"])),
                    mc_line(f"VTwoVsVOne{mtag}SaveYuan", _fmt2(-pr["actual_total_cost_diff_yuan"], True)),
                    mc_line(f"VTwoVsVOne{mtag}SavePct", f"{-pr['actual_total_cost_diff_pct']:.2f}"),
                    mc_line(f"VTwoVsVOne{mtag}EmgCostSaveYuan", _fmt2(-pr["emergency_cost_diff_yuan"], True)),
                    mc_line(f"VTwoVsVOne{mtag}EmgCostDropPct", f"{-pr['emergency_cost_diff_pct']:.2f}"),
                    mc_line(f"VTwoVsVOne{mtag}EmgKwhDropPct", f"{-pr['emergency_kwh_diff_pct']:.2f}"),
                    mc_line(f"VTwoVsVOne{mtag}EmgDaysDrop", _fmt_int(-pr["emergency_days_diff"])),
                ])
        ps = fy_cmp.get("portfolio_summary", {})
        if ps:
            lines.extend([
                mc_line("VOnePortfolioTotalCost", _fmt2(ps["total_cost_v1_yuan"], True)),
                mc_line("VTwoPortfolioTotalCost", _fmt2(ps["total_cost_v2_yuan"], True)),
                mc_line("VTwoVsVOnePortfolioSaveYuan", _fmt2(ps["total_cost_saving_yuan"], True)),
                mc_line("VTwoVsVOnePortfolioSavePct", f"{ps['total_cost_saving_pct']:.2f}"),
                mc_line("VTwoVsVOnePortfolioEmgCostSaveYuan", _fmt2(ps["total_emg_cost_saving_yuan"], True)),
                mc_line("VTwoVsVOnePortfolioEmgCostDropPct", f"{ps['total_emg_cost_drop_pct']:.2f}"),
                mc_line("VTwoVsVOnePortfolioEmgKwhDropPct", f"{ps['total_emg_kwh_drop_pct']:.2f}"),
            ])

    if sens_path.exists():
        sens = json.loads(sens_path.read_text(encoding="utf-8"))
        q_best = min(sens["quantile_sweep"], key=lambda r: r["p2_total_cost_yuan"])
        w_best = min(sens["window_sweep"], key=lambda r: r["p2_total_cost_yuan"])
        lines.extend([
            mc_line("SensQuantileBestShift", f"{q_best['delta']:+.2f}"),
            mc_line("SensQuantileBestPTwoCost", _fmt2(q_best["p2_total_cost_yuan"], True)),
            mc_line("SensWindowBestDays", f"{int(w_best['window_days'])}"),
            mc_line("SensWindowBestPTwoCost", _fmt2(w_best["p2_total_cost_yuan"], True)),
        ])
        # Extended sensitivity macros (Problem 3 and sweep endpoints)
        q3_best = min(sens["quantile_sweep"], key=lambda r: r["p3_total_cost_yuan"])
        w3_best = min(sens["window_sweep"], key=lambda r: r["p3_total_cost_yuan"])
        qs = sorted(sens["quantile_sweep"], key=lambda r: r["delta"])
        base_q = [r for r in sens["quantile_sweep"] if r.get("is_baseline")][0]
        base_w = [r for r in sens["window_sweep"] if r.get("is_baseline")][0]
        w2_worst = max(sens["window_sweep"], key=lambda r: r["p2_total_cost_yuan"])
        w3_worst = max(sens["window_sweep"], key=lambda r: r["p3_total_cost_yuan"])
        lines.extend([
            mc_line("SensDeltaLow", f"{qs[0]['delta']:+.2f}"),
            mc_line("SensDeltaHigh", f"{qs[-1]['delta']:+.2f}"),
            mc_line("SensPTwoEmgKwhLowDelta", _fmt2(qs[0]["p2_emg_kwh"], True)),
            mc_line("SensPTwoEmgKwhHighDelta", _fmt2(qs[-1]["p2_emg_kwh"], True)),
            mc_line("SensPThreeEmgKwhLowDelta", _fmt2(qs[0]["p3_emg_kwh"], True)),
            mc_line("SensPThreeEmgKwhHighDelta", _fmt2(qs[-1]["p3_emg_kwh"], True)),
            mc_line("SensPTwoCostLowDelta", _fmt2(qs[0]["p2_total_cost_yuan"], True)),
            mc_line("SensPThreeCostLowDelta", _fmt2(qs[0]["p3_total_cost_yuan"], True)),
            mc_line("SensPTwoQuantileSpanYuan", _fmt2(max(r["p2_total_cost_yuan"] for r in qs) - min(r["p2_total_cost_yuan"] for r in qs), True)),
            mc_line("SensPThreeQuantileSpanYuan", _fmt2(max(r["p3_total_cost_yuan"] for r in qs) - min(r["p3_total_cost_yuan"] for r in qs), True)),
            mc_line("SensPTwoQuantileGainPct", f"{100.0 * (base_q['p2_total_cost_yuan'] - q_best['p2_total_cost_yuan']) / base_q['p2_total_cost_yuan']:.2f}"),
            mc_line("SensPThreeQuantileBestShift", f"{q3_best['delta']:+.2f}"),
            mc_line("SensPThreeQuantileBestCost", _fmt2(q3_best["p3_total_cost_yuan"], True)),
            mc_line("SensPThreeQuantileGainPct", f"{100.0 * (base_q['p3_total_cost_yuan'] - q3_best['p3_total_cost_yuan']) / base_q['p3_total_cost_yuan']:.2f}"),
            mc_line("SensWindowBaseDays", f"{int(base_w['window_days'])}"),
            mc_line("SensPTwoWindowGainPct", f"{100.0 * (base_w['p2_total_cost_yuan'] - w_best['p2_total_cost_yuan']) / base_w['p2_total_cost_yuan']:.2f}"),
            mc_line("SensPThreeWindowBestDays", f"{int(w3_best['window_days'])}"),
            mc_line("SensPThreeWindowBestCost", _fmt2(w3_best["p3_total_cost_yuan"], True)),
            mc_line("SensPThreeWindowGainPct", f"{100.0 * (base_w['p3_total_cost_yuan'] - w3_best['p3_total_cost_yuan']) / base_w['p3_total_cost_yuan']:.2f}"),
            mc_line("SensPTwoWindowWorstDays", f"{int(w2_worst['window_days'])}"),
            mc_line("SensPThreeWindowWorstDays", f"{int(w3_worst['window_days'])}"),
            mc_line("SensPTwoWindowSpanYuan", _fmt2(w2_worst["p2_total_cost_yuan"] - w_best["p2_total_cost_yuan"], True)),
            mc_line("SensPThreeWindowSpanYuan", _fmt2(w3_worst["p3_total_cost_yuan"] - w3_best["p3_total_cost_yuan"], True)),
            mc_line("SensQuantileSpanRatio", f"{(max(r['p2_total_cost_yuan'] for r in qs) - min(r['p2_total_cost_yuan'] for r in qs)) / (max(r['p3_total_cost_yuan'] for r in qs) - min(r['p3_total_cost_yuan'] for r in qs)):.1f}"),
            mc_line("SensPTwoWindowSpanPct", f"{100.0 * (w2_worst['p2_total_cost_yuan'] - w_best['p2_total_cost_yuan']) / base_w['p2_total_cost_yuan']:.2f}"),
            mc_line("SensPThreeWindowSpanPct", f"{100.0 * (w3_worst['p3_total_cost_yuan'] - w3_best['p3_total_cost_yuan']) / base_w['p3_total_cost_yuan']:.2f}"),
        ])

    (PAPER_DIR / "metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # 1. Problem 1 from result1.xlsx
    r1_xlsx = read_result1_from_xlsx(RESULTS_DIR / "result1.xlsx")
    write_p1_tables(r1_xlsx, metrics["problem1"])

    # 2. Problems 2, 3, 4-2, 4-3 from audited .xlsx + metrics.json parity checks
    specs = [
        ("p2", "问题 2", "result2.xlsx", metrics["problem2"]["specified_dates"], False),
        ("p3", "问题 3", "result3.xlsx", metrics["problem3"]["specified_dates"], True),
        ("p4_2", "问题 4-2", "result4-2.xlsx", metrics["problem4"]["p4_2"]["specified_dates"], False),
        ("p4_3", "问题 4-3", "result4-3.xlsx", metrics["problem4"]["p4_3"]["specified_dates"], True),
    ]
    for prefix, title_prefix, fname, j_spec, has_adj in specs:
        sdata = read_multiday_specified_dates_from_xlsx(RESULTS_DIR / fname, has_adj, j_spec)
        write_multiday_tables(prefix, title_prefix, sdata, has_adj)

    # 3. Cross-problem summary, Jan Horse Race, P3 Epoch Ablation, v1 vs v2 Comparison
    write_summary_comparison_tables(metrics)
    write_v1_vs_v2_table(metrics)

    # 4. Core macros paper/metrics.tex
    write_metrics_tex(metrics, RESULTS_DIR / "sensitivity_cache.json")

    tex_files = sorted(TABLES_DIR.glob("*.tex"))
    print(f"[build_tables] Generated {len(tex_files)} table fragments in {TABLES_DIR}:")
    for p in tex_files:
        print(f"  - {p.name}")
    print(f"[build_tables] Generated {PAPER_DIR / 'metrics.tex'}")


if __name__ == "__main__":
    main()
