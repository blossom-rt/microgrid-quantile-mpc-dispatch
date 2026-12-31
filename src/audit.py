"""
Completely Independent Physical, Financial & Schema Audit Script (src/audit.py)
=============================================================================
2026 CUMCM Problem C — Independent Delivery Acceptance Verifier

Design Mandate:
- STRICTLY ZERO imports from src/microgrid_core.py, src/benchmark_jan.py,
  src/preprocess.py, or any src/problem*.py solver module.
- Reads raw inputs directly from 附件/附件1.xlsx, 附件/附件2.xlsx, 附件/附件4.xlsx,
  read-only templates from 附件/附件5/*.xlsx, Single-Source-of-Truth results/metrics.json,
  and all 5 deliverable workbooks (*.xlsx) on disk.
- Performs:
  1. Template schema, header, date continuity & NaN/formula integrity checks;
  2. Workbook algebraic self-consistency (row sums & Problem 1-4 billing formulas);
  3. Full step-by-step 10-minute independent physical simulation replay
     (Problem 1: 144 slots; Problems 2/3/4-2/4-3: 334 days x 144 = 48,096 slots each),
     verifying SOC bounds [1200, 10800] kWh, power <= 5000 kW, 90% efficiency,
     inter-day continuity E_{d,0} == E_{d-1,24}, 4h block aggregation, and supply >= load;
  4. Table 4 emergency-purchase interval merging & format compliance;
  5. Single-Source-of-Truth parity (< 1e-3) against results/metrics.json for
     annual summaries and all 4 specified dates (2025-03-20/06-21/09-23/12-21).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import openpyxl


# ------------------------------------------------------------------------------
# Independent Physical & Billing Constants (from C题.pdf / problem.md & AGENTS.md)
# ------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
ATT_DIR = ROOT / "附件"
TPL_DIR = ATT_DIR / "附件5"
RESULTS_DIR = ROOT / "results"

DT = 1.0 / 6.0  # 10 min = 1/6 hour
T_SLOTS = 144
E_CAP = 12000.0
E_MIN = 1200.0
E_MAX = 10800.0
E_INIT_JAN1 = 6000.0
P_MAX_KW = 5000.0
U_MAX = P_MAX_KW * DT  # 833.333333... kWh per 10-min step
ETA_C = 0.90
ETA_D = 0.90
INV_ETA_D = 1.0 / ETA_D
EMG_MULT = 5.0
ADJ_UP_MULT = 1.5
ADJ_DN_MULT = 0.5
BLOCK_SLOTS = 24  # 4 hours = 24 x 10-min slots
BLOCK_MAX_KWH = BLOCK_SLOTS * U_MAX  # 20000.0 kWh per 4h block

EVAL_START_DATE = dt.date(2025, 2, 1)
EVAL_END_DATE = dt.date(2025, 12, 31)
N_EVAL_DAYS = (EVAL_END_DATE - EVAL_START_DATE).days + 1  # 334

SPECIFIED_DATES = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]
TABLE1_SLOTS = [
    ("10:00-10:10", 59),
    ("12:00-12:10", 71),
    ("14:00-14:10", 83),
    ("16:00-16:10", 95),
    ("18:00-18:10", 107),
    ("20:00-20:10", 119),
]
BLOCK_DEFS = [
    ("0:00-4:00", 0, 24),
    ("4:00-8:00", 24, 48),
    ("8:00-12:00", 48, 72),
    ("12:00-16:00", 72, 96),
    ("16:00-20:00", 96, 120),
    ("20:00-24:00", 120, 144),
]

EMG_TOL_KWH = 1e-6
NUMERIC_TOL = 1e-4
METRICS_TOL = 1e-3


# ------------------------------------------------------------------------------
# Audit Report Collector
# ------------------------------------------------------------------------------
class AuditBook:
    def __init__(self, label: str) -> None:
        self.label = label
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.checks_passed: int = 0
        self.stats: Dict[str, Any] = {}

    def ok(self) -> None:
        self.checks_passed += 1

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def check(self, cond: bool, err_msg: str) -> bool:
        if cond:
            self.checks_passed += 1
            return True
        self.errors.append(err_msg)
        return False


# ------------------------------------------------------------------------------
# Generic Excel & Date Helpers (Independent)
# ------------------------------------------------------------------------------
def norm_date_str(val: Any) -> Optional[str]:
    if isinstance(val, dt.datetime):
        return val.date().strftime("%Y-%m-%d")
    if isinstance(val, dt.date):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, str):
        s = val.strip().replace(".", "-").replace("/", "-")
        parts = s.split("-")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            return f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"
    return None


def norm_header_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, dt.time):
        return f"{val.hour}:{val.minute:02d}"
    if isinstance(val, dt.datetime):
        return f"{val.hour}:{val.minute:02d}"
    return str(val).strip()


def as_float(val: Any, ctx: str, book: AuditBook) -> float:
    if val is None:
        book.err(f"{ctx}: unexpected None/empty numeric cell")
        return float("nan")
    if isinstance(val, bool):
        book.err(f"{ctx}: unexpected boolean cell {val!r}")
        return float("nan")
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("="):
            book.err(f"{ctx}: un-evaluated formula string {s!r}")
            return float("nan")
        if s.startswith("#"):
            book.err(f"{ctx}: Excel formula error {s!r}")
            return float("nan")
        try:
            x = float(s)
        except ValueError:
            book.err(f"{ctx}: non-numeric string {s!r}")
            return float("nan")
    elif isinstance(val, (int, float, np.number)):
        x = float(val)
    else:
        book.err(f"{ctx}: unsupported numeric cell type {type(val).__name__}: {val!r}")
        return float("nan")
    if not math.isfinite(x):
        book.err(f"{ctx}: non-finite number {x}")
    return x


def expected_slot_label(slot: int) -> str:
    """Slot 0 -> '0:10-0:20', ..., Slot 142 -> '23:50-0:00+1', Slot 143 -> '0:00-0:10+1'."""
    if slot == 41:
        # Preserve official 附件5 template verbatim typo ('7:0-7:10')
        return "7:0-7:10"
    if slot == 142:
        return "23:50-0:00+1"
    if slot == 143:
        return "0:00-0:10+1"
    m0 = (slot + 1) * 10
    m1 = (slot + 2) * 10
    return f"{m0 // 60}:{m0 % 60:02d}-{m1 // 60}:{m1 % 60:02d}"


def slot_time_hm(slot_idx: int) -> str:
    """0..144 boundary index -> '0:00' .. '24:00' (start time of slot `slot_idx`)."""
    total_min = slot_idx * 10
    h, m = divmod(total_min, 60)
    return f"{h}:{m:02d}"


def parse_hhmm_to_slot(hm: str) -> Optional[int]:
    s = hm.strip()
    if ":" not in s:
        return None
    parts = s.split(":")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    h, m = int(parts[0]), int(parts[1])
    if m % 10 != 0 or m >= 60:
        return None
    total_min = h * 60 + m
    if total_min < 0 or total_min > 1440:
        return None
    return total_min // 10


def merge_intervals_independent(emg_144: np.ndarray, tol: float = EMG_TOL_KWH) -> List[Dict[str, Any]]:
    active = np.where(emg_144 > tol)[0]
    if active.size == 0:
        return []
    intervals: List[Dict[str, Any]] = []
    s0 = int(active[0])
    prev = s0
    for idx in active[1:]:
        idx_i = int(idx)
        if idx_i == prev + 1:
            prev = idx_i
        else:
            intervals.append({
                "start_slot": s0,
                "end_slot": prev,
                "time_range": f"{slot_time_hm(s0)}-{slot_time_hm(prev + 1)}",
                "emergency_kwh": float(np.sum(emg_144[s0 : prev + 1])),
            })
            s0 = idx_i
            prev = idx_i
    intervals.append({
        "start_slot": s0,
        "end_slot": prev,
        "time_range": f"{slot_time_hm(s0)}-{slot_time_hm(prev + 1)}",
        "emergency_kwh": float(np.sum(emg_144[s0 : prev + 1])),
    })
    return intervals


# ------------------------------------------------------------------------------
# Raw Data Loader (Directly from 附件/附件1, 2, 4.xlsx — Read-Only)
# ------------------------------------------------------------------------------
def load_raw_attachments() -> Dict[str, Any]:
    eval_dates = [(EVAL_START_DATE + dt.timedelta(days=k)).strftime("%Y-%m-%d") for k in range(N_EVAL_DAYS)]
    eval_date_set = set(eval_dates)

    # --- 附件1.xlsx ---
    wb1 = openpyxl.load_workbook(ATT_DIR / "附件1.xlsx", read_only=True, data_only=True)
    ws1 = wb1.active
    rows1 = list(ws1.iter_rows(values_only=True))
    wb1.close()
    assert len(rows1) == 145, f"附件1.xlsx expected 145 rows, got {len(rows1)}"
    att1_price = np.zeros(T_SLOTS, dtype=float)
    att1_load_kw = np.zeros(T_SLOTS, dtype=float)
    att1_pv_kw = np.zeros(T_SLOTS, dtype=float)
    for t in range(T_SLOTS):
        r = rows1[t + 1]
        att1_price[t] = float(r[1])
        att1_load_kw[t] = float(r[2])
        pv_val = float(r[3])
        att1_pv_kw[t] = max(0.0, pv_val)

    # --- 附件2.xlsx ---
    wb2 = openpyxl.load_workbook(ATT_DIR / "附件2.xlsx", read_only=True, data_only=True)

    def read_date_matrix(ws, clip_nonneg: bool = False) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i == 0:
                assert len(row) >= 145, f"Expected >= 145 cols, got {len(row)}"
                continue
            d_str = norm_date_str(row[0])
            if d_str in eval_date_set:
                arr = np.array([float(v) for v in row[1 : 1 + T_SLOTS]], dtype=float)
                if clip_nonneg:
                    arr = np.maximum(0.0, arr)
                out[d_str] = arr
        return out

    load_map = read_date_matrix(wb2["小区负载"], clip_nonneg=False)
    pv_map = read_date_matrix(wb2["光伏发电实际功率"], clip_nonneg=True)
    wb2.close()

    # --- 附件4.xlsx ---
    wb4 = openpyxl.load_workbook(ATT_DIR / "附件4.xlsx", read_only=True, data_only=True)
    price_map = read_date_matrix(wb4.active, clip_nonneg=False)
    wb4.close()

    for name, mp in [("附件2 小区负载", load_map), ("附件2 光伏", pv_map), ("附件4 电价", price_map)]:
        missing = [d for d in eval_dates if d not in mp]
        assert not missing, f"{name} missing eval dates: {missing[:5]}"

    load_kwh = np.vstack([load_map[d] for d in eval_dates]) * DT
    pv_kwh = np.vstack([pv_map[d] for d in eval_dates]) * DT
    price_rt = np.vstack([price_map[d] for d in eval_dates])

    return {
        "eval_dates": eval_dates,
        "date_to_eval_idx": {d: i for i, d in enumerate(eval_dates)},
        "att1_price": att1_price,
        "att1_load_kwh": att1_load_kw * DT,
        "att1_pv_kwh": att1_pv_kw * DT,
        "load_kwh": load_kwh,
        "pv_kwh": pv_kwh,
        "price_rt": price_rt,
    }


# ------------------------------------------------------------------------------
# Audit 1: Problem 1 (result1.xlsx)
# ------------------------------------------------------------------------------
def audit_problem1(target_dir: Path, raw: Dict[str, Any], metrics: Dict[str, Any]) -> AuditBook:
    book = AuditBook("result1.xlsx")
    res_path = target_dir / "result1.xlsx"
    tpl_path = TPL_DIR / "result1.xlsx"
    if not book.check(res_path.exists(), f"Missing file {res_path}"):
        return book

    wb_tpl = openpyxl.load_workbook(tpl_path, read_only=True, data_only=False)
    wb_res = openpyxl.load_workbook(res_path, read_only=True, data_only=False)

    # 1. Sheet names match template 100%
    book.check(
        wb_res.sheetnames == wb_tpl.sheetnames,
        f"Sheet names mismatch: got {wb_res.sheetnames}, expected {wb_tpl.sheetnames}",
    )

    # 2. 计划购电量 schema & values
    ws1_tpl = list(wb_tpl["计划购电量"].iter_rows(values_only=True))
    ws1_res = list(wb_res["计划购电量"].iter_rows(values_only=True))
    book.check(len(ws1_res) == len(ws1_tpl) == 145, f"计划购电量 row count {len(ws1_res)} != 145")
    book.check(
        [norm_header_cell(x) for x in ws1_res[0]] == [norm_header_cell(x) for x in ws1_tpl[0]],
        f"计划购电量 header mismatch: {ws1_res[0]} vs {ws1_tpl[0]}",
    )

    p = np.zeros(T_SLOTS, dtype=float)
    for t in range(T_SLOTS):
        r_res = ws1_res[t + 1]
        r_tpl = ws1_tpl[t + 1]
        book.check(len(r_res) == 2, f"计划购电量 row {t+2} col count {len(r_res)} != 2")
        book.check(
            norm_header_cell(r_res[0]) == norm_header_cell(r_tpl[0]),
            f"计划购电量 row {t+2} time label {r_res[0]!r} != {r_tpl[0]!r}",
        )
        p[t] = as_float(r_res[1], f"计划购电量!B{t+2}", book)
        if math.isfinite(p[t]):
            book.check(p[t] >= -1e-9, f"计划购电量 slot {t} negative purchase {p[t]}")
    p = np.maximum(0.0, p)

    # 3. 充放电量 schema & values
    ws2_tpl = list(wb_tpl["充放电量"].iter_rows(values_only=True))
    ws2_res = list(wb_res["充放电量"].iter_rows(values_only=True))
    wb_tpl.close()
    wb_res.close()

    book.check(len(ws2_res) == len(ws2_tpl) == 7, f"充放电量 row count {len(ws2_res)} != 7")
    book.check(
        [norm_header_cell(x) for x in ws2_res[0]] == [norm_header_cell(x) for x in ws2_tpl[0]],
        f"充放电量 header mismatch: {ws2_res[0]} vs {ws2_tpl[0]}",
    )
    blk_chg_xl = np.zeros(6, dtype=float)
    blk_dis_xl = np.zeros(6, dtype=float)
    for b in range(6):
        book.check(
            norm_header_cell(ws2_res[b + 1][0]) == norm_header_cell(ws2_tpl[b + 1][0]),
            f"充放电量 block row {b+2} label {ws2_res[b+1][0]!r} != {ws2_tpl[b+1][0]!r}",
        )
        blk_chg_xl[b] = as_float(ws2_res[b + 1][1], f"充放电量!B{b+2}", book)
        blk_dis_xl[b] = as_float(ws2_res[b + 1][2], f"充放电量!C{b+2}", book)
    book.check(norm_header_cell(ws2_res[1][3]) == "0:00", f"充放电量!D2 expected '0:00', got {ws2_res[1][3]!r}")
    book.check(norm_header_cell(ws2_res[2][3]) == "24:00", f"充放电量!D3 expected '24:00', got {ws2_res[2][3]!r}")
    E_0_xl = as_float(ws2_res[1][4], "充放电量!E2", book)
    E_24_xl = as_float(ws2_res[2][4], "充放电量!E3", book)

    book.check(
        E_MIN - 1e-6 <= E_0_xl <= E_MAX + 1e-6,
        f"Problem 1 E_0={E_0_xl:.6f} out of physical bounds [{E_MIN}, {E_MAX}]",
    )
    book.check(
        E_MIN - 1e-6 <= E_24_xl <= E_MAX + 1e-6,
        f"Problem 1 E_24={E_24_xl:.6f} out of physical bounds [{E_MIN}, {E_MAX}]",
    )
    book.check(
        abs(E_24_xl - E_0_xl) < 1e-4,
        f"Problem 1 periodic boundary violated: E_0={E_0_xl:.6f} vs E_24={E_24_xl:.6f}",
    )

    # 3b. Direct macroscopic physical conservation laws on workbook cells (dispatch-agnostic)
    for b, (blk_lbl, _, _) in enumerate(BLOCK_DEFS):
        book.check(
            -1e-9 <= blk_chg_xl[b] <= BLOCK_MAX_KWH + 1e-6,
            f"Problem 1 block {blk_lbl} charge {blk_chg_xl[b]:.6f} out of [0, {BLOCK_MAX_KWH}]",
        )
        book.check(
            -1e-9 <= blk_dis_xl[b] <= BLOCK_MAX_KWH + 1e-6,
            f"Problem 1 block {blk_lbl} discharge {blk_dis_xl[b]:.6f} out of [0, {BLOCK_MAX_KWH}]",
        )
        book.check(
            blk_chg_xl[b] + blk_dis_xl[b] <= BLOCK_MAX_KWH + 1e-6,
            f"Problem 1 block {blk_lbl} combined throughput {blk_chg_xl[b] + blk_dis_xl[b]:.6f} > {BLOCK_MAX_KWH}",
        )
    p1_soc_delta_law = (E_24_xl - E_0_xl) - (
        ETA_C * float(np.sum(blk_chg_xl)) - INV_ETA_D * float(np.sum(blk_dis_xl))
    )
    book.check(
        abs(p1_soc_delta_law) < NUMERIC_TOL,
        f"Problem 1 daily SOC conservation residual {p1_soc_delta_law:.6f} != 0",
    )
    p1_4h_socs = E_0_xl + np.cumsum(ETA_C * blk_chg_xl - INV_ETA_D * blk_dis_xl)
    book.check(
        bool(np.all((p1_4h_socs >= E_MIN - 1e-4) & (p1_4h_socs <= E_MAX + 1e-4))),
        f"Problem 1 4h-boundary SOCs out of [{E_MIN}, {E_MAX}]: [{np.min(p1_4h_socs):.4f}, {np.max(p1_4h_socs):.4f}]",
    )

    # 4. Independent 10-min step-by-step physical replay (144 slots)
    load_kwh = raw["att1_load_kwh"]
    pv_kwh = raw["att1_pv_kwh"]
    price = raw["att1_price"]

    uc = np.zeros(T_SLOTS)
    ud = np.zeros(T_SLOTS)
    curt = np.zeros(T_SLOTS)
    emg = np.zeros(T_SLOTS)
    E_arr = np.zeros(T_SLOTS)
    e_curr = float(E_0_xl)

    max_supply_deficit = 0.0
    max_power_kw = 0.0
    min_soc = e_curr
    max_soc = e_curr

    for t in range(T_SLOTS):
        net = p[t] + pv_kwh[t] - load_kwh[t]
        if net >= -1e-12:
            s_pos = max(0.0, net)
            c_cap = min(U_MAX, max(0.0, (E_MAX - e_curr) / ETA_C))
            c_t = min(s_pos, c_cap)
            uc[t] = c_t
            curt[t] = max(0.0, s_pos - c_t)
            e_next = e_curr + ETA_C * c_t
        else:
            deficit = -net
            d_cap = min(U_MAX, max(0.0, ETA_D * (e_curr - E_MIN)))
            d_t = min(deficit, d_cap)
            ud[t] = d_t
            emg[t] = max(0.0, deficit - d_t)
            e_next = e_curr - d_t * INV_ETA_D

        supply = p[t] + pv_kwh[t] + ud[t] - uc[t] - curt[t]
        max_supply_deficit = max(max_supply_deficit, load_kwh[t] - supply)
        max_power_kw = max(max_power_kw, uc[t] / DT, ud[t] / DT)
        min_soc = min(min_soc, e_next)
        max_soc = max(max_soc, e_next)
        e_curr = e_next
        E_arr[t] = e_curr

    book.check(max_supply_deficit < 1e-6, f"Problem 1 supply < load deficit: {max_supply_deficit}")
    book.check(np.sum(emg) < 1e-6, f"Problem 1 unexpected emergency purchase: {np.sum(emg)} kWh")
    book.check(min_soc >= E_MIN - 1e-6, f"Problem 1 min SOC {min_soc:.4f} < {E_MIN}")
    book.check(max_soc <= E_MAX + 1e-6, f"Problem 1 max SOC {max_soc:.4f} > {E_MAX}")
    book.check(max_power_kw <= P_MAX_KW + 1e-6, f"Problem 1 max power {max_power_kw:.4f} kW > {P_MAX_KW}")
    book.check(abs(e_curr - E_24_xl) < NUMERIC_TOL, f"Problem 1 replayed E_144={e_curr:.6f} != workbook E_24={E_24_xl:.6f}")

    # 5. Block charge/discharge reconciliation
    max_blk_diff = 0.0
    for b, (_, s0, s1) in enumerate(BLOCK_DEFS):
        c_sim = float(np.sum(uc[s0:s1]))
        d_sim = float(np.sum(ud[s0:s1]))
        max_blk_diff = max(max_blk_diff, abs(c_sim - blk_chg_xl[b]), abs(d_sim - blk_dis_xl[b]))
    book.check(max_blk_diff < NUMERIC_TOL, f"Problem 1 4h block mismatch max={max_blk_diff:.6f}")

    # 6. Macroscopic bus balance, financial formula & metrics.json parity
    p1_daily_bus_surplus = float(
        np.sum(p) + np.sum(pv_kwh) + np.sum(blk_dis_xl) - np.sum(blk_chg_xl) - np.sum(load_kwh)
    )
    book.check(
        p1_daily_bus_surplus >= -NUMERIC_TOL,
        f"Problem 1 macroscopic daily supply < load: surplus={p1_daily_bus_surplus:.6f}",
    )
    tot_kwh = float(np.sum(p))
    tot_cost = float(np.dot(price, p))
    book.check(
        math.isfinite(tot_cost) and tot_cost >= -1e-9,
        f"Problem 1 invalid total cost {tot_cost}",
    )

    m1 = metrics["problem1"]["option_1A_main"]
    book.check(abs(tot_kwh - m1["total_purchase_kwh"]) < METRICS_TOL, "P1 total_purchase_kwh vs metrics.json mismatch")
    book.check(abs(tot_cost - m1["total_cost_yuan"]) < METRICS_TOL, "P1 total_cost_yuan vs metrics.json mismatch")
    book.check(abs(E_0_xl - m1["E_0_kwh"]) < METRICS_TOL, "P1 E_0_kwh vs metrics.json mismatch")
    book.check(abs(E_24_xl - m1["E_144_kwh"]) < METRICS_TOL, "P1 E_144_kwh vs metrics.json mismatch")
    for lbl, slot_idx in TABLE1_SLOTS:
        book.check(
            abs(p[slot_idx] - m1["table1_purchase"]["slots_kwh"][lbl]) < METRICS_TOL,
            f"P1 Table1 slot {lbl} mismatch vs metrics.json",
        )
    for b, (lbl, _, _) in enumerate(BLOCK_DEFS):
        book.check(
            abs(blk_chg_xl[b] - m1["table2_storage"]["blocks"][lbl]["charge_kwh"]) < METRICS_TOL,
            f"P1 Table2 block {lbl} charge mismatch vs metrics.json",
        )
        book.check(
            abs(blk_dis_xl[b] - m1["table2_storage"]["blocks"][lbl]["discharge_kwh"]) < METRICS_TOL,
            f"P1 Table2 block {lbl} discharge mismatch vs metrics.json",
        )

    book.stats = {
        "E_0_kwh": round(E_0_xl, 4),
        "E_24_kwh": round(e_curr, 4),
        "total_purchase_kwh": round(tot_kwh, 4),
        "total_cost_yuan": round(tot_cost, 4),
        "max_block_diff_kwh": max_blk_diff,
        "max_power_kw": round(max_power_kw, 4),
        "min_soc_kwh": round(min_soc, 4),
        "max_soc_kwh": round(max_soc, 4),
        "curtailment_kwh": float(np.sum(curt)),
    }
    return book


# ------------------------------------------------------------------------------
# Audit 2–4: Multi-Day Workbooks (result2, result3, result4-2, result4-3)
# ------------------------------------------------------------------------------
def audit_multiday_workbook(
    filename: str,
    has_adj: bool,
    fluctuating_price: bool,
    metrics_prob: Dict[str, Any],
    target_dir: Path,
    raw: Dict[str, Any],
) -> AuditBook:
    book = AuditBook(filename)
    res_path = target_dir / filename
    tpl_path = TPL_DIR / filename
    if not book.check(res_path.exists(), f"Missing file {res_path}"):
        return book

    wb_tpl = openpyxl.load_workbook(tpl_path, read_only=True, data_only=False)
    wb_res = openpyxl.load_workbook(res_path, read_only=True, data_only=False)

    # 1. Exact sheet names match template
    book.check(
        wb_res.sheetnames == wb_tpl.sheetnames,
        f"Sheet names mismatch: {wb_res.sheetnames} vs template {wb_tpl.sheetnames}",
    )

    eval_dates: List[str] = raw["eval_dates"]
    price_mat = raw["price_rt"] if fluctuating_price else np.tile(raw["att1_price"], (N_EVAL_DAYS, 1))
    load_kwh_mat = raw["load_kwh"]
    pv_kwh_mat = raw["pv_kwh"]

    expected_slot_headers = [expected_slot_label(t) for t in range(T_SLOTS)]

    def parse_purchase_sheet(sheet_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ws_t = list(wb_tpl[sheet_name].iter_rows(values_only=True))
        ws_r = list(wb_res[sheet_name].iter_rows(values_only=True))
        book.check(len(ws_r) == len(ws_t) == N_EVAL_DAYS + 1, f"{sheet_name} rows={len(ws_r)} != 335")
        hdr_r = [norm_header_cell(x) for x in ws_r[0]]
        hdr_t = [norm_header_cell(x) for x in ws_t[0]]
        book.check(len(hdr_r) == len(hdr_t) == 147, f"{sheet_name} cols={len(hdr_r)} != 147")
        book.check(hdr_r == hdr_t, f"{sheet_name} header mismatch vs template")
        book.check(hdr_r[1:145] == expected_slot_headers, f"{sheet_name} slot headers deviate from 0:10-0:20..0:00-0:10+1")

        mat = np.zeros((N_EVAL_DAYS, T_SLOTS), dtype=float)
        day_sum = np.zeros(N_EVAL_DAYS, dtype=float)
        day_cost = np.zeros(N_EVAL_DAYS, dtype=float)
        for d in range(N_EVAL_DAYS):
            row = ws_r[d + 1]
            d_str = norm_date_str(row[0])
            book.check(d_str == eval_dates[d], f"{sheet_name} row {d+2} date {row[0]!r} != {eval_dates[d]}")
            vals = [as_float(row[1 + t], f"{sheet_name}!r{d+2}c{t+2}", book) for t in range(T_SLOTS)]
            arr = np.array(vals, dtype=float)
            if np.any(arr < -1e-9):
                book.err(f"{sheet_name} {eval_dates[d]} has negative purchase min={np.min(arr)}")
            mat[d] = np.maximum(0.0, arr)
            day_sum[d] = as_float(row[145], f"{sheet_name}!row{d+2}_sum", book)
            day_cost[d] = as_float(row[146], f"{sheet_name}!row{d+2}_cost", book)
        return mat, day_sum, day_cost

    # 2. Parse 计划购电量 (& 调整购电量) + verify row sum & billing formulas
    p_mat, p_sum_xl, p_cost_xl = parse_purchase_sheet("计划购电量")
    max_plan_sum_diff = float(np.max(np.abs(np.sum(p_mat, axis=1) - p_sum_xl)))
    p_cost_calc = np.sum(price_mat * p_mat, axis=1)
    max_plan_cost_diff = float(np.max(np.abs(p_cost_calc - p_cost_xl)))
    book.check(max_plan_sum_diff < NUMERIC_TOL, f"计划购电量 daily sum diff max={max_plan_sum_diff:.6f}")
    book.check(max_plan_cost_diff < NUMERIC_TOL, f"计划购电量 daily cost diff max={max_plan_cost_diff:.6f}")

    if has_adj:
        q_mat, q_sum_xl, q_cost_xl = parse_purchase_sheet("调整购电量")
        max_adj_sum_diff = float(np.max(np.abs(np.sum(q_mat, axis=1) - q_sum_xl)))
        # Independent piecewise billing cross-check using BOTH algebraic forms
        d_plus = np.maximum(0.0, q_mat - p_mat)
        d_minus = np.maximum(0.0, p_mat - q_mat)
        adj_cost_form1 = np.sum(price_mat * p_mat + ADJ_UP_MULT * price_mat * d_plus - ADJ_DN_MULT * price_mat * d_minus, axis=1)
        adj_cost_form2 = np.sum(
            np.where(
                q_mat < p_mat,
                price_mat * q_mat + 0.5 * price_mat * (p_mat - q_mat),
                price_mat * p_mat + 1.5 * price_mat * (q_mat - p_mat),
            ),
            axis=1,
        )
        book.check(np.max(np.abs(adj_cost_form1 - adj_cost_form2)) < 1e-8, "Billing piecewise equivalence failed")
        max_adj_cost_diff = float(np.max(np.abs(adj_cost_form1 - q_cost_xl)))
        book.check(max_adj_sum_diff < NUMERIC_TOL, f"调整购电量 daily sum diff max={max_adj_sum_diff:.6f}")
        book.check(max_adj_cost_diff < NUMERIC_TOL, f"调整购电量 daily cost diff max={max_adj_cost_diff:.6f}")
        exec_mat = q_mat
        sheet_cost_day = adj_cost_form1
    else:
        max_adj_sum_diff = 0.0
        max_adj_cost_diff = 0.0
        exec_mat = p_mat
        sheet_cost_day = p_cost_calc

    # 3. Parse 充放电量 sheet (334 days x 6 rows + 1 header = 2005 rows)
    ws_stor_t = list(wb_tpl["充放电量"].iter_rows(values_only=True))
    ws_stor_r = list(wb_res["充放电量"].iter_rows(values_only=True))
    book.check(len(ws_stor_r) == 1 + 6 * N_EVAL_DAYS, f"充放电量 row count {len(ws_stor_r)} != {1 + 6 * N_EVAL_DAYS}")
    book.check(
        [norm_header_cell(x) for x in ws_stor_r[0]] == [norm_header_cell(x) for x in ws_stor_t[0]],
        f"充放电量 header mismatch: {ws_stor_r[0]} vs {ws_stor_t[0]}",
    )

    blk_chg_xl = np.zeros((N_EVAL_DAYS, 6), dtype=float)
    blk_dis_xl = np.zeros((N_EVAL_DAYS, 6), dtype=float)
    E0_xl = np.zeros(N_EVAL_DAYS, dtype=float)
    E24_xl = np.zeros(N_EVAL_DAYS, dtype=float)

    for d in range(N_EVAL_DAYS):
        r0 = 1 + 6 * d
        row0 = ws_stor_r[r0]
        row1 = ws_stor_r[r0 + 1]
        book.check(norm_date_str(row0[0]) == eval_dates[d], f"充放电量 day {d} row {r0+1} date {row0[0]!r} != {eval_dates[d]}")
        book.check(norm_header_cell(row0[4]) == "0:00", f"充放电量 row {r0+1} time label expected '0:00', got {row0[4]!r}")
        book.check(norm_header_cell(row1[4]) == "24:00", f"充放电量 row {r0+2} time label expected '24:00', got {row1[4]!r}")
        E0_xl[d] = as_float(row0[5], f"充放电量!F{r0+1}", book)
        E24_xl[d] = as_float(row1[5], f"充放电量!F{r0+2}", book)
        for b, (blk_lbl, _, _) in enumerate(BLOCK_DEFS):
            rb = ws_stor_r[r0 + b]
            book.check(norm_header_cell(rb[1]) == blk_lbl, f"充放电量 row {r0+b+1} block label {rb[1]!r} != {blk_lbl!r}")
            if b > 0:
                book.check(rb[0] is None, f"充放电量 row {r0+b+1} col A should be blank, got {rb[0]!r}")
            if b >= 2:
                book.check(rb[4] is None and rb[5] is None, f"充放电量 row {r0+b+1} cols E/F should be blank")
            blk_chg_xl[d, b] = as_float(rb[2], f"充放电量!C{r0+b+1}", book)
            blk_dis_xl[d, b] = as_float(rb[3], f"充放电量!D{r0+b+1}", book)

    # Inter-day SOC continuity & direct macroscopic storage conservation from Excel
    interday_diff = np.abs(E0_xl[1:] - E24_xl[:-1])
    max_interday_diff = float(np.max(interday_diff)) if interday_diff.size else 0.0
    book.check(max_interday_diff < 1e-6, f"Inter-day SOC discontinuity max |E_{{d,0}}-E_{{d-1,24}}| = {max_interday_diff}")
    book.check(float(np.min(E0_xl)) >= E_MIN - 1e-6 and float(np.max(E0_xl)) <= E_MAX + 1e-6, "E0 out of [1200, 10800]")
    book.check(float(np.min(E24_xl)) >= E_MIN - 1e-6 and float(np.max(E24_xl)) <= E_MAX + 1e-6, "E24 out of [1200, 10800]")
    book.check(
        float(np.min(blk_chg_xl)) >= -1e-9 and float(np.max(blk_chg_xl)) <= BLOCK_MAX_KWH + 1e-6,
        f"4h block charge out of [0, {BLOCK_MAX_KWH}]",
    )
    book.check(
        float(np.min(blk_dis_xl)) >= -1e-9 and float(np.max(blk_dis_xl)) <= BLOCK_MAX_KWH + 1e-6,
        f"4h block discharge out of [0, {BLOCK_MAX_KWH}]",
    )
    book.check(
        float(np.max(blk_chg_xl + blk_dis_xl)) <= BLOCK_MAX_KWH + 1e-6,
        f"4h block combined charge+discharge exceeds {BLOCK_MAX_KWH}",
    )
    daily_soc_law_resid = (E24_xl - E0_xl) - (
        ETA_C * np.sum(blk_chg_xl, axis=1) - INV_ETA_D * np.sum(blk_dis_xl, axis=1)
    )
    max_soc_law_resid = float(np.max(np.abs(daily_soc_law_resid)))
    book.check(
        max_soc_law_resid < NUMERIC_TOL,
        f"Workbook daily SOC conservation law violated: max residual={max_soc_law_resid:.6f}",
    )
    socs_4h_mat = E0_xl[:, None] + np.cumsum(ETA_C * blk_chg_xl - INV_ETA_D * blk_dis_xl, axis=1)
    book.check(
        float(np.min(socs_4h_mat)) >= E_MIN - 1e-4 and float(np.max(socs_4h_mat)) <= E_MAX + 1e-4,
        f"Workbook 4h-boundary SOCs out of [{E_MIN}, {E_MAX}]: [{np.min(socs_4h_mat):.4f}, {np.max(socs_4h_mat):.4f}]",
    )

    # 4. Full 334 x 144 = 48,096-slot step-by-step physical replay
    uc_sim = np.zeros((N_EVAL_DAYS, T_SLOTS), dtype=float)
    ud_sim = np.zeros((N_EVAL_DAYS, T_SLOTS), dtype=float)
    emg_sim = np.zeros((N_EVAL_DAYS, T_SLOTS), dtype=float)
    curt_sim = np.zeros((N_EVAL_DAYS, T_SLOTS), dtype=float)
    E_end_sim = np.zeros(N_EVAL_DAYS, dtype=float)

    e_curr = float(E0_xl[0])
    min_soc_all = e_curr
    max_soc_all = e_curr
    max_pow_kw = 0.0
    max_supply_deficit = 0.0
    max_e24_replay_diff = 0.0
    max_blk_replay_diff = 0.0

    for d in range(N_EVAL_DAYS):
        # Verify continuous cross-day state equals workbook E0_xl[d]
        book.check(
            abs(e_curr - E0_xl[d]) < NUMERIC_TOL,
            f"{eval_dates[d]} continuous replay E_start={e_curr:.6f} != workbook E0={E0_xl[d]:.6f}",
        )
        for t in range(T_SLOTS):
            surplus = exec_mat[d, t] + pv_kwh_mat[d, t] - load_kwh_mat[d, t]
            if surplus >= -1e-12:
                s_pos = max(0.0, surplus)
                c_cap = min(U_MAX, max(0.0, (E_MAX - e_curr) / ETA_C))
                c_t = min(s_pos, c_cap)
                uc_sim[d, t] = c_t
                curt_sim[d, t] = max(0.0, s_pos - c_t)
                e_next = e_curr + ETA_C * c_t
            else:
                deficit = -surplus
                d_cap = min(U_MAX, max(0.0, ETA_D * (e_curr - E_MIN)))
                d_t = min(deficit, d_cap)
                ud_sim[d, t] = d_t
                emg_sim[d, t] = max(0.0, deficit - d_t)
                e_next = e_curr - d_t * INV_ETA_D
            e_next_clamped = min(E_MAX, max(E_MIN, e_next))
            # Check e_next didn't breach [E_MIN, E_MAX] beyond floating tolerance
            if e_next < E_MIN - 1e-6 or e_next > E_MAX + 1e-6:
                book.err(f"{eval_dates[d]} slot {t} SOC out of bounds before clamp: {e_next}")
            supply = exec_mat[d, t] + pv_kwh_mat[d, t] + ud_sim[d, t] + emg_sim[d, t] - uc_sim[d, t] - curt_sim[d, t]
            if uc_sim[d, t] > 1e-9 and ud_sim[d, t] > 1e-9:
                book.err(f"{eval_dates[d]} slot {t} simultaneous charge/discharge")
            max_supply_deficit = max(max_supply_deficit, load_kwh_mat[d, t] - supply)
            max_pow_kw = max(max_pow_kw, uc_sim[d, t] / DT, ud_sim[d, t] / DT)
            min_soc_all = min(min_soc_all, e_next_clamped)
            max_soc_all = max(max_soc_all, e_next_clamped)
            e_curr = e_next_clamped

        E_end_sim[d] = e_curr
        max_e24_replay_diff = max(max_e24_replay_diff, abs(e_curr - E24_xl[d]))
        for b, (_, s0, s1) in enumerate(BLOCK_DEFS):
            dc = abs(float(np.sum(uc_sim[d, s0:s1])) - blk_chg_xl[d, b])
            dd = abs(float(np.sum(ud_sim[d, s0:s1])) - blk_dis_xl[d, b])
            max_blk_replay_diff = max(max_blk_replay_diff, dc, dd)

    book.check(max_supply_deficit < 1e-6, f"Supply < load violation max={max_supply_deficit}")
    book.check(min_soc_all >= E_MIN - 1e-6, f"Min SOC {min_soc_all} < {E_MIN}")
    book.check(max_soc_all <= E_MAX + 1e-6, f"Max SOC {max_soc_all} > {E_MAX}")
    book.check(max_pow_kw <= P_MAX_KW + 1e-6, f"Max power {max_pow_kw} kW > {P_MAX_KW}")
    book.check(max_e24_replay_diff < NUMERIC_TOL, f"Replayed E_24 vs workbook max diff={max_e24_replay_diff}")
    book.check(max_blk_replay_diff < NUMERIC_TOL, f"Replayed 4h blocks vs workbook max diff={max_blk_replay_diff}")

    # 5. Parse 紧急购电量 sheet & verify Table 4 interval merging & values
    ws_emg_t = list(wb_tpl["紧急购电量"].iter_rows(values_only=True))
    ws_emg_r = list(wb_res["紧急购电量"].iter_rows(values_only=True))
    wb_tpl.close()
    wb_res.close()

    book.check(len(ws_emg_r) >= 1, "紧急购电量 sheet is empty")
    book.check(
        [norm_header_cell(x) for x in ws_emg_r[0]] == [norm_header_cell(x) for x in ws_emg_t[0]],
        f"紧急购电量 header mismatch: {ws_emg_r[0]} vs {ws_emg_t[0]}",
    )

    xl_events_by_date: Dict[str, List[Tuple[int, int, str, float]]] = {}
    cur_date: Optional[str] = None
    prev_date: Optional[str] = None
    for row_idx in range(1, len(ws_emg_r)):
        row = ws_emg_r[row_idx]
        book.check(len(row) == 3, f"紧急购电量 row {row_idx+1} col count {len(row)} != 3")
        raw_d = row[0]
        if raw_d is not None and str(raw_d).strip() != "":
            d_str = norm_date_str(raw_d)
            book.check(d_str is not None, f"紧急购电量 row {row_idx+1} invalid date {raw_d!r}")
            if d_str is not None:
                book.check(d_str not in xl_events_by_date, f"紧急购电量 duplicate date block {d_str}")
                if prev_date is not None:
                    book.check(d_str > prev_date, f"紧急购电量 date out of order: {prev_date} -> {d_str}")
                cur_date = d_str
                prev_date = d_str
                xl_events_by_date[cur_date] = []
        else:
            book.check(cur_date is not None, f"紧急购电量 row {row_idx+1} missing initial date")

        rng = str(row[1]).strip() if row[1] is not None else ""
        val = as_float(row[2], f"紧急购电量!C{row_idx+1}", book)
        book.check(math.isfinite(val) and val > EMG_TOL_KWH, f"紧急购电量 row {row_idx+1} zero/invalid qty {val}")
        parts = rng.split("-")
        ok_fmt = len(parts) == 2
        s_slot = parse_hhmm_to_slot(parts[0]) if ok_fmt else None
        e_slot = parse_hhmm_to_slot(parts[1]) if ok_fmt else None
        book.check(
            ok_fmt and s_slot is not None and e_slot is not None and s_slot < e_slot,
            f"紧急购电量 row {row_idx+1} bad interval format {rng!r}",
        )
        if cur_date is not None and s_slot is not None and e_slot is not None:
            canon_rng = f"{slot_time_hm(s_slot)}-{slot_time_hm(e_slot)}"
            book.check(rng == canon_rng, f"紧急购电量 row {row_idx+1} non-canonical format {rng!r} vs {canon_rng!r}")
            prev_list = xl_events_by_date[cur_date]
            if prev_list:
                _, prev_end, _, _ = prev_list[-1]
                book.check(
                    s_slot > prev_end,
                    f"紧急购电量 {cur_date}: unmerged/overlapping intervals prev_end={prev_end} next_start={s_slot}",
                )
            prev_list.append((s_slot, e_slot, rng, val))

    # Reconcile every day's workbook events vs replayed emg_sim events
    sim_event_count = 0
    sim_emg_days = 0
    max_emg_ev_diff = 0.0
    for d in range(N_EVAL_DAYS):
        d_str = eval_dates[d]
        sim_evs = merge_intervals_independent(emg_sim[d], tol=EMG_TOL_KWH)
        xl_evs = xl_events_by_date.get(d_str, [])
        if sim_evs:
            sim_emg_days += 1
            sim_event_count += len(sim_evs)
        book.check(
            len(xl_evs) == len(sim_evs),
            f"紧急购电量 {d_str}: workbook has {len(xl_evs)} events, replay has {len(sim_evs)}",
        )
        for ev_x, ev_s in zip(xl_evs, sim_evs):
            book.check(
                ev_x[2] == ev_s["time_range"],
                f"紧急购电量 {d_str}: range {ev_x[2]} != replay {ev_s['time_range']}",
            )
            diff_kwh = abs(ev_x[3] - ev_s["emergency_kwh"])
            max_emg_ev_diff = max(max_emg_ev_diff, diff_kwh)
            book.check(
                diff_kwh < NUMERIC_TOL,
                f"紧急购电量 {d_str} {ev_s['time_range']}: qty {ev_x[3]:.6f} != replay {ev_s['emergency_kwh']:.6f}",
            )

    # Macroscopic daily AC bus energy conservation directly from workbook sheets + raw load/PV
    emg_xl_daily = np.array(
        [
            sum(ev[3] for ev in xl_events_by_date.get(eval_dates[d], []))
            for d in range(N_EVAL_DAYS)
        ],
        dtype=float,
    )
    macro_bus_surplus_daily = (
        np.sum(exec_mat + pv_kwh_mat - load_kwh_mat, axis=1)
        + emg_xl_daily
        + np.sum(blk_dis_xl, axis=1)
        - np.sum(blk_chg_xl, axis=1)
    )
    book.check(
        float(np.min(macro_bus_surplus_daily)) >= -NUMERIC_TOL,
        f"Macroscopic workbook daily supply < load: min surplus={float(np.min(macro_bus_surplus_daily)):.6f}",
    )

    # 6. Full-year & 4 specified dates parity vs results/metrics.json
    emg_cost_day = np.sum(EMG_MULT * price_mat * emg_sim, axis=1)
    actual_total_cost = float(np.sum(sheet_cost_day + emg_cost_day))
    plan_purchase_kwh = float(np.sum(p_mat))
    exec_purchase_kwh = float(np.sum(exec_mat))
    emergency_kwh = float(np.sum(emg_sim))
    curtailment_kwh = float(np.sum(curt_sim))
    total_charge_kwh = float(np.sum(uc_sim))
    total_discharge_kwh = float(np.sum(ud_sim))
    plan_cost_yuan = float(np.sum(p_cost_calc))
    adj_sheet_cost_yuan = float(np.sum(sheet_cost_day))
    emergency_cost_yuan = float(np.sum(emg_cost_day))

    es = metrics_prob["eval_summary"]
    parity_checks = [
        ("E_start_first_day_kwh", float(E0_xl[0])),
        ("E_end_last_day_kwh", float(E24_xl[-1])),
        ("plan_purchase_kwh", plan_purchase_kwh),
        ("exec_purchase_kwh", exec_purchase_kwh),
        ("emergency_kwh", emergency_kwh),
        ("plan_cost_yuan", plan_cost_yuan),
        ("adj_sheet_cost_yuan", adj_sheet_cost_yuan),
        ("emergency_cost_yuan", emergency_cost_yuan),
        ("actual_total_cost_yuan", actual_total_cost),
        ("curtailment_kwh", curtailment_kwh),
        ("total_charge_kwh", total_charge_kwh),
        ("total_discharge_kwh", total_discharge_kwh),
    ]
    max_metrics_diff = 0.0
    for key, val in parity_checks:
        d_val = abs(val - float(es[key]))
        max_metrics_diff = max(max_metrics_diff, d_val)
        book.check(
            d_val < METRICS_TOL,
            f"metrics.json eval_summary.{key}={es[key]} vs independent audit={val} (diff={d_val})",
        )
    book.check(sim_event_count == int(es["emergency_event_count"]), f"emergency_event_count {sim_event_count} != {es['emergency_event_count']}")
    book.check(sim_emg_days == int(es["emergency_days"]), f"emergency_days {sim_emg_days} != {es['emergency_days']}")

    # 4 Specified Dates check (Tables 1-3)
    d2idx = raw["date_to_eval_idx"]
    for sd in SPECIFIED_DATES:
        d = d2idx[sd]
        sd_m = metrics_prob["specified_dates"][sd]
        t1 = sd_m["table1_display_purchase"]
        for lbl, slot_idx in TABLE1_SLOTS:
            d_v = abs(float(exec_mat[d, slot_idx]) - float(t1["slots_kwh"][lbl]))
            max_metrics_diff = max(max_metrics_diff, d_v)
            book.check(d_v < METRICS_TOL, f"{sd} Table1 {lbl} mismatch: diff={d_v}")
        book.check(abs(float(np.sum(exec_mat[d])) - float(t1["total_purchase_kwh"])) < METRICS_TOL, f"{sd} Table1 sum mismatch")
        book.check(abs(float(sheet_cost_day[d]) - float(t1["sheet_cost_yuan"])) < METRICS_TOL, f"{sd} Table1 sheet cost mismatch")
        book.check(abs(float(emg_cost_day[d]) - float(t1["emergency_cost_yuan"])) < METRICS_TOL, f"{sd} Table1 emg cost mismatch")

        t2 = sd_m["table2_storage"]
        book.check(abs(float(E0_xl[d]) - float(t2["E_00_kwh"])) < METRICS_TOL, f"{sd} Table2 E00 mismatch")
        book.check(abs(float(E24_xl[d]) - float(t2["E_24_kwh"])) < METRICS_TOL, f"{sd} Table2 E24 mismatch")
        for b, (blk_lbl, _, _) in enumerate(BLOCK_DEFS):
            book.check(
                abs(float(blk_chg_xl[d, b]) - float(t2["blocks"][blk_lbl]["charge_kwh"])) < METRICS_TOL,
                f"{sd} Table2 {blk_lbl} charge mismatch",
            )
            book.check(
                abs(float(blk_dis_xl[d, b]) - float(t2["blocks"][blk_lbl]["discharge_kwh"])) < METRICS_TOL,
                f"{sd} Table2 {blk_lbl} discharge mismatch",
            )

        t3 = sd_m["table3_emergency"]
        xl_evs = xl_events_by_date.get(sd, [])
        book.check(len(xl_evs) == len(t3["intervals"]), f"{sd} Table3 event count mismatch")
        for ev_x, ev_m in zip(xl_evs, t3["intervals"]):
            book.check(ev_x[2] == ev_m["time_range"], f"{sd} Table3 range mismatch")
            book.check(abs(ev_x[3] - float(ev_m["emergency_kwh"])) < METRICS_TOL, f"{sd} Table3 qty mismatch")

    book.stats = {
        "n_days": N_EVAL_DAYS,
        "plan_purchase_kwh": round(plan_purchase_kwh, 2),
        "exec_purchase_kwh": round(exec_purchase_kwh, 2),
        "emergency_kwh": round(emergency_kwh, 2),
        "emergency_events": sim_event_count,
        "emergency_days": sim_emg_days,
        "plan_cost_yuan": round(plan_cost_yuan, 2),
        "adj_sheet_cost_yuan": round(adj_sheet_cost_yuan, 2),
        "emergency_cost_yuan": round(emergency_cost_yuan, 2),
        "actual_total_cost_yuan": round(actual_total_cost, 2),
        "max_interday_soc_diff_kwh": max_interday_diff,
        "max_e24_replay_diff_kwh": max_e24_replay_diff,
        "max_block_replay_diff_kwh": max_blk_replay_diff,
        "max_power_kw": round(max_pow_kw, 4),
        "min_soc_kwh": round(min_soc_all, 4),
        "max_soc_kwh": round(max_soc_all, 4),
        "max_emg_event_diff_kwh": max_emg_ev_diff,
        "max_metrics_diff": max_metrics_diff,
    }
    return book


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Physical, Billing & Schema Audit")
    parser.add_argument(
        "--target-dir",
        type=str,
        default="results",
        help="Directory containing result1.xlsx..result4-3.xlsx (default: results)",
    )
    args = parser.parse_args()
    target_dir = (ROOT / args.target_dir).resolve() if not Path(args.target_dir).is_absolute() else Path(args.target_dir)

    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    meta_soc = metrics.get("metadata", {}).get("cold_start_init_soc_kwh")
    assert meta_soc is None or abs(float(meta_soc) - E_INIT_JAN1) < 1e-6, (
        f"Cold-start initial SOC {meta_soc} != {E_INIT_JAN1}"
    )

    raw = load_raw_attachments()

    books: List[AuditBook] = [
        audit_problem1(target_dir, raw, metrics),
        audit_multiday_workbook("result2.xlsx", False, False, metrics["problem2"], target_dir, raw),
        audit_multiday_workbook("result3.xlsx", True, False, metrics["problem3"], target_dir, raw),
        audit_multiday_workbook("result4-2.xlsx", False, True, metrics["problem4"]["p4_2"], target_dir, raw),
        audit_multiday_workbook("result4-3.xlsx", True, True, metrics["problem4"]["p4_3"], target_dir, raw),
    ]

    total_errors = sum(len(b.errors) for b in books)
    total_warnings = sum(len(b.warnings) for b in books)
    total_checks = sum(b.checks_passed for b in books)

    try:
        rel_target = target_dir.relative_to(ROOT).as_posix()
    except ValueError:
        rel_target = target_dir.name

    print(f"INDEPENDENT AUDIT REPORT (target_dir={rel_target})")
    print()
    for b in books:
        status = "PASS" if len(b.errors) == 0 else "FAIL"
        print(f"[{status}] {b.label:14s} | checks_passed={b.checks_passed:6d} | errors={len(b.errors)} | warnings={len(b.warnings)}")
        for k, v in b.stats.items():
            print(f"    {k}: {v}")
        for w in b.warnings[:10]:
            print(f"    WARNING: {w}")
        for e in b.errors[:15]:
            print(f"    ERROR: {e}")

    print()
    print(f"SUMMARY: total_checks_passed={total_checks}, total_errors={total_errors}, total_warnings={total_warnings}")
    print()

    report = {
        "target_dir": rel_target,
        "total_checks_passed": total_checks,
        "total_errors": total_errors,
        "total_warnings": total_warnings,
        "workbooks": {
            b.label: {
                "status": "PASS" if len(b.errors) == 0 else "FAIL",
                "checks_passed": b.checks_passed,
                "errors": b.errors,
                "warnings": b.warnings,
                "stats": b.stats,
            }
            for b in books
        },
    }
    report_path = RESULTS_DIR / "audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
