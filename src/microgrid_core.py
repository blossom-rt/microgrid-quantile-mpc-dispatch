"""
Shared Causal Solver, Full-Year Simulator, Metrics Aggregator & Official Template Exporter
========================================================================================
2026 CUMCM Problem C — Production Core Module
- Reuses verified Route A causal forecasters, LP optimizers & real-time physical simulator
  from src/benchmark_jan.py with strict zero-leakage guarantees.
- Preserves original formatting and sheet schemas of 附件/附件5/*.xlsx (read-only templates).
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

import benchmark_jan as bj

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_processed"
TEMPLATE_DIR = ROOT / "附件" / "附件5"
RESULTS_DIR = ROOT / "results"

# Re-export verified physical & billing constants
DT = bj.DT
T_SLOTS = bj.T_SLOTS
E_CAP = bj.E_CAP
E_MIN = bj.E_MIN
E_MAX = bj.E_MAX
E_INIT_JAN1 = bj.E_INIT_JAN1
P_MAX_KW = bj.P_MAX_KW
U_MAX = bj.U_MAX
ETA_C = bj.ETA_C
ETA_D = bj.ETA_D
INV_ETA_D = bj.INV_ETA_D
EMG_MULT = bj.EMG_MULT
ADJ_UP_MULT = bj.ADJ_UP_MULT
ADJ_DN_MULT = bj.ADJ_DN_MULT
WEAR_EPS = bj.WEAR_EPS
DEFAULT_STRATEGY_VERSION = bj.DEFAULT_STRATEGY_VERSION
V2_ROUTE_A_PARAMS = bj.V2_ROUTE_A_PARAMS

# Official Table 1–3 reporting dates & Table 1 slot indices (1-based 60,72,84,96,108,120 -> 0-based)
SPECIFIED_DATES = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]
TABLE1_SLOT_LABELS = [
    ("10:00-10:10", 59),
    ("12:00-12:10", 71),
    ("14:00-14:10", 83),
    ("16:00-16:10", 95),
    ("18:00-18:10", 107),
    ("20:00-20:10", 119),
]
BLOCK_LABELS = [
    ("0:00-4:00", 0, 24),
    ("4:00-8:00", 24, 48),
    ("8:00-12:00", 48, 72),
    ("12:00-16:00", 72, 96),
    ("16:00-20:00", 96, 120),
    ("20:00-24:00", 120, 144),
]

EVAL_START_DATE = "2025-02-01"
EVAL_END_DATE = "2025-12-31"
EVAL_START_IDX = 31  # 2025-02-01 is day index 31 (0-based), Jan has 31 days (0..30)
BJT_TZ = dt.timezone(dt.timedelta(hours=8))
_SANITIZED_CORE_XML = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    b'<cp:coreProperties '
    b'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
    b'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    b'xmlns:dcterms="http://purl.org/dc/terms/" '
    b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    b'<dc:creator /><cp:lastModifiedBy /></cp:coreProperties>'
)


def sanitize_xlsx_metadata(xlsx_path: Path) -> None:
    """Clear creator/lastModifiedBy and timezone-bearing timestamps in docProps/core.xml."""
    bjt_dos_dt = dt.datetime.now(BJT_TZ).timetuple()[:6]
    tmp_path = xlsx_path.with_suffix(".xlsx.tmp")
    with zipfile.ZipFile(xlsx_path, "r") as zin, zipfile.ZipFile(
        tmp_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            new_info = zipfile.ZipInfo(item.filename, date_time=bjt_dos_dt)
            new_info.compress_type = zipfile.ZIP_DEFLATED
            new_info.external_attr = item.external_attr
            if item.filename == "docProps/core.xml":
                zout.writestr(new_info, _SANITIZED_CORE_XML)
            else:
                zout.writestr(new_info, zin.read(item.filename))
    os.replace(tmp_path, xlsx_path)


def _save_sanitized_workbook(wb: openpyxl.Workbook, out_path: Path) -> None:
    """Clear workbook author properties, save to disk, and sanitize docProps/core.xml."""
    wb.properties.creator = ""
    wb.properties.lastModifiedBy = ""
    wb.properties.title = None
    wb.properties.subject = None
    wb.properties.description = None
    wb.properties.keywords = None
    wb.properties.category = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    sanitize_xlsx_metadata(out_path)


# ==============================================================================
# 1. Full-Year Data Loader (365 Days) + Fast Causal Memoization
# ==============================================================================
def load_full_year_data() -> Dict[str, object]:
    att1 = pd.read_csv(DATA_DIR / "att1_clean.csv")
    load_kw_all = pd.read_csv(DATA_DIR / "att24_load_kw.csv", index_col="date")
    pv_kw_all = pd.read_csv(DATA_DIR / "att24_pv_kw.csv", index_col="date")
    price_all = pd.read_csv(DATA_DIR / "att24_price.csv", index_col="date")
    fc_all = pd.read_csv(DATA_DIR / "att3_pv_forecast_10min_kw.csv")

    all_dates = [str(d) for d in load_kw_all.index]
    assert len(all_dates) == 365, f"Expected 365 days, got {len(all_dates)}"
    assert all_dates[0] == "2025-01-01" and all_dates[EVAL_START_IDX] == EVAL_START_DATE and all_dates[-1] == EVAL_END_DATE

    load_kw = np.ascontiguousarray(load_kw_all.to_numpy(dtype=float))
    pv_kw = np.ascontiguousarray(pv_kw_all.to_numpy(dtype=float))
    price_rt = np.ascontiguousarray(price_all.to_numpy(dtype=float))
    dates = pd.to_datetime(all_dates)

    step_cols = [f"step_{i:03d}" for i in range(1, 145)]
    fc_dict: Dict[int, np.ndarray] = {}
    for h in (0, 6, 12, 18):
        sub = fc_all[fc_all["issue_hour"] == h].set_index("date").loc[all_dates]
        fc_dict[h] = np.ascontiguousarray(sub[step_cols].to_numpy(dtype=float))

    return {
        "dates": dates,
        "date_strs": all_dates,
        "date_to_idx": {d_str: i for i, d_str in enumerate(all_dates)},
        "dow": np.array([d.day_of_week for d in dates], dtype=int),
        "is_wkend": np.array([d.day_of_week >= 5 for d in dates], dtype=bool),
        "att1_price": np.ascontiguousarray(att1["price"].to_numpy(dtype=float)),
        "att1_load_kw": np.ascontiguousarray(att1["load_kw"].to_numpy(dtype=float)),
        "att1_pv_kw": np.ascontiguousarray(att1["pv_forecast_kw"].to_numpy(dtype=float)),
        "load_kw": load_kw,
        "load_kwh": load_kw * DT,
        "pv_kw": pv_kw,
        "pv_kwh": pv_kw * DT,
        "price_rt": price_rt,
        "fc_kw": fc_dict,
    }


def _install_causal_cache() -> None:
    """
    Accelerates O(d^2) historical loop inside causal_att3_pv_forecast without changing
    any floating-point semantics (exact memoization keyed by dataset object id & day/hour).
    """
    if getattr(bj, "_mc_cache_installed", False):
        return

    orig_hist_pv = bj.causal_hist_pv_profile
    orig_att3 = bj.causal_att3_pv_forecast

    hist_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
    dot_cache: Dict[Tuple[int, int, int], Tuple[float, float]] = {}

    def cached_hist_pv(data: Dict[str, object], d: int, max_window: int = 14) -> np.ndarray:
        key = (id(data["pv_kwh"]), int(d), int(max_window))
        res = hist_cache.get(key)
        if res is None:
            res = orig_hist_pv(data, d, max_window=max_window)
            hist_cache[key] = res
        return res

    def fast_att3(data: Dict[str, object], d: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
        # Only optimize standard Att3 epochs (0, 6, 12, 18); custom dicts bypass cleanly
        if h not in data["fc_kw"]:
            return orig_att3(data, d, h)
        t0 = 6 * h
        T_rem = 144 - t0
        raw_fc_144_kw = data["fc_kw"][h][d]
        fc_today_rem_kwh = raw_fc_144_kw[:T_rem] * DT
        hist_prior_144_kwh = cached_hist_pv(data, d)
        prior_rem_kwh = hist_prior_144_kwh[t0:]

        if d < 3:
            theta = 0.65 if h == 0 else (0.85 if h == 6 else 0.95)
        else:
            did = id(data["pv_kwh"])
            num_acc = 0.0
            den_acc = 0.0
            for s in range(1, d):
                skey = (did, s, h)
                pair = dot_cache.get(skey)
                if pair is None:
                    p_s = cached_hist_pv(data, s)[t0:]
                    f_s = data["fc_kw"][h][s, :T_rem] * DT
                    a_s = data["pv_kwh"][s, t0:]
                    ef = a_s - f_s
                    ep = a_s - p_s
                    diff = ep - ef
                    pair = (float(np.dot(ep, diff)), float(np.dot(diff, diff)))
                    dot_cache[skey] = pair
                num_acc += pair[0]
                den_acc += pair[1]
            if den_acc > 1e-9:
                theta = float(np.clip(num_acc / den_acc, 0.35 if h == 0 else 0.70, 1.0))
            else:
                theta = 0.85

        pred_today_rem_kwh = np.maximum(0.0, theta * fc_today_rem_kwh + (1.0 - theta) * prior_rem_kwh)
        night_mask = (fc_today_rem_kwh < 1e-3) & (prior_rem_kwh < 1e-3)
        pred_today_rem_kwh[night_mask] = 0.0

        n_avail_tom = 144 - T_rem
        tom_morning_kwh = hist_prior_144_kwh[:72].copy()
        if n_avail_tom > 0:
            n_use = min(72, n_avail_tom)
            fc_tom_kwh = raw_fc_144_kw[T_rem : T_rem + n_use] * DT
            w_tom = 0.65 if h >= 12 else 0.55
            tom_morning_kwh[:n_use] = np.maximum(
                0.0, w_tom * fc_tom_kwh + (1.0 - w_tom) * tom_morning_kwh[:n_use]
            )
        return pred_today_rem_kwh, tom_morning_kwh

    bj.causal_hist_pv_profile = cached_hist_pv
    bj.causal_att3_pv_forecast = fast_att3
    bj._mc_cache_installed = True


_install_causal_cache()


# ==============================================================================
# 2. Full-Year Sequential Runner (365 Days Causal Walk-Forward)
# ==============================================================================
def merge_emergency_intervals(emg_144: np.ndarray, tol: float = 1e-6) -> List[Dict[str, object]]:
    """
    Merges consecutive emergency 10-min slots (with value > tol) into intervals
    matching Problem Statement Table 4 format, e.g. '13:00-13:30'.
    """
    intervals: List[Dict[str, object]] = []
    n = len(emg_144)
    i = 0
    while i < n:
        if emg_144[i] > tol:
            s = i
            while i + 1 < n and emg_144[i + 1] > tol:
                i += 1
            e = i
            m0 = s * 10
            m1 = (e + 1) * 10
            t_str = f"{m0 // 60}:{m0 % 60:02d}-{m1 // 60}:{m1 % 60:02d}"
            intervals.append({
                "start_slot": int(s),
                "end_slot": int(e),
                "n_slots": int(e - s + 1),
                "time_range": t_str,
                "emergency_kwh": float(np.sum(emg_144[s : e + 1])),
            })
        i += 1
    return intervals


def compute_dual_cycle_metrics(
    uc_mat: np.ndarray,
    ud_mat: np.ndarray,
) -> Dict[str, object]:
    """
    Quantifies storage double-cycle arbitrage ('夜充-早放-午充-晚放') over evaluation days (N, 144).
    - Block energy sums (4h each):
      Night/Morning Charge: [0:00-8:00], Morning Discharge: [4:00-12:00],
      Midday Charge: [8:00-16:00], Evening Discharge: [16:00-24:00].
    - Dual-cycle day criterion: >=500 kWh charging in BOTH [0:00-8:00] and [8:00-16:00]
      AND >=500 kWh discharging in BOTH [4:00-12:00] and [16:00-24:00],
      OR >= 1.25 equivalent full cycles on usable capacity (9600 kWh).
    """
    n_days = uc_mat.shape[0]
    usable_cap = E_MAX - E_MIN  # 9600 kWh
    # Port throughput -> stored/withdrawn energy relative to usable capacity
    stored_in = ETA_C * np.sum(uc_mat, axis=1)
    drawn_out = INV_ETA_D * np.sum(ud_mat, axis=1)
    eq_cycles = 0.5 * (stored_in + drawn_out) / usable_cap

    c_night = np.sum(uc_mat[:, 0:48], axis=1)     # 0:00-8:00
    d_morn = np.sum(ud_mat[:, 24:72], axis=1)     # 4:00-12:00
    c_midday = np.sum(uc_mat[:, 48:96], axis=1)   # 8:00-16:00
    d_even = np.sum(ud_mat[:, 96:144], axis=1)    # 16:00-24:00

    # Strict morphological double-peak check across contiguous charge/discharge blocks
    morph_dual = (c_night >= 500.0) & (c_midday >= 500.0) & (d_morn >= 500.0) & (d_even >= 500.0)
    high_throughput = eq_cycles >= 1.25
    dual_any = morph_dual | high_throughput

    return {
        "n_eval_days": int(n_days),
        "morph_dual_cycle_days": int(np.sum(morph_dual)),
        "morph_dual_cycle_rate_pct": float(100.0 * np.mean(morph_dual)),
        "high_throughput_days_ge_1_25_cycles": int(np.sum(high_throughput)),
        "dual_cycle_days_combined": int(np.sum(dual_any)),
        "dual_cycle_rate_pct": float(100.0 * np.mean(dual_any)),
        "mean_daily_equiv_cycles": float(np.mean(eq_cycles)),
        "max_daily_equiv_cycles": float(np.max(eq_cycles)),
        "midday_charge_days_ge_500kwh": int(np.sum(c_midday >= 500.0)),
        "mean_midday_charge_kwh": float(np.mean(c_midday)),
    }


def extract_specified_date_tables(
    data: Dict[str, object],
    run_res: Dict[str, object],
    has_adjustment: bool,
) -> Dict[str, object]:
    """Extracts exact Table 1, Table 2, Table 3 entries for the 4 designated dates."""
    date_to_idx: Dict[str, int] = data["date_to_idx"]
    out: Dict[str, object] = {}

    for d_str in SPECIFIED_DATES:
        d = date_to_idx[d_str]
        p_day = run_res["p_plan"][d]
        q_day = run_res["q_exec"][d]
        uc_day = run_res["uc"][d]
        ud_day = run_res["ud"][d]
        E_start = float(run_res["E_start"][d])
        E_end = float(run_res["E_end"][d])
        emg_day = run_res["emg"][d]

        # Table 1 reports the active purchase schedule (plan for P2/P4-2; final adjusted for P3/P4-3,
        # plus planned schedule separately for transparency)
        sched_for_t1 = q_day if has_adjustment else p_day
        t1_slots = {lbl: float(sched_for_t1[idx]) for lbl, idx in TABLE1_SLOT_LABELS}
        t1_plan_slots = {lbl: float(p_day[idx]) for lbl, idx in TABLE1_SLOT_LABELS}

        t2_blocks = {}
        for lbl, s0, s1 in BLOCK_LABELS:
            t2_blocks[lbl] = {
                "charge_kwh": float(np.sum(uc_day[s0:s1])),
                "discharge_kwh": float(np.sum(ud_day[s0:s1])),
            }

        emg_intervals = merge_emergency_intervals(emg_day)

        out[d_str] = {
            "date": d_str,
            "table1_display_purchase": {
                "slots_kwh": t1_slots,
                "total_purchase_kwh": float(np.sum(sched_for_t1)),
                "sheet_cost_yuan": float(
                    run_res["adj_cost_day"][d] if has_adjustment else run_res["plan_cost_day"][d]
                ),
                "plan_slots_kwh": t1_plan_slots,
                "plan_total_kwh": float(np.sum(p_day)),
                "plan_cost_yuan": float(run_res["plan_cost_day"][d]),
                "emergency_cost_yuan": float(run_res["emg_cost_day"][d]),
                "actual_total_cost_yuan": float(run_res["actual_total_cost_day"][d]),
            },
            "table2_storage": {
                "blocks": t2_blocks,
                "E_00_kwh": E_start,
                "E_24_kwh": E_end,
            },
            "table3_emergency": {
                "intervals": emg_intervals,
                "total_emergency_kwh": float(np.sum(emg_day)),
            },
        }
    return out


def run_full_year_route_a(
    data: Dict[str, object],
    use_att3: bool,
    fluctuating_price: bool,
    adj_hours: Tuple[int, ...],
    allow_18h_load_feedback: bool = True,
    custom_intraday_epoch_fn: Optional[
        Callable[[Dict[str, object], int, int, float, np.ndarray, bool], np.ndarray]
    ] = None,
    strategy_version: str = DEFAULT_STRATEGY_VERSION,
) -> Dict[str, object]:
    """
    Executes Champion Route A sequentially over all 365 days (2025-01-01..12-31)
    starting from E_0 = 6000.0 kWh on 2025-01-01 0:00.
    Defaults to locked causal strategy_version='v2' while preserving backward-compatible 'v1'.
    """
    t_wall0 = time.perf_counter()
    n_days = len(data["date_strs"])
    has_rec = len(adj_hours) > 0

    p_plan = np.zeros((n_days, T_SLOTS))
    q_exec = np.zeros((n_days, T_SLOTS))
    uc_mat = np.zeros((n_days, T_SLOTS))
    ud_mat = np.zeros((n_days, T_SLOTS))
    E_start = np.zeros(n_days)
    E_end = np.zeros(n_days)
    E_slots = np.zeros((n_days, T_SLOTS))
    emg_mat = np.zeros((n_days, T_SLOTS))
    curt_mat = np.zeros((n_days, T_SLOTS))

    plan_cost_day = np.zeros(n_days)
    adj_cost_day = np.zeros(n_days)
    emg_cost_day = np.zeros(n_days)
    actual_total_cost_day = np.zeros(n_days)

    E_curr = float(E_INIT_JAN1)

    for d in range(n_days):
        E_start[d] = E_curr
        p_day = bj.decide_at_epoch(
            data, d, 0, E_curr,
            route="A",
            use_att3=use_att3,
            fluctuating_price=fluctuating_price,
            has_intraday_recourse=has_rec,
            strategy_version=strategy_version,
        )
        p_plan[d] = p_day
        q_day = p_day.copy()

        epochs = sorted(set([0] + list(adj_hours))) + [24]
        for idx_e in range(len(epochs) - 1):
            h_cur, h_nxt = epochs[idx_e], epochs[idx_e + 1]
            s0, s1 = 6 * h_cur, 6 * h_nxt
            if h_cur > 0:
                allow_fb = True if (h_cur != 18 or allow_18h_load_feedback) else False
                if custom_intraday_epoch_fn is not None and h_cur not in (0, 6, 12, 18):
                    q_rem = custom_intraday_epoch_fn(data, d, h_cur, E_curr, p_day, fluctuating_price)
                else:
                    q_rem = bj.decide_at_epoch(
                        data, d, h_cur, E_curr,
                        route="A",
                        use_att3=use_att3,
                        fluctuating_price=fluctuating_price,
                        has_intraday_recourse=has_rec,
                        p_fixed_full=p_day,
                        allow_intraday_load_feedback=allow_fb,
                        strategy_version=strategy_version,
                    )
                q_day[s0:] = q_rem

            uc_seg, ud_seg, E_seg, emg_seg, curt_seg = bj.simulate_realtime_interval(
                E_curr, q_day[s0:s1], data["load_kwh"][d, s0:s1], data["pv_kwh"][d, s0:s1]
            )
            uc_mat[d, s0:s1] = uc_seg
            ud_mat[d, s0:s1] = ud_seg
            E_slots[d, s0:s1] = E_seg
            emg_mat[d, s0:s1] = emg_seg
            curt_mat[d, s0:s1] = curt_seg
            E_curr = float(E_seg[-1])

        q_exec[d] = q_day
        E_end[d] = E_curr

        c_day = data["price_rt"][d] if fluctuating_price else data["att1_price"]
        plan_cost_day[d] = float(np.dot(c_day, p_day))
        if has_rec:
            d_plus = np.maximum(0.0, q_day - p_day)
            d_minus = np.maximum(0.0, p_day - q_day)
            adj_cost_day[d] = float(
                np.dot(c_day, p_day)
                + ADJ_UP_MULT * np.dot(c_day, d_plus)
                - ADJ_DN_MULT * np.dot(c_day, d_minus)
            )
        else:
            adj_cost_day[d] = plan_cost_day[d]

        emg_cost_day[d] = float(EMG_MULT * np.dot(c_day, emg_mat[d]))
        actual_total_cost_day[d] = adj_cost_day[d] + emg_cost_day[d]

    runtime_sec = time.perf_counter() - t_wall0

    # Summary helper over any slice [i0:i1]
    def _summarize_slice(i0: int, i1: int) -> Dict[str, object]:
        emg_slice = emg_mat[i0:i1]
        n_ev = 0
        n_emg_days = 0
        for row in emg_slice:
            evs = merge_emergency_intervals(row)
            if evs:
                n_emg_days += 1
                n_ev += len(evs)
        p_s = p_plan[i0:i1]
        q_s = q_exec[i0:i1]
        plan_c = float(np.sum(plan_cost_day[i0:i1]))
        adj_sheet_c = float(np.sum(adj_cost_day[i0:i1]))
        emg_c = float(np.sum(emg_cost_day[i0:i1]))
        tot_c = float(np.sum(actual_total_cost_day[i0:i1]))
        return {
            "n_days": int(i1 - i0),
            "start_date": data["date_strs"][i0],
            "end_date": data["date_strs"][i1 - 1],
            "E_start_first_day_kwh": float(E_start[i0]),
            "E_end_last_day_kwh": float(E_end[i1 - 1]),
            "plan_purchase_kwh": float(np.sum(p_s)),
            "exec_purchase_kwh": float(np.sum(q_s)),
            "adj_up_kwh": float(np.sum(np.maximum(0.0, q_s - p_s))) if has_rec else 0.0,
            "adj_down_kwh": float(np.sum(np.maximum(0.0, p_s - q_s))) if has_rec else 0.0,
            "emergency_kwh": float(np.sum(emg_slice)),
            "total_grid_purchase_with_emg_kwh": float(np.sum(q_s) + np.sum(emg_slice)),
            "plan_cost_yuan": plan_c,
            "adj_sheet_cost_yuan": adj_sheet_c,
            "adj_net_increment_yuan": float(adj_sheet_c - plan_c) if has_rec else 0.0,
            "emergency_cost_yuan": emg_c,
            "actual_total_cost_yuan": tot_c,
            "curtailment_kwh": float(np.sum(curt_mat[i0:i1])),
            "total_charge_kwh": float(np.sum(uc_mat[i0:i1])),
            "total_discharge_kwh": float(np.sum(ud_mat[i0:i1])),
            "emergency_event_count": int(n_ev),
            "emergency_days": int(n_emg_days),
            "storage_cycles": compute_dual_cycle_metrics(uc_mat[i0:i1], ud_mat[i0:i1]),
        }

    return {
        "p_plan": p_plan,
        "q_exec": q_exec,
        "uc": uc_mat,
        "ud": ud_mat,
        "E_start": E_start,
        "E_end": E_end,
        "E_slots": E_slots,
        "emg": emg_mat,
        "curt": curt_mat,
        "plan_cost_day": plan_cost_day,
        "adj_cost_day": adj_cost_day,
        "emg_cost_day": emg_cost_day,
        "actual_total_cost_day": actual_total_cost_day,
        "runtime_sec": float(runtime_sec),
        "jan8_31_summary": _summarize_slice(7, 31),
        "eval_summary": _summarize_slice(EVAL_START_IDX, n_days),
    }


# ==============================================================================
# 3. Full-Year Perfect-Foresight Oracle Benchmark (Feb 1 .. Dec 31, 334 Days)
# ==============================================================================
def solve_full_year_oracle(
    data: Dict[str, object],
    fluctuating_price: bool,
    E_init_eval: float,
) -> Dict[str, object]:
    """
    Solves the deterministic clairvoyant LP over 2025-02-01..12-31 (334*144 = 48,096 steps)
    starting at the exact physical E_init_eval SOC of Feb 1 0:00 (and free terminal E >= E_MIN).
    """
    t0 = time.perf_counter()
    sl = slice(EVAL_START_IDX, len(data["date_strs"]))
    D = data["load_kwh"][sl].reshape(-1)
    G = data["pv_kwh"][sl].reshape(-1)
    if fluctuating_price:
        c = data["price_rt"][sl].reshape(-1)
    else:
        c = np.tile(data["att1_price"], len(data["date_strs"]) - EVAL_START_IDX)

    N = len(D)  # 48096
    # Vars: p[0..N-1], uc[N..2N-1], ud[2N..3N-1], E[3N..4N] (N+1 states)
    n_vars = 4 * N + 1
    obj = np.zeros(n_vars)
    obj[:N] = c
    obj[N : 3 * N] = WEAR_EPS

    # Inequality (N rows): -p_t + uc_t - ud_t <= G_t - D_t
    idx = np.arange(N)
    rows_ub = np.repeat(idx, 3)
    cols_ub = np.column_stack([idx, N + idx, 2 * N + idx]).ravel()
    vals_ub = np.tile([-1.0, 1.0, -1.0], N)
    A_ub = sparse.csc_matrix((vals_ub, (rows_ub, cols_ub)), shape=(N, n_vars))
    b_ub = G - D

    # Equality (N rows): E_{t+1} - E_t - ETA_C uc_t + INV_ETA_D ud_t = 0
    rows_eq = np.repeat(idx, 4)
    cols_eq = np.column_stack([3 * N + idx + 1, 3 * N + idx, N + idx, 2 * N + idx]).ravel()
    vals_eq = np.tile([1.0, -1.0, -ETA_C, INV_ETA_D], N)
    A_eq = sparse.csc_matrix((vals_eq, (rows_eq, cols_eq)), shape=(N, n_vars))
    b_eq = np.zeros(N)

    bounds = (
        [(0.0, None)] * N
        + [(0.0, U_MAX)] * (2 * N)
        + [(E_init_eval, E_init_eval)]
        + [(E_MIN, E_MAX)] * N
    )
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert res.success, f"Full-year oracle LP failed: {res.message}"

    p = res.x[:N]
    uc = res.x[N : 2 * N].reshape(-1, T_SLOTS)
    ud = res.x[2 * N : 3 * N].reshape(-1, T_SLOTS)
    curt = np.maximum(0.0, p + G + res.x[2 * N : 3 * N] - res.x[N : 2 * N] - D)
    return {
        "oracle_total_cost_yuan": float(np.dot(c, p)),
        "oracle_total_purchase_kwh": float(np.sum(p)),
        "oracle_curtailment_kwh": float(np.sum(curt)),
        "oracle_storage_cycles": compute_dual_cycle_metrics(uc, ud),
        "oracle_runtime_sec": float(time.perf_counter() - t0),
    }


# ==============================================================================
# 4. Template-Preserving Excel Writers (附件/附件5/ Read-Only)
# ==============================================================================
def _copy_cell_style(src_cell, dst_cell) -> None:
    if src_cell.has_style:
        dst_cell.font = copy.copy(src_cell.font)
        dst_cell.fill = copy.copy(src_cell.fill)
        dst_cell.border = copy.copy(src_cell.border)
        dst_cell.alignment = copy.copy(src_cell.alignment)
        dst_cell.number_format = src_cell.number_format


def write_result1_xlsx(
    p_144: np.ndarray,
    uc_144: np.ndarray,
    ud_144: np.ndarray,
    E_145: np.ndarray,
    c_144: np.ndarray,
    out_path: Path,
) -> None:
    tpl = TEMPLATE_DIR / "result1.xlsx"
    wb = openpyxl.load_workbook(tpl)

    ws1 = wb["计划购电量"]
    assert ws1.max_row == 145 and ws1.max_column == 2
    for t in range(T_SLOTS):
        cell = ws1.cell(row=2 + t, column=2)
        cell.value = float(p_144[t])
        cell.number_format = "0.00"

    ws2 = wb["充放电量"]
    assert ws2.max_row == 7 and ws2.max_column == 5
    for idx, (_, s0, s1) in enumerate(BLOCK_LABELS):
        r = 2 + idx
        c_ch = ws2.cell(row=r, column=2)
        c_ch.value = float(np.sum(uc_144[s0:s1]))
        c_ch.number_format = "0.00"
        c_di = ws2.cell(row=r, column=3)
        c_di.value = float(np.sum(ud_144[s0:s1]))
        c_di.number_format = "0.00"

    c_e0 = ws2.cell(row=2, column=5)
    c_e0.value = float(E_145[0])
    c_e0.number_format = "0.00"
    c_e24 = ws2.cell(row=3, column=5)
    c_e24.value = float(E_145[-1])
    c_e24.number_format = "0.00"

    _save_sanitized_workbook(wb, out_path)


def _write_schedule_sheet(
    ws,
    dates_eval: List[str],
    mat_eval: np.ndarray,
    cost_eval_vec: np.ndarray,
) -> None:
    n_eval = len(dates_eval)
    assert ws.max_row == 1 + n_eval, f"Expected {1 + n_eval} rows in {ws.title}, got {ws.max_row}"
    assert ws.max_column == 147, f"Expected 147 cols in {ws.title}, got {ws.max_column}"

    for i, d_str in enumerate(dates_eval):
        r = 2 + i
        tpl_dt = ws.cell(row=r, column=1).value
        if isinstance(tpl_dt, (dt.datetime, dt.date)):
            assert tpl_dt.strftime("%Y-%m-%d") == d_str, f"Row {r} date mismatch: {tpl_dt} vs {d_str}"
        row_vals = mat_eval[i]
        for t in range(T_SLOTS):
            cell = ws.cell(row=r, column=2 + t)
            cell.value = float(row_vals[t])
            cell.number_format = "0.00"
        c_tot = ws.cell(row=r, column=146)
        c_tot.value = float(np.sum(row_vals))
        c_tot.number_format = "0.00"
        c_cost = ws.cell(row=r, column=147)
        c_cost.value = float(cost_eval_vec[i])
        c_cost.number_format = "0.00"


def _write_storage_sheet(
    ws,
    dates_eval: List[str],
    uc_eval: np.ndarray,
    ud_eval: np.ndarray,
    E_start_eval: np.ndarray,
    E_end_eval: np.ndarray,
) -> None:
    # Capture styling from template day-1 block (rows 2..7) before clearing rows >= 2
    tpl_styles = []
    for k in range(6):
        r_tpl = 2 + k
        row_meta = []
        for col in range(1, 7):
            c = ws.cell(row=r_tpl, column=col)
            row_meta.append((
                copy.copy(c.font) if c.has_style else None,
                copy.copy(c.fill) if c.has_style else None,
                copy.copy(c.border) if c.has_style else None,
                copy.copy(c.alignment) if c.has_style else None,
                c.number_format,
            ))
        tpl_styles.append((ws.row_dimensions[r_tpl].height, row_meta))

    if ws.max_row > 1:
        ws.delete_rows(2, ws.max_row - 1)

    for i, d_str in enumerate(dates_eval):
        d_obj = dt.datetime.strptime(d_str, "%Y-%m-%d")
        base_r = 2 + 6 * i
        for k, (lbl, s0, s1) in enumerate(BLOCK_LABELS):
            r = base_r + k
            row_h, row_meta = tpl_styles[k]
            if row_h is not None:
                ws.row_dimensions[r].height = row_h
            for col in range(1, 7):
                dst = ws.cell(row=r, column=col)
                fnt, fl, brd, alg, nfmt = row_meta[col - 1]
                if fnt is not None:
                    dst.font = copy.copy(fnt)
                if fl is not None:
                    dst.fill = copy.copy(fl)
                if brd is not None:
                    dst.border = copy.copy(brd)
                if alg is not None:
                    dst.alignment = copy.copy(alg)
                dst.number_format = nfmt

            if k == 0:
                ws.cell(row=r, column=1).value = d_obj
                ws.cell(row=r, column=5).value = dt.time(0, 0)
                c_soc0 = ws.cell(row=r, column=6)
                c_soc0.value = float(E_start_eval[i])
                c_soc0.number_format = "0.00"
            elif k == 1:
                ws.cell(row=r, column=5).value = "24:00"
                c_soc24 = ws.cell(row=r, column=6)
                c_soc24.value = float(E_end_eval[i])
                c_soc24.number_format = "0.00"

            ws.cell(row=r, column=2).value = lbl
            c_ch = ws.cell(row=r, column=3)
            c_ch.value = float(np.sum(uc_eval[i, s0:s1]))
            c_ch.number_format = "0.00"
            c_di = ws.cell(row=r, column=4)
            c_di.value = float(np.sum(ud_eval[i, s0:s1]))
            c_di.number_format = "0.00"


def _write_emergency_sheet(
    ws,
    dates_eval: List[str],
    emg_eval: np.ndarray,
) -> int:
    # Capture styles from template row 2 (date row) and row 3 (sub-row)
    tpl_r2 = [ws.cell(row=2, column=c) for c in range(1, 4)]
    tpl_r3 = [ws.cell(row=3, column=c) for c in range(1, 4)]
    styles_r2 = [
        (
            copy.copy(c.font) if c.has_style else None,
            copy.copy(c.fill) if c.has_style else None,
            copy.copy(c.border) if c.has_style else None,
            copy.copy(c.alignment) if c.has_style else None,
            c.number_format,
        )
        for c in tpl_r2
    ]
    styles_r3 = [
        (
            copy.copy(c.font) if c.has_style else None,
            copy.copy(c.fill) if c.has_style else None,
            copy.copy(c.border) if c.has_style else None,
            copy.copy(c.alignment) if c.has_style else None,
            c.number_format,
        )
        for c in tpl_r3
    ]

    if ws.max_row > 1:
        ws.delete_rows(2, ws.max_row - 1)

    r_cur = 2
    n_events = 0
    for i, d_str in enumerate(dates_eval):
        intervals = merge_emergency_intervals(emg_eval[i])
        if not intervals:
            continue
        d_obj = dt.datetime.strptime(d_str, "%Y-%m-%d")
        for idx, ev in enumerate(intervals):
            row_styles = styles_r2 if idx == 0 else styles_r3
            for col in range(1, 4):
                dst = ws.cell(row=r_cur, column=col)
                fnt, fl, brd, alg, nfmt = row_styles[col - 1]
                if fnt is not None:
                    dst.font = copy.copy(fnt)
                if fl is not None:
                    dst.fill = copy.copy(fl)
                if brd is not None:
                    dst.border = copy.copy(brd)
                if alg is not None:
                    dst.alignment = copy.copy(alg)
                dst.number_format = nfmt
            if idx == 0:
                ws.cell(row=r_cur, column=1).value = d_obj
            ws.cell(row=r_cur, column=2).value = ev["time_range"]
            c_val = ws.cell(row=r_cur, column=3)
            c_val.value = float(ev["emergency_kwh"])
            c_val.number_format = "0.00"
            r_cur += 1
            n_events += 1
    return n_events


def write_multiday_xlsx(
    template_name: str,
    data: Dict[str, object],
    run_res: Dict[str, object],
    has_adjustment: bool,
    out_path: Path,
) -> Dict[str, object]:
    tpl_path = TEMPLATE_DIR / template_name
    wb = openpyxl.load_workbook(tpl_path)

    sl = slice(EVAL_START_IDX, len(data["date_strs"]))
    dates_eval = data["date_strs"][sl]
    p_eval = run_res["p_plan"][sl]
    q_eval = run_res["q_exec"][sl]
    uc_eval = run_res["uc"][sl]
    ud_eval = run_res["ud"][sl]
    E_start_eval = run_res["E_start"][sl]
    E_end_eval = run_res["E_end"][sl]
    emg_eval = run_res["emg"][sl]
    plan_cost_eval = run_res["plan_cost_day"][sl]
    adj_cost_eval = run_res["adj_cost_day"][sl]

    _write_schedule_sheet(wb["计划购电量"], dates_eval, p_eval, plan_cost_eval)
    if has_adjustment:
        _write_schedule_sheet(wb["调整购电量"], dates_eval, q_eval, adj_cost_eval)
    _write_storage_sheet(wb["充放电量"], dates_eval, uc_eval, ud_eval, E_start_eval, E_end_eval)
    n_emg_written = _write_emergency_sheet(wb["紧急购电量"], dates_eval, emg_eval)

    _save_sanitized_workbook(wb, out_path)
    return {"xlsx_path": str(out_path), "emergency_rows_written": int(n_emg_written)}


# ==============================================================================
# 5. Atomic Metrics JSON Updater
# ==============================================================================
def verify_jan8_31_parity(
    jan_summary: Dict[str, object],
    prob_key: str,
    strategy_version: str = DEFAULT_STRATEGY_VERSION,
) -> None:
    """
    Verifies bit-for-bit cost & purchase parity on 2025-01-08..01-31 against results/jan_benchmark.json.
    """
    jb_path = RESULTS_DIR / "jan_benchmark.json"
    if not jb_path.exists():
        return
    with open(jb_path, "r", encoding="utf-8") as f:
        jb = json.load(f)
    if strategy_version == "v1" and "baseline_v1" in jb and "routes_A_jan8_31" in jb["baseline_v1"]:
        ref = jb["baseline_v1"]["routes_A_jan8_31"][prob_key]
    else:
        ref = jb["horse_race"][prob_key]["routes"]["A"]
    diff_cost = abs(jan_summary["actual_total_cost_yuan"] - ref["actual_total_cost_yuan"])
    diff_emg = abs(jan_summary["emergency_kwh"] - ref["total_emg_kwh"])
    assert diff_cost < 1e-4, f"{prob_key} ({strategy_version}) Jan 8..31 cost drift: {diff_cost}"
    assert diff_emg < 1e-4, f"{prob_key} ({strategy_version}) Jan 8..31 emg drift: {diff_emg}"


def archive_baseline_v1_metrics(mpath: Optional[Path] = None) -> Path:
    """
    Archives historical v1 metrics into `baseline_v1` field of results/metrics.json
    (idempotent: preserves `baseline_v1` once archived) and embeds latest Jan v1-vs-v2 benchmark.
    """
    target = RESULTS_DIR / "metrics.json" if mpath is None else mpath
    if not target.exists():
        return target
    with open(target, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    if "baseline_v1" not in metrics and any(k in metrics for k in ("problem2", "problem3", "problem4")):
        snapshot_keys = ("metadata", "jan_benchmark_summary", "problem1", "problem2", "problem3", "problem4")
        metrics["baseline_v1"] = {
            "archived_strategy_version": "v1",
            "archived_at": dt.datetime.now(BJT_TZ).isoformat(timespec="seconds"),
            **{k: copy.deepcopy(metrics[k]) for k in snapshot_keys if k in metrics},
        }

    jb_path = RESULTS_DIR / "jan_benchmark.json"
    if jb_path.exists():
        with open(jb_path, "r", encoding="utf-8") as f:
            jb = json.load(f)
        metrics["jan_benchmark_summary"] = jb

    meta = dict(metrics.get("metadata", {}))
    meta["locked_strategy_version"] = DEFAULT_STRATEGY_VERSION
    meta["updated_at"] = dt.datetime.now(BJT_TZ).isoformat(timespec="seconds")
    metrics["metadata"] = meta

    with open(target, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return target


def _build_full_year_v1_vs_v2_comparison(metrics: Dict[str, object]) -> Optional[Dict[str, object]]:
    """Builds structured 334-day comparison between archived baseline_v1 and current v2 metrics."""
    b1 = metrics.get("baseline_v1")
    if not isinstance(b1, dict):
        return None
    if not all(k in b1 and k in metrics for k in ("problem2", "problem3", "problem4")):
        return None
    if not all(k in b1["problem4"] and k in metrics["problem4"] for k in ("p4_2", "p4_3")):
        return None

    specs = [
        ("P2", b1["problem2"], metrics["problem2"]),
        ("P3", b1["problem3"], metrics["problem3"]),
        ("P4_2", b1["problem4"]["p4_2"], metrics["problem4"]["p4_2"]),
        ("P4_3", b1["problem4"]["p4_3"], metrics["problem4"]["p4_3"]),
    ]

    per_problem: Dict[str, object] = {}
    tot_v1_cost = 0.0
    tot_v2_cost = 0.0
    tot_v1_emg_cost = 0.0
    tot_v2_emg_cost = 0.0
    tot_v1_emg_kwh = 0.0
    tot_v2_emg_kwh = 0.0

    for key, p1_obj, p2_obj in specs:
        e1 = p1_obj["eval_summary"]
        e2 = p2_obj["eval_summary"]
        c1 = float(e1["actual_total_cost_yuan"])
        c2 = float(e2["actual_total_cost_yuan"])
        ec1 = float(e1["emergency_cost_yuan"])
        ec2 = float(e2["emergency_cost_yuan"])
        ek1 = float(e1["emergency_kwh"])
        ek2 = float(e2["emergency_kwh"])
        r1 = float(p1_obj["regret_pct"])
        r2 = float(p2_obj["regret_pct"])

        tot_v1_cost += c1
        tot_v2_cost += c2
        tot_v1_emg_cost += ec1
        tot_v2_emg_cost += ec2
        tot_v1_emg_kwh += ek1
        tot_v2_emg_kwh += ek2

        per_problem[key] = {
            "v1": {
                "plan_cost_yuan": float(e1["plan_cost_yuan"]),
                "adj_sheet_cost_yuan": float(e1["adj_sheet_cost_yuan"]),
                "emergency_kwh": ek1,
                "emergency_cost_yuan": ec1,
                "emergency_days": int(e1["emergency_days"]),
                "emergency_event_count": int(e1["emergency_event_count"]),
                "actual_total_cost_yuan": c1,
                "regret_pct": r1,
                "curtailment_kwh": float(e1["curtailment_kwh"]),
                "mean_daily_equiv_cycles": float(e1["storage_cycles"]["mean_daily_equiv_cycles"]),
            },
            "v2": {
                "plan_cost_yuan": float(e2["plan_cost_yuan"]),
                "adj_sheet_cost_yuan": float(e2["adj_sheet_cost_yuan"]),
                "emergency_kwh": ek2,
                "emergency_cost_yuan": ec2,
                "emergency_days": int(e2["emergency_days"]),
                "emergency_event_count": int(e2["emergency_event_count"]),
                "actual_total_cost_yuan": c2,
                "regret_pct": r2,
                "curtailment_kwh": float(e2["curtailment_kwh"]),
                "mean_daily_equiv_cycles": float(e2["storage_cycles"]["mean_daily_equiv_cycles"]),
            },
            "actual_total_cost_diff_yuan": float(c2 - c1),
            "actual_total_cost_diff_pct": float(100.0 * (c2 - c1) / c1) if c1 > 0 else 0.0,
            "emergency_cost_diff_yuan": float(ec2 - ec1),
            "emergency_cost_diff_pct": float(100.0 * (ec2 - ec1) / ec1) if ec1 > 0 else 0.0,
            "emergency_kwh_diff": float(ek2 - ek1),
            "emergency_kwh_diff_pct": float(100.0 * (ek2 - ek1) / ek1) if ek1 > 0 else 0.0,
            "emergency_days_diff": int(e2["emergency_days"]) - int(e1["emergency_days"]),
            "emergency_events_diff": int(e2["emergency_event_count"]) - int(e1["emergency_event_count"]),
            "regret_pct_diff_pp": float(r2 - r1),
        }

    return {
        "eval_window": [EVAL_START_DATE, EVAL_END_DATE],
        "n_eval_days": 334,
        "problems": per_problem,
        "portfolio_summary": {
            "total_cost_v1_yuan": float(tot_v1_cost),
            "total_cost_v2_yuan": float(tot_v2_cost),
            "total_cost_saving_yuan": float(tot_v1_cost - tot_v2_cost),
            "total_cost_saving_pct": float(100.0 * (tot_v1_cost - tot_v2_cost) / tot_v1_cost),
            "total_emg_cost_v1_yuan": float(tot_v1_emg_cost),
            "total_emg_cost_v2_yuan": float(tot_v2_emg_cost),
            "total_emg_cost_saving_yuan": float(tot_v1_emg_cost - tot_v2_emg_cost),
            "total_emg_cost_drop_pct": float(100.0 * (tot_v1_emg_cost - tot_v2_emg_cost) / tot_v1_emg_cost),
            "total_emg_kwh_v1": float(tot_v1_emg_kwh),
            "total_emg_kwh_v2": float(tot_v2_emg_kwh),
            "total_emg_kwh_drop_pct": float(100.0 * (tot_v1_emg_kwh - tot_v2_emg_kwh) / tot_v1_emg_kwh),
        },
    }


def update_metrics_json(updates: Dict[str, object], embed_jan_benchmark: bool = False) -> Path:
    mpath = RESULTS_DIR / "metrics.json"
    if mpath.exists():
        with open(mpath, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    else:
        metrics = {}

    # Preserve historical v1 snapshot automatically before any v2 full-year overwrite
    if "baseline_v1" not in metrics and any(k in metrics for k in ("problem2", "problem3", "problem4")):
        old_ver = metrics.get("metadata", {}).get("active_full_year_strategy_version", "v1")
        if old_ver == "v1":
            snapshot_keys = ("metadata", "jan_benchmark_summary", "problem1", "problem2", "problem3", "problem4")
            metrics["baseline_v1"] = {
                "archived_strategy_version": "v1",
                "archived_at": dt.datetime.now(BJT_TZ).isoformat(timespec="seconds"),
                **{k: copy.deepcopy(metrics[k]) for k in snapshot_keys if k in metrics},
            }

    if embed_jan_benchmark:
        jb_path = RESULTS_DIR / "jan_benchmark.json"
        if jb_path.exists():
            with open(jb_path, "r", encoding="utf-8") as f:
                metrics["jan_benchmark_summary"] = json.load(f)

    metrics["metadata"] = {
        "evaluation_window": [EVAL_START_DATE, EVAL_END_DATE],
        "n_eval_days": 334,
        "cold_start_init_soc_kwh": E_INIT_JAN1,
        "champion_route": "A",
        "locked_strategy_version": DEFAULT_STRATEGY_VERSION,
        "active_full_year_strategy_version": DEFAULT_STRATEGY_VERSION,
        "billing_convention": {
            "plan_sheet_cost": "Pure planned purchase cost sum(c_t * p_t)",
            "adj_sheet_cost": "Combined planned + adjustment settlement sum(c_t*p_t + 1.5*c_t*d+ - 0.5*c_t*d-)",
            "emergency_cost": "Separately accounted 5.0 * sum(c_t * emg_t)",
            "actual_total_cost": "adj_sheet_cost (or plan_sheet_cost) + emergency_cost",
        },
        "updated_at": dt.datetime.now(BJT_TZ).isoformat(timespec="seconds"),
    }

    for k, v in updates.items():
        metrics[k] = v

    comp = _build_full_year_v1_vs_v2_comparison(metrics)
    if comp is not None:
        metrics["full_year_v1_vs_v2_comparison"] = comp

    mpath.parent.mkdir(parents=True, exist_ok=True)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return mpath
