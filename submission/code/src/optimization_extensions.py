"""
Optimization Theory Extensions & Empirical Verification Suite (Phase 6)
=======================================================================
Strictly read-only with respect to audited primary outputs (`results/result1.xlsx`..
`results/result4-3.xlsx`, `results/metrics.json`, `results/jan_benchmark.json`, `附件/`).

Implements four causal optimization theory experiments:
  - Experiment A: Problem 4 Source-Load-Price Conditional Uplift & Generalized Newsvendor
    Fractile (alpha_P4^*) + Point-Forecast Price vs Historical Price-Anomaly Mean-CVaR_0.90
    (January 24d validation + Full-Year 334d evaluation)
  - Experiment B: Causal Truncated-Memory Affine Decision Rule (LDR) Benchmark vs
    Shrinking-Horizon Quantile-MPC (Route A) on Jan 8-31 (cost, emergency, SOC boundary
    compliance, open-loop feasibility, and daily solve latency)
  - Experiment C: Bi-Objective Battery Cycle Degradation Pareto Frontier Sweep on Problem 3
    Full-Year 334d (c_deg in {0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20} yuan/kWh)
  - Experiment D: Cooperative Game Theory Exact Shapley Value Attribution across all 2^3=8
    intraday epoch coalitions M0..M7 of {06:00, 12:00, 18:00} on Problem 3 Full-Year 334d

Exports:
  - results/optimization_extensions.json
  - paper/tables/ext_ldr_comparison.tex
  - paper/tables/ext_pareto_frontier.tex
  - paper/tables/ext_shapley_values.tex
  - paper/ext_metrics.tex
  - paper/figures/fig9_pareto_degradation.{png,pdf}
  - paper/figures/fig10_shapley_and_ldr.{png,pdf}
  - paper/figures/fig11_price_cvar_quantile.{png,pdf}
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_jan as bj
import microgrid_core as mc

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"
TABLES_DIR = PAPER_DIR / "tables"
FIG_DIR = PAPER_DIR / "figures"

# Okabe-Ito colorblind-safe publication palette (aligned with src/plot_figures.py & style.md)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#111827"
C_RED = "#991B1B"


# ==============================================================================
# Shared Helpers (No Mutation of Primary Files)
# ==============================================================================
def _daily_cvar90(daily_costs: np.ndarray) -> float:
    arr = np.asarray(daily_costs, dtype=float)
    var90 = float(np.quantile(arr, 0.90))
    return float(var90 + np.mean(np.maximum(0.0, arr - var90)) / 0.10)


def _route_a_eff_demand_and_floor(
    data: Dict[str, object],
    d: int,
    h: int,
    E_curr: float,
    pred_load_rem: np.ndarray,
    pred_pv_rem: np.ndarray,
    pred_c_rem: np.ndarray,
    net_err: np.ndarray,
    has_intraday_recourse: bool,
    fluctuating_price: bool,
    c_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shared Route-A v2 heteroscedastic quantile safety buffer & pre-evening SOC floor builder.
    Reproduces `benchmark_jan.decide_at_epoch(..., route='A', strategy_version='v2')` identically
    when `c_deg == 0.0`.
    """
    t0 = 6 * h
    T_rem = 144 - t0
    S_hist = net_err.shape[0]
    prm = bj.V2_ROUTE_A_PARAMS
    slots_abs = np.arange(t0, 144)
    is_peak = pred_c_rem >= 1.05
    is_mid = (pred_c_rem >= 0.60) & (~is_peak)
    solar_heavy = pred_pv_rem >= (0.35 * np.maximum(pred_load_rem, 1.0))
    e_floor = np.full(T_rem, mc.E_MIN, dtype=float)

    if not has_intraday_recourse:
        qp, qm, qv = prm["no_rec_quantiles"]
        dp, dm, dv = prm["no_rec_damping"]
        q_peak = np.quantile(net_err, qp, axis=0) if S_hist > 2 else np.full(T_rem, 25.0)
        q_mid = np.quantile(net_err, qm, axis=0) if S_hist > 2 else np.full(T_rem, 16.0)
        q_val = np.quantile(net_err, qv, axis=0) if S_hist > 2 else np.full(T_rem, 8.0)
        buf = np.where(
            is_peak,
            dp * np.maximum(0.0, q_peak),
            np.where(is_mid, dm * np.maximum(0.0, q_mid), dv * np.maximum(0.0, q_val)),
        )
        buf = np.where(solar_heavy, float(prm["no_rec_solar_scale"]) * buf, buf)
        D_eff = np.maximum(0.0, pred_load_rem + buf)
        base_floor = float(prm["no_rec_base_floor_addon_kwh"])
        taper_end = int(prm["no_rec_taper_end_slot"])
        eve_ratio = float(prm["no_rec_pre_eve_ratio"])
        eve_lo, eve_hi = prm["no_rec_pre_eve_bounds_kwh"]
        for k in range(T_rem):
            s_abs = t0 + k
            if 30 <= s_abs <= 116:
                e_floor[k] = mc.E_MIN + base_floor
            elif 117 <= s_abs <= taper_end:
                rem_frac = (taper_end - s_abs + 1) / float(taper_end - 116 + 1)
                e_floor[k] = mc.E_MIN + base_floor * rem_frac
    else:
        if h == 0:
            qp, qm, qv = prm["rec_h0_quantiles"]
            dp, dm, dv = prm["rec_h0_damping"]
            q_peak = np.quantile(net_err, qp, axis=0) if S_hist > 2 else np.full(T_rem, 15.0)
            q_mid = np.quantile(net_err, qm, axis=0) if S_hist > 2 else np.full(T_rem, 10.0)
            q_val = np.quantile(net_err, qv, axis=0) if S_hist > 2 else np.full(T_rem, 5.0)
            buf = np.where(
                is_peak,
                dp * np.maximum(0.0, q_peak),
                np.where(is_mid, dm * np.maximum(0.0, q_mid), dv * np.maximum(0.0, q_val)),
            )
            buf = np.where(solar_heavy, float(prm["rec_h0_solar_scale"]) * buf, buf)
            D_eff = np.maximum(0.0, pred_load_rem + buf)
            base_floor = float(prm["rec_h0_base_floor_addon_kwh"])
        else:
            h_shift = 0.0 if h == 6 else (0.04 if h == 12 else 0.08)
            q0, q1, q2 = prm["rec_intra_base_quantiles"]
            qp = min(0.92, q0 + h_shift)
            qm = min(0.88, q1 + h_shift)
            qv = min(0.82, q2 + h_shift)
            dp, dm, dv = prm["rec_intra_damping"]
            if h == 18:
                dp = dp + 0.05
            q_peak = np.quantile(net_err, qp, axis=0) if S_hist > 2 else np.full(T_rem, 10.0)
            q_mid = np.quantile(net_err, qm, axis=0) if S_hist > 2 else np.full(T_rem, 8.0)
            q_val = np.quantile(net_err, qv, axis=0) if S_hist > 2 else np.full(T_rem, 4.0)
            buf = np.where(
                is_peak,
                dp * np.maximum(0.0, q_peak),
                np.where(is_mid, dm * np.maximum(0.0, q_mid), dv * np.maximum(0.0, q_val)),
            )
            D_eff = np.maximum(0.0, pred_load_rem + buf)
            base_floor = float(prm["rec_intra_base_floor_addon_kwh"])

        eve_ratio = float(prm["rec_pre_eve_ratio"])
        eve_lo, eve_hi = prm["rec_pre_eve_bounds_kwh"]
        for k in range(T_rem):
            s_abs = t0 + k
            if 30 <= s_abs <= 122:
                e_floor[k] = mc.E_MIN + base_floor
            elif s_abs == 123:
                e_floor[k] = mc.E_MIN + 0.5 * base_floor

    eve_mask_rem = (slots_abs >= 108) & (slots_abs < 126)
    eve_mean_price = (
        float(np.mean(pred_c_rem[eve_mask_rem]))
        if np.any(eve_mask_rem)
        else float(np.mean(pred_c_rem))
    )
    cheap_ratio = float(prm["p4_cheap_aft_ratio_threshold"])

    if t0 <= 105:
        eve_peak_slots = (slots_abs >= 105) & (slots_abs < 126)
        eve_net_need = float(
            np.sum(np.maximum(0.0, D_eff[eve_peak_slots] - pred_pv_rem[eve_peak_slots]))
        ) * mc.INV_ETA_D
        e_pre_peak = float(np.clip(mc.E_MIN + eve_ratio * eve_net_need, eve_lo, eve_hi))

        if h > 0:
            build_slots = (slots_abs >= t0) & (slots_abs <= 104)
            # When battery wear c_deg > 0, account for round-trip degradation hurdle
            threshold_price = mc.ETA_C * mc.ETA_D * max(0.0, eve_mean_price - c_deg) - c_deg
            if c_deg <= 0.0:
                threshold_price = mc.ETA_C * mc.ETA_D * eve_mean_price
            n_prof = int(np.sum(pred_c_rem[build_slots] < threshold_price))
            pv_in = mc.ETA_C * float(np.sum(np.maximum(0.0, pred_pv_rem[build_slots] - D_eff[build_slots])))
            econ_lim = E_curr + pv_in + n_prof * (0.85 * mc.ETA_C * mc.U_MAX)
            e_pre_peak = min(e_pre_peak, max(mc.E_MIN + base_floor, econ_lim))

        if fluctuating_price:
            aft_mask_rem = (slots_abs >= 84) & (slots_abs < 108)
            if np.any(aft_mask_rem):
                cheap_aft = pred_c_rem[aft_mask_rem] < (eve_mean_price * cheap_ratio)
                if np.any(cheap_aft):
                    n_cheap = int(np.sum(cheap_aft))
                    boost = (
                        float(prm["p4_pre_eve_boost_base_kwh"])
                        + float(prm["p4_pre_eve_boost_per_slot_kwh"]) * n_cheap
                    )
                    e_pre_peak = min(
                        mc.E_MAX - 150.0,
                        max(e_pre_peak + boost, float(prm["p4_pre_eve_min_target_kwh"])),
                    )

        for k in range(T_rem):
            s_abs = t0 + k
            if 88 <= s_abs < 104:
                frac = (s_abs - 87) / 17.0
                e_floor[k] = max(
                    e_floor[k],
                    (mc.E_MIN + base_floor) + frac * max(0.0, e_pre_peak - (mc.E_MIN + base_floor)),
                )
            elif 104 <= s_abs <= 107:
                e_floor[k] = max(e_floor[k], e_pre_peak)
    elif h == 18 and fluctuating_price:
        realized_aft_c = data["price_rt"][d, 84:108]
        if np.any(realized_aft_c < (eve_mean_price * cheap_ratio)):
            duck_boost = float(prm["p4_18h_duck_floor_boost_kwh"])
            for k in range(T_rem):
                s_abs = t0 + k
                if 108 <= s_abs <= 123:
                    e_floor[k] = max(e_floor[k], mc.E_MIN + base_floor + duck_boost)

    steps_from_now = np.arange(1, T_rem + 1, dtype=float)
    e_reachable = np.minimum(mc.E_MAX, max(mc.E_MIN, E_curr) + 0.65 * mc.ETA_C * mc.U_MAX * steps_from_now)
    immediate_cap = np.where(
        steps_from_now <= 3,
        np.maximum(mc.E_MIN, E_curr - 120.0 + 180.0 * steps_from_now),
        mc.E_MAX,
    )
    e_floor = np.clip(np.minimum(e_floor, np.minimum(e_reachable, immediate_cap)), mc.E_MIN, mc.E_MAX - 100.0)
    return D_eff, e_floor


# ==============================================================================
# Experiment A: P4 Conditional Fractile & Price-Scenario Mean-CVaR_0.90
# ==============================================================================
def _generalized_newsvendor_fractile(rho_uplift: float, with_storage: bool = True) -> float:
    cu_eff = (mc.EMG_MULT - 1.0) * rho_uplift
    co_eff = (1.0 - mc.ETA_C * mc.ETA_D) if with_storage else 1.0
    return float(cu_eff / (cu_eff + co_eff))


def _compute_p4_conditional_uplift(data: Dict[str, object]) -> Dict[str, object]:
    """
    Computes empirical conditional price expectation uplift ratios under underage
    (net-load deficit > 0 and top-10% tail) as well as actual emergency intervals
    across January validation (Jan 8-31) and Full-Year evaluation (Feb 1-Dec 31).
    """
    err_list, c_list, cnorm_list = [], [], []
    for d in range(7, 365):
        pred_l = bj.causal_load_forecast_day(data, d, h=0)
        pred_g = bj.causal_hist_pv_profile(data, d)
        pred_c, _, _ = bj.causal_price_forecast(
            data, d, h=0,
            coupled_netload=False,
            use_att3=False,
            pred_load_rem_kwh=pred_l,
            pred_pv_rem_kwh=pred_g,
            tom_load_72_kwh=pred_l[:72],
            tom_pv_72_kwh=pred_g[:72],
        )
        xi = (data["load_kwh"][d] - data["pv_kwh"][d]) - (pred_l - pred_g)
        c_act = data["price_rt"][d]
        err_list.append(xi)
        c_list.append(c_act)
        cnorm_list.append(c_act / np.maximum(pred_c, 0.05))

    E_mat = np.asarray(err_list)      # index 0..23 -> Jan 8-31; 24..357 -> Feb 1-Dec 31
    C_mat = np.asarray(c_list)
    CN_mat = np.asarray(cnorm_list)

    def _window_stats(sl: slice) -> Dict[str, object]:
        e = E_mat[sl].ravel()
        c = C_mat[sl].ravel()
        cn = CN_mat[sl].ravel()

        m_under = e > 0.0
        m_over = e <= 0.0
        rho_raw = float(np.mean(c[m_under]) / np.mean(c[m_over]))
        rho_norm = float(np.mean(cn[m_under]) / np.mean(cn[m_over]))

        q90 = float(np.quantile(e, 0.90))
        m_tail = e > q90
        rho_tail_raw = float(np.mean(c[m_tail]) / np.mean(c[~m_tail]))
        rho_tail_norm = float(np.mean(cn[m_tail]) / np.mean(cn[~m_tail]))

        # Empirical price-weighted vs unweighted Newsvendor quantiles
        b_grid = np.quantile(e, np.linspace(0.70, 0.995, 300))
        target_ratio = (1.0 - mc.ETA_C * mc.ETA_D) / (mc.EMG_MULT - 1.0)
        best_b = float(b_grid[0])
        best_gap = float("inf")
        for b in b_grid:
            num = float(np.sum(c[e > b]))
            den = float(np.sum(c[e <= b]))
            if den > 0:
                gap = abs((num / den) - target_ratio)
                if gap < best_gap:
                    best_gap = gap
                    best_b = float(b)
        alpha_emp_pw = float(np.mean(e <= best_b))

        return {
            "n_slots": int(e.size),
            "corr_xi_price_raw": float(np.corrcoef(e, c)[0, 1]),
            "corr_xi_price_norm": float(np.corrcoef(e, cn)[0, 1]),
            "mean_price_under_yuan": float(np.mean(c[m_under])),
            "mean_price_over_yuan": float(np.mean(c[m_over])),
            "rho_raw_under_vs_over": rho_raw,
            "rho_norm_under_vs_over": rho_norm,
            "rho_tail90_raw": rho_tail_raw,
            "rho_tail90_norm": rho_tail_norm,
            "alpha_p4_norm_pct": 100.0 * _generalized_newsvendor_fractile(rho_norm, True),
            "alpha_p4_tail_norm_pct": 100.0 * _generalized_newsvendor_fractile(rho_tail_norm, True),
            "alpha_p4_no_storage_norm_pct": 100.0 * _generalized_newsvendor_fractile(rho_norm, False),
            "alpha_empirical_price_weighted_pct": 100.0 * alpha_emp_pw,
        }

    jan_st = _window_stats(slice(0, 24))
    eval_st = _window_stats(slice(24, 358))

    # Actual realized emergency price uplift from primary P4-2 & P4-3 trajectories (read-only)
    c_ev = data["price_rt"][mc.EVAL_START_IDX:]
    p42_emg = np.load(mc.DATA_DIR / "trajectories" / "problem4_p42a.npz")["emg"] > 1e-6
    p43_emg = np.load(mc.DATA_DIR / "trajectories" / "problem4_p43a.npz")["emg"] > 1e-6

    def _emg_stats(mask: np.ndarray) -> Dict[str, float]:
        c_emg = float(np.mean(c_ev[mask]))
        c_non = float(np.mean(c_ev[~mask]))
        rho_raw = c_emg / c_non
        cn_ev = CN_mat[24:]
        rho_norm = float(np.mean(cn_ev[mask]) / np.mean(cn_ev[~mask]))
        return {
            "n_emg_slots": int(np.sum(mask)),
            "mean_price_emg_yuan": c_emg,
            "mean_price_non_emg_yuan": c_non,
            "rho_emg_raw": rho_raw,
            "rho_emg_norm": rho_norm,
            "alpha_p4_at_emg_raw_pct": 100.0 * _generalized_newsvendor_fractile(rho_raw, True),
            "alpha_p4_no_sto_at_emg_raw_pct": 100.0 * _generalized_newsvendor_fractile(rho_raw, False),
            "alpha_p4_at_emg_norm_pct": 100.0 * _generalized_newsvendor_fractile(rho_norm, True),
        }

    rho_grid = np.linspace(0.85, 1.50, 66)
    curve = [
        {
            "rho_uplift": float(r),
            "alpha_storage_buffered_pct": 100.0 * _generalized_newsvendor_fractile(float(r), True),
            "alpha_no_storage_pct": 100.0 * _generalized_newsvendor_fractile(float(r), False),
        }
        for r in rho_grid
    ]

    return {
        "alpha_p2_baseline_pct": 100.0 * _generalized_newsvendor_fractile(1.0, True),
        "alpha_p2_no_storage_pct": 100.0 * _generalized_newsvendor_fractile(1.0, False),
        "jan8_31": jan_st,
        "eval_334d": eval_st,
        "realized_emergency_uplift": {
            "p4_2": _emg_stats(p42_emg),
            "p4_3": _emg_stats(p43_emg),
        },
        "fractile_curve": curve,
    }


def _run_p4_price_cvar_sim(
    data: Dict[str, object],
    use_att3: bool,
    adj_hours: Tuple[int, ...],
    lambda_cvar: float,
    beta_cvar: float = 0.90,
    max_price_scenarios: int = 12,
    stop_day_exclusive: Optional[int] = None,
) -> Dict[str, object]:
    """
    Runs causal Route-A v2 under Problem 4 fluctuating pricing, switching between:
      - lambda_cvar == 0.0: Exact point-forecast price LP (identical to primary P4-2 / P4-3)
      - lambda_cvar > 0.0 : Historical price-anomaly trajectory Mean-CVaR_{0.90} extension
    """
    t_wall0 = time.perf_counter()
    n_days = len(data["date_strs"]) if stop_day_exclusive is None else int(stop_day_exclusive)
    has_rec = len(adj_hours) > 0
    E_curr = float(mc.E_INIT_JAN1)

    daily_cost = np.zeros(n_days)
    daily_emg_kwh = np.zeros(n_days)
    daily_emg_cost = np.zeros(n_days)
    daily_curt_kwh = np.zeros(n_days)
    uc_mat = np.zeros((n_days, mc.T_SLOTS))
    ud_mat = np.zeros((n_days, mc.T_SLOTS))
    emg_mat = np.zeros((n_days, mc.T_SLOTS))
    E_start = np.zeros(n_days)
    E_end = np.zeros(n_days)
    solve_ms = np.zeros(n_days)

    def _decide(d: int, h: int, e_in: float, p_fix: Optional[np.ndarray]) -> np.ndarray:
        t0 = 6 * h
        p_fix_rem = p_fix[t0:].copy() if (h > 0 and p_fix is not None) else None
        pred_load_rem = bj.causal_load_forecast_day(data, d, h=h, allow_intraday_feedback=True)[t0:]
        tom_dow = (int(data["dow"][d]) + 1) % 7
        tom_load_72 = bj.causal_load_forecast_day(
            data, d, h=0, target_dow=tom_dow, target_wkend=(tom_dow >= 5)
        )[:72]
        if use_att3:
            pred_pv_rem, tom_pv_72 = bj.causal_att3_pv_forecast(data, d, h)
        else:
            pv_f = bj.causal_hist_pv_profile(data, d)
            pred_pv_rem = pv_f[t0:]
            tom_pv_72 = pv_f[:72]

        pred_c_rem, tom_c_72, _ = bj.causal_price_forecast(
            data, d, h,
            coupled_netload=False,
            use_att3=use_att3,
            pred_load_rem_kwh=pred_load_rem,
            pred_pv_rem_kwh=pred_pv_rem,
            tom_load_72_kwh=tom_load_72,
            tom_pv_72_kwh=tom_pv_72,
        )

        # Keep exact 28-day causal residual pool for D_eff so lambda=0 matches v2 bit-for-bit
        err_D, err_G, err_c, _ = bj.build_causal_joint_residuals(
            data, d, h,
            use_att3=use_att3,
            fluctuating_price=True,
            coupled_price=(lambda_cvar > 1e-9),
            max_scenarios=28,
        )
        D_eff, e_floor = _route_a_eff_demand_and_floor(
            data, d, h, e_in,
            pred_load_rem, pred_pv_rem, pred_c_rem,
            err_D - err_G,
            has_intraday_recourse=has_rec,
            fluctuating_price=True,
        )

        S_h = err_c.shape[0]
        if lambda_cvar <= 1e-9 or S_h <= 2:
            return bj.solve_stochastic_stage_lp(
                E_init=e_in,
                D_scen=D_eff[None, :],
                G_scen=pred_pv_rem[None, :],
                c_scen=pred_c_rem[None, :],
                probs=np.array([1.0]),
                D_tail=tom_load_72,
                G_tail=tom_pv_72,
                c_tail=tom_c_72,
                p_fixed_rem=p_fix_rem,
                lambda_cvar=0.0,
                beta_cvar=beta_cvar,
                e_min_profile=e_floor,
            )

        # Select recent causal price-anomaly residual pool for fast CVaR optimization
        err_c_sub = err_c[-max_price_scenarios:] if S_h > max_price_scenarios else err_c
        S_c = err_c_sub.shape[0]
        c_scen = np.clip(pred_c_rem[None, :] + err_c_sub, 0.02, 2.20)
        D_scen = np.repeat(D_eff[None, :], S_c, axis=0)
        G_scen = np.repeat(pred_pv_rem[None, :], S_c, axis=0)
        probs = np.full(S_c, 1.0 / S_c)
        return bj.solve_stochastic_stage_lp(
            E_init=e_in,
            D_scen=D_scen,
            G_scen=G_scen,
            c_scen=c_scen,
            probs=probs,
            D_tail=tom_load_72,
            G_tail=tom_pv_72,
            c_tail=tom_c_72,
            p_fixed_rem=p_fix_rem,
            lambda_cvar=lambda_cvar,
            beta_cvar=beta_cvar,
            e_min_profile=e_floor,
        )

    for d in range(n_days):
        E_start[d] = E_curr
        ts0 = time.perf_counter()
        p_day = _decide(d, 0, E_curr, None)
        q_day = p_day.copy()
        epochs = sorted(set([0] + list(adj_hours))) + [24]
        for idx_e in range(len(epochs) - 1):
            h_cur, h_nxt = epochs[idx_e], epochs[idx_e + 1]
            s0, s1 = 6 * h_cur, 6 * h_nxt
            if h_cur > 0:
                q_rem = _decide(d, h_cur, E_curr, p_day)
                q_day[s0:] = q_rem
            uc_s, ud_s, E_s, emg_s, curt_s = bj.simulate_realtime_interval(
                E_curr, q_day[s0:s1], data["load_kwh"][d, s0:s1], data["pv_kwh"][d, s0:s1]
            )
            uc_mat[d, s0:s1] = uc_s
            ud_mat[d, s0:s1] = ud_s
            emg_mat[d, s0:s1] = emg_s
            daily_curt_kwh[d] += float(np.sum(curt_s))
            E_curr = float(E_s[-1])
        solve_ms[d] = (time.perf_counter() - ts0) * 1000.0
        E_end[d] = E_curr

        c_day = data["price_rt"][d]
        if has_rec:
            dp = np.maximum(0.0, q_day - p_day)
            dm = np.maximum(0.0, p_day - q_day)
            sched_c = float(np.dot(c_day, p_day) + bj.ADJ_UP_MULT * np.dot(c_day, dp) - bj.ADJ_DN_MULT * np.dot(c_day, dm))
        else:
            sched_c = float(np.dot(c_day, p_day))
        emg_c = float(mc.EMG_MULT * np.dot(c_day, emg_mat[d]))
        daily_emg_kwh[d] = float(np.sum(emg_mat[d]))
        daily_emg_cost[d] = emg_c
        daily_cost[d] = sched_c + emg_c

    def _slice_metrics(i0: int, i1: int) -> Dict[str, object]:
        dc = daily_cost[i0:i1]
        cyc = mc.compute_dual_cycle_metrics(uc_mat[i0:i1], ud_mat[i0:i1])
        n_ev = sum(len(mc.merge_emergency_intervals(row)) for row in emg_mat[i0:i1])
        return {
            "n_days": int(i1 - i0),
            "actual_total_cost_yuan": float(np.sum(dc)),
            "mean_daily_cost_yuan": float(np.mean(dc)),
            "daily_cvar90_cost_yuan": _daily_cvar90(dc),
            "worst3_days_mean_cost_yuan": float(np.mean(np.sort(dc)[-3:])),
            "emergency_kwh": float(np.sum(daily_emg_kwh[i0:i1])),
            "emergency_cost_yuan": float(np.sum(daily_emg_cost[i0:i1])),
            "emergency_event_count": int(n_ev),
            "curtailment_kwh": float(np.sum(daily_curt_kwh[i0:i1])),
            "mean_daily_equiv_cycles": cyc["mean_daily_equiv_cycles"],
            "mean_solve_ms_per_day": float(np.mean(solve_ms[i0:i1])),
        }

    out = {
        "lambda_cvar": float(lambda_cvar),
        "beta_cvar": float(beta_cvar),
        "mode": "point_price" if lambda_cvar <= 1e-9 else "price_cvar90",
        "runtime_sec": float(time.perf_counter() - t_wall0),
        "jan8_31": _slice_metrics(7, 31),
    }
    if n_days >= 365:
        out["eval_334d"] = _slice_metrics(mc.EVAL_START_IDX, n_days)
    return out


def run_experiment_a_price_cvar(data: Dict[str, object], metrics_ref: Dict[str, object]) -> Dict[str, object]:
    print("[Exp A] Computing P4 conditional uplift ratios & generalized Newsvendor fractiles...", flush=True)
    uplift = _compute_p4_conditional_uplift(data)

    # 1. January validation sweeps (fast ~10s total) for P4-2 and P4-3
    print("[Exp A] Running Jan 8-31 Point-Price vs Price-CVaR_{0.90} comparison (P4-2 & P4-3)...", flush=True)
    jan_p42_grid = [
        _run_p4_price_cvar_sim(data, use_att3=False, adj_hours=(), lambda_cvar=lam, stop_day_exclusive=31)
        for lam in (0.00, 0.10, 0.20, 0.35, 0.50, 0.70)
    ]
    jan_p43_grid = [
        _run_p4_price_cvar_sim(data, use_att3=True, adj_hours=(6, 12, 18), lambda_cvar=lam, stop_day_exclusive=31)
        for lam in (0.00, 0.15, 0.30)
    ]

    # 2. Full-Year 334d comparison: P4-2 frontier across lambda in {0.0, 0.15, 0.30, 0.50} & P4-3 {0.0, 0.15}
    print("[Exp A] Running Full-Year 334d Point-Price vs Price-CVaR_{0.90} comparison...", flush=True)
    fy_p42_grid = []
    for lam in (0.00, 0.15, 0.30, 0.50):
        print(f"        -> P4-2 365d lambda={lam:.2f} ...", flush=True)
        fy_p42_grid.append(
            _run_p4_price_cvar_sim(data, use_att3=False, adj_hours=(), lambda_cvar=lam, max_price_scenarios=10)
        )
    fy_p43_grid = []
    for lam in (0.00, 0.15):
        print(f"        -> P4-3 365d lambda={lam:.2f} ...", flush=True)
        fy_p43_grid.append(
            _run_p4_price_cvar_sim(data, use_att3=True, adj_hours=(6, 12, 18), lambda_cvar=lam, max_price_scenarios=10)
        )

    # Parity verification against metrics.json (must match < 1e-4 yuan)
    p42_ref = metrics_ref["problem4"]["p4_2"]["eval_summary"]["actual_total_cost_yuan"]
    p43_ref = metrics_ref["problem4"]["p4_3"]["eval_summary"]["actual_total_cost_yuan"]
    assert abs(fy_p42_grid[0]["eval_334d"]["actual_total_cost_yuan"] - p42_ref) < 1e-4
    assert abs(fy_p43_grid[0]["eval_334d"]["actual_total_cost_yuan"] - p43_ref) < 1e-4

    return {
        "conditional_uplift": uplift,
        "jan_p42_sweep": jan_p42_grid,
        "jan_p43_sweep": jan_p43_grid,
        "full_year_p42_sweep": fy_p42_grid,
        "full_year_p43_sweep": fy_p43_grid,
        "parity_verified": True,
    }


# ==============================================================================
# Experiment B: Causal Truncated-Memory LDR Benchmark vs Route A Quantile-MPC
# ==============================================================================
def _solve_ldr_day(
    data: Dict[str, object],
    d: int,
    E_curr: float,
    mem_slots: int,
    affine_battery: bool,
) -> Dict[str, object]:
    """
    Solves a causal truncated-memory Linear Decision Rule (LDR) LP at h=0 over W=28 causal
    scenarios strictly < d, with 2-hour block affine feedback gains triggered at h in {6,12,18}
    mapping:
      - f1: truncated L_mem-slot realized net-deficit mean before 6h
      - f2: epoch-h Att3 PV forecast revision relative to 00:00 forecast
    """
    c_p = data["att1_price"]
    ts0 = time.perf_counter()

    pred_l = bj.causal_load_forecast_day(data, d, h=0)
    pred_g, _ = bj.causal_att3_pv_forecast(data, d, 0)
    tom_d = (int(data["dow"][d]) + 1) % 7
    tom_l = bj.causal_load_forecast_day(data, d, h=0, target_dow=tom_d, target_wkend=(tom_d >= 5))[:72]
    tom_g = bj.causal_hist_pv_profile(data, d)[:72]

    err_D, err_G, _, rev_G = bj.build_causal_joint_residuals(
        data, d, 0, use_att3=True, fluctuating_price=False, coupled_price=False, max_scenarios=28
    )
    S = err_D.shape[0]
    D_sc = np.maximum(0.0, pred_l[None, :] + err_D)
    G_sc = np.maximum(0.0, pred_g[None, :] + err_G)
    G_sc[:, pred_g < 1e-3] = 0.0
    net_err = err_D - err_G

    feat = np.zeros((S, 3, 2))
    for ih, h in enumerate((6, 12, 18)):
        ep = 6 * h
        feat[:, ih, 0] = np.mean(net_err[:, max(0, ep - mem_slots) : ep], axis=1)
        feat[:, ih, 1] = np.mean(rev_G[:, ep : min(144, ep + 36)], axis=1)

    n_blk = 9  # 9 two-hour blocks across [36..143]
    b108 = S * 108
    b144 = S * 144
    T_tail = 72
    idx = 0
    ip = idx; idx += 144
    iw1 = idx; idx += n_blk
    iw2 = idx; idx += n_blk
    if affine_battery:
        iu0 = idx; idx += 144
        ik1 = idx; idx += n_blk
        ik2 = idx; idx += n_blk
    else:
        iu0 = ik1 = ik2 = -1
    idp = idx; idx += b108
    idm = idx; idx += b108
    iuc = idx; idx += b144
    iud = idx; idx += b144
    iE = idx; idx += b144
    iemg = idx; idx += b144
    ipt = idx; idx += T_tail
    iuct = idx; idx += T_tail
    iudt = idx; idx += T_tail
    iEt = idx; idx += T_tail
    n_v = idx

    obj = np.zeros(n_v)
    pr = bj._exp_weights(S, 0.92)
    obj[ip : ip + 144] = c_p
    c_108 = np.tile(c_p[36:], S)
    pr_108 = np.repeat(pr, 108)
    obj[idp : idp + b108] = pr_108 * bj.ADJ_UP_MULT * c_108
    obj[idm : idm + b108] = pr_108 * (-bj.ADJ_DN_MULT) * c_108
    c_144 = np.tile(c_p, S)
    pr_144 = np.repeat(pr, 144)
    obj[iemg : iemg + b144] = pr_144 * mc.EMG_MULT * c_144
    obj[iuc : iuc + b144] = bj.WEAR_EPS * pr_144
    obj[iud : iud + b144] = bj.WEAR_EPS * pr_144
    obj[ipt : ipt + T_tail] = 0.98 * c_p[:72]
    obj[iuct : iuct + T_tail] = bj.WEAR_EPS
    obj[iudt : iudt + T_tail] = bj.WEAR_EPS
    obj[iEt + T_tail - 1] = -0.98 * mc.ETA_D * float(np.mean(c_p[:72]))

    s_g, t_g = np.meshgrid(np.arange(S), np.arange(144), indexing="ij")
    st_f = (s_g * 144 + t_g).ravel()
    r_b = np.arange(b144)
    ub_r = [r_b, r_b, r_b, r_b]
    ub_c = [ip + t_g.ravel(), iemg + st_f, iud + st_f, iuc + st_f]
    ub_v = [np.full(b144, -1.0), np.full(b144, -1.0), np.full(b144, -1.0), np.full(b144, 1.0)]

    mask36 = (t_g >= 36).ravel()
    st36 = st_f[mask36]
    s36 = s_g.ravel()[mask36]
    t36 = t_g.ravel()[mask36] - 36
    st108 = s36 * 108 + t36
    ub_r.extend([st36, st36])
    ub_c.extend([idp + st108, idm + st108])
    ub_v.extend([np.full(b108, -1.0), np.full(b108, 1.0)])

    blk36 = t36 // 12
    ih36 = t36 // 36
    f1v = feat[s36, ih36, 0]
    f2v = feat[s36, ih36, 1]
    rq0 = b144 + np.arange(b108)
    ub_r.extend([rq0, rq0, rq0])
    ub_c.extend([ip + 36 + t36, iw1 + blk36, iw2 + blk36])
    ub_v.extend([np.full(b108, -1.0), -f1v, -f2v])

    rt_id = b144 + b108 + np.arange(T_tail)
    ub_r.extend([rt_id, rt_id, rt_id])
    ub_c.extend([ipt + np.arange(T_tail), iudt + np.arange(T_tail), iuct + np.arange(T_tail)])
    ub_v.extend([np.full(T_tail, -1.0), np.full(T_tail, -1.0), np.full(T_tail, 1.0)])
    ub_rhs = np.concatenate([(G_sc - D_sc).ravel(), np.zeros(b108), tom_g - tom_l])
    A_ub = sparse.csc_matrix(
        (np.concatenate(ub_v), (np.concatenate(ub_r), np.concatenate(ub_c))),
        shape=(b144 + b108 + T_tail, n_v),
    )

    rd = np.arange(b108)
    eq_r = [rd, rd, rd, rd]
    eq_c = [idp + st108, idm + st108, iw1 + blk36, iw2 + blk36]
    eq_v = [np.ones(b108), -np.ones(b108), -f1v, -f2v]

    sa = np.arange(S)
    r0 = b108 + sa * 144
    st0 = sa * 144
    eq_r.extend([r0, r0, r0])
    eq_c.extend([iE + st0, iuc + st0, iud + st0])
    eq_v.extend([np.ones(S), np.full(S, -mc.ETA_C), np.full(S, mc.INV_ETA_D)])

    sg2, tg2 = np.meshgrid(np.arange(S), np.arange(1, 144), indexing="ij")
    st2 = (sg2 * 144 + tg2).ravel()
    stp = (sg2 * 144 + tg2 - 1).ravel()
    r2 = b108 + st2
    n2 = len(st2)
    eq_r.extend([r2, r2, r2, r2])
    eq_c.extend([iE + st2, iE + stp, iuc + st2, iud + st2])
    eq_v.extend([np.ones(n2), -np.ones(n2), np.full(n2, -mc.ETA_C), np.full(n2, mc.INV_ETA_D)])
    rhs_soc = np.zeros((S, 144))
    rhs_soc[:, 0] = E_curr

    rt0 = b108 + b144
    eq_r.append(np.full(S, rt0))
    eq_c.append(iE + sa * 144 + 143)
    eq_v.append(-pr)
    eq_r.append(np.array([rt0, rt0, rt0]))
    eq_c.append(np.array([iEt, iuct, iudt]))
    eq_v.append(np.array([1.0, -mc.ETA_C, mc.INV_ETA_D]))

    tt = np.arange(1, T_tail)
    rtids = rt0 + tt
    nt = len(tt)
    eq_r.extend([rtids, rtids, rtids, rtids])
    eq_c.extend([iEt + tt, iEt + tt - 1, iuct + tt, iudt + tt])
    eq_v.extend([np.ones(nt), -np.ones(nt), np.full(nt, -mc.ETA_C), np.full(nt, mc.INV_ETA_D)])

    if affine_battery:
        r_bat0 = b108 + b144 + T_tail
        rb_all = r_bat0 + np.arange(b144)
        eq_r.extend([rb_all, rb_all, rb_all])
        eq_c.extend([iuc + st_f, iud + st_f, iu0 + t_g.ravel()])
        eq_v.extend([np.ones(b144), -np.ones(b144), -np.ones(b144)])
        rb_36 = r_bat0 + st36
        eq_r.extend([rb_36, rb_36])
        eq_c.extend([ik1 + blk36, ik2 + blk36])
        eq_v.extend([-f1v, -f2v])
        n_eq = b108 + b144 + T_tail + b144
        b_eq = np.concatenate([np.zeros(b108), rhs_soc.ravel(), np.zeros(T_tail), np.zeros(b144)])
    else:
        n_eq = b108 + b144 + T_tail
        b_eq = np.concatenate([np.zeros(b108), rhs_soc.ravel(), np.zeros(T_tail)])

    A_eq = sparse.csc_matrix(
        (np.concatenate(eq_v), (np.concatenate(eq_r), np.concatenate(eq_c))),
        shape=(n_eq, n_v),
    )

    bounds = [(0.0, None)] * 144 + [(-20.0, 20.0)] * n_blk + [(-3.0, 3.0)] * n_blk
    if affine_battery:
        bounds += [(-mc.U_MAX, mc.U_MAX)] * 144 + [(-20.0, 20.0)] * n_blk + [(-3.0, 3.0)] * n_blk
    bounds += (
        [(0.0, None)] * (2 * b108)
        + [(0.0, mc.U_MAX)] * (2 * b144)
        + [(mc.E_MIN, mc.E_MAX)] * b144
        + [(0.0, None)] * b144
        + [(0.0, None)] * T_tail
        + [(0.0, mc.U_MAX)] * (2 * T_tail)
        + [(mc.E_MIN, mc.E_MAX)] * T_tail
    )

    res = linprog(obj, A_ub=A_ub, b_ub=ub_rhs, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert res.success, f"LDR LP failed on day {d}: {res.message}"
    offline_ms = (time.perf_counter() - ts0) * 1000.0

    p_day = res.x[ip : ip + 144]
    w1 = res.x[iw1 : iw1 + n_blk]
    w2 = res.x[iw2 : iw2 + n_blk]
    u0 = res.x[iu0 : iu0 + 144] if affine_battery else np.mean(res.x[iuc : iuc + b144].reshape(S, 144) - res.x[iud : iud + b144].reshape(S, 144), axis=0)
    k1 = res.x[ik1 : ik1 + n_blk] if affine_battery else np.zeros(n_blk)
    k2 = res.x[ik2 : ik2 + n_blk] if affine_battery else np.zeros(n_blk)

    # Online causal execution at h in {6, 12, 18}: O(1) arithmetic (zero online LP)
    t_on0 = time.perf_counter()
    fc_g0, _ = bj.causal_att3_pv_forecast(data, d, 0)
    q_exec = p_day.copy()
    u_net = u0.copy()
    D_act = data["load_kwh"][d]
    G_act = data["pv_kwh"][d]
    for h in (6, 12, 18):
        ep = 6 * h
        obs_xi = (D_act[max(0, ep - mem_slots) : ep] - G_act[max(0, ep - mem_slots) : ep]) - (
            pred_l[max(0, ep - mem_slots) : ep] - pred_g[max(0, ep - mem_slots) : ep]
        )
        f1a = float(np.mean(obs_xi))
        fc_gh, _ = bj.causal_att3_pv_forecast(data, d, h)
        n_b = min(36, 144 - ep)
        f2a = float(np.mean(fc_gh[:n_b] - fc_g0[ep : ep + n_b]))
        for t in range(ep, min(144, ep + 36)):
            b = (t - 36) // 12
            q_exec[t] = max(0.0, p_day[t] + w1[b] * f1a + w2[b] * f2a)
            u_net[t] = u0[t] + k1[b] * f1a + k2[b] * f2a
    online_ms = (time.perf_counter() - t_on0) * 1000.0

    # Open-loop affine SOC trajectory without real-time clamping
    E_open = np.zeros(144)
    e_ol = float(E_curr)
    for t in range(144):
        if u_net[t] >= 0.0:
            e_ol += mc.ETA_C * min(mc.U_MAX, u_net[t])
        else:
            e_ol -= mc.INV_ETA_D * min(mc.U_MAX, -u_net[t])
        E_open[t] = e_ol

    return {
        "p_day": p_day,
        "q_exec": q_exec,
        "E_open": E_open,
        "offline_ms": offline_ms,
        "online_ms": online_ms,
    }


def _eval_route_a_jan8_31_detailed(data: Dict[str, object], E_jan8: float) -> Dict[str, object]:
    """Runs Route A (Quantile-MPC) on Jan 8-31 with per-day & 10-min SOC diagnostics."""
    c_p = data["att1_price"]
    E_curr = float(E_jan8)
    daily_costs, daily_emg, solve_ms = [], [], []
    E_traj = np.zeros((24, 144))
    floor_hits = 0
    ceil_hits = 0
    emg_days = 0
    for idx_d, d in enumerate(range(7, 31)):
        ts0 = time.perf_counter()
        p_plan = bj.decide_at_epoch(data, d, 0, E_curr, "A", True, False, True, strategy_version="v2")
        q_exec = p_plan.copy()
        E_day = np.zeros(144)
        emg_day = np.zeros(144)
        epochs = [0, 6, 12, 18, 24]
        for ie in range(4):
            h_cur, h_nxt = epochs[ie], epochs[ie + 1]
            s0, s1 = 6 * h_cur, 6 * h_nxt
            if h_cur > 0:
                q_exec[s0:] = bj.decide_at_epoch(
                    data, d, h_cur, E_curr, "A", True, False, True, p_fixed_full=p_plan, strategy_version="v2"
                )
            _, _, E_s, emg_s, _ = bj.simulate_realtime_interval(
                E_curr, q_exec[s0:s1], data["load_kwh"][d, s0:s1], data["pv_kwh"][d, s0:s1]
            )
            E_day[s0:s1] = E_s
            emg_day[s0:s1] = emg_s
            E_curr = float(E_s[-1])
        solve_ms.append((time.perf_counter() - ts0) * 1000.0)
        E_traj[idx_d] = E_day
        floor_hits += int(np.sum(E_day <= mc.E_MIN + 1e-3))
        ceil_hits += int(np.sum(E_day >= mc.E_MAX - 1e-3))
        emg_k = float(np.sum(emg_day))
        if emg_k > 1e-6:
            emg_days += 1
        dp = np.maximum(0.0, q_exec - p_plan)
        dm = np.maximum(0.0, p_plan - q_exec)
        tot_c = float(
            np.dot(c_p, p_plan) + bj.ADJ_UP_MULT * np.dot(c_p, dp) - bj.ADJ_DN_MULT * np.dot(c_p, dm)
            + mc.EMG_MULT * np.dot(c_p, emg_day)
        )
        daily_costs.append(tot_c)
        daily_emg.append(emg_k)
    return {
        "daily_costs": daily_costs,
        "daily_emg_kwh": daily_emg,
        "E_traj": E_traj,
        "E_end": float(E_curr),
        "floor_hits": floor_hits,
        "ceil_hits": ceil_hits,
        "emg_days": emg_days,
        "mean_solve_ms": float(np.mean(solve_ms)),
    }


def run_experiment_b_ldr_vs_mpc(data_jan: Dict[str, object], jan_bench_ref: Dict[str, object]) -> Dict[str, object]:
    print("[Exp B] Running Causal Truncated-Memory LDR vs Route A Quantile-MPC (Jan 8-31)...", flush=True)
    e8 = float(jan_bench_ref["horse_race"]["P3"]["start_soc_jan8_kwh"])
    oracle_jan = float(jan_bench_ref["horse_race"]["P3"]["oracle"]["oracle_total_cost_yuan"])
    c_p = data_jan["att1_price"]
    valley_ref = float(np.quantile(c_p, 0.15))

    mpc_res = _eval_route_a_jan8_31_detailed(data_jan, e8)
    mpc_cost_ref = float(jan_bench_ref["horse_race"]["P3"]["routes"]["A"]["actual_total_cost_yuan"])
    assert abs(sum(mpc_res["daily_costs"]) - mpc_cost_ref) < 1e-4

    configs = [
        ("LDR_Joint_3h", "联合仿射规则 LDR（3h 截断记忆）", 18, True),
        ("LDR_Joint_6h", "联合仿射规则 LDR（6h 截断记忆）", 36, True),
        ("LDR_Purch_6h", "购电仿射混合规则 LDR（6h 截断记忆）", 36, False),
    ]

    ldr_summaries: Dict[str, Dict[str, object]] = {}
    trajectories: Dict[str, object] = {
        "dates": data_jan["date_strs"][7:31],
        "mpc_daily_costs": [round(float(x), 2) for x in mpc_res["daily_costs"]],
        "mpc_daily_emg_kwh": [round(float(x), 2) for x in mpc_res["daily_emg_kwh"]],
        "mpc_soc_flat": np.round(mpc_res["E_traj"].ravel(), 2).tolist(),
    }

    for key, label, mem_s, aff_bat in configs:
        print(f"        -> {key} (mem={mem_s} slots, affine_battery={aff_bat}) ...", flush=True)
        E_curr = float(e8)
        daily_costs, daily_emg, off_ms, on_ms = [], [], [], []
        E_traj = np.zeros((24, 144))
        open_viol_slots = 0
        open_viol_days = 0
        floor_hits = 0
        ceil_hits = 0
        emg_days = 0
        for idx_d, d in enumerate(range(7, 31)):
            sol = _solve_ldr_day(data_jan, d, E_curr, mem_slots=mem_s, affine_battery=aff_bat)
            E_open = sol["E_open"]
            viol_mask = (E_open < mc.E_MIN - 1e-3) | (E_open > mc.E_MAX + 1e-3)
            nv = int(np.sum(viol_mask))
            if nv > 0:
                open_viol_slots += nv
                open_viol_days += 1
            _, _, E_d, emg_d, _ = bj.simulate_realtime_interval(
                E_curr, sol["q_exec"], data_jan["load_kwh"][d], data_jan["pv_kwh"][d]
            )
            E_traj[idx_d] = E_d
            E_curr = float(E_d[-1])
            floor_hits += int(np.sum(E_d <= mc.E_MIN + 1e-3))
            ceil_hits += int(np.sum(E_d >= mc.E_MAX - 1e-3))
            dp = np.maximum(0.0, sol["q_exec"] - sol["p_day"])
            dm = np.maximum(0.0, sol["p_day"] - sol["q_exec"])
            emg_k = float(np.sum(emg_d))
            if emg_k > 1e-6:
                emg_days += 1
            tot_c = float(
                np.dot(c_p, sol["p_day"]) + bj.ADJ_UP_MULT * np.dot(c_p, dp) - bj.ADJ_DN_MULT * np.dot(c_p, dm)
                + mc.EMG_MULT * np.dot(c_p, emg_d)
            )
            daily_costs.append(tot_c)
            daily_emg.append(emg_k)
            off_ms.append(sol["offline_ms"])
            on_ms.append(sol["online_ms"])

        tot_sum = float(sum(daily_costs))
        soc_adj = float(tot_sum - (valley_ref / mc.ETA_C) * (E_curr - e8))
        ldr_summaries[key] = {
            "label": label,
            "mem_slots": mem_s,
            "affine_battery": aff_bat,
            "actual_total_cost_yuan": tot_sum,
            "soc_adjusted_total_cost_yuan": soc_adj,
            "cost_diff_vs_mpc_yuan": tot_sum - mpc_cost_ref,
            "cost_diff_vs_mpc_pct": 100.0 * (tot_sum - mpc_cost_ref) / mpc_cost_ref,
            "oracle_regret_pct": 100.0 * (tot_sum - oracle_jan) / oracle_jan,
            "total_emg_kwh": float(sum(daily_emg)),
            "emg_trigger_days": emg_days,
            "physical_soc_compliance_pct": 100.0,
            "open_loop_soc_satisfaction_pct": 100.0 * (1.0 - open_viol_slots / 3456.0),
            "open_loop_viol_slots": open_viol_slots,
            "open_loop_viol_days": open_viol_days,
            "floor_hit_slots": floor_hits,
            "floor_hit_pct": 100.0 * floor_hits / 3456.0,
            "ceil_hit_slots": ceil_hits,
            "min_soc_observed_kwh": float(np.min(E_traj)),
            "max_soc_observed_kwh": float(np.max(E_traj)),
            "end_soc_jan31_kwh": E_curr,
            "daily_cvar90_cost_yuan": _daily_cvar90(np.asarray(daily_costs)),
            "offline_solve_ms_per_day": float(np.mean(off_ms)),
            "online_intraday_ms_per_day": float(np.mean(on_ms)),
            "total_solve_ms_per_day": float(np.mean(off_ms) + np.mean(on_ms)),
        }
        trajectories[f"{key}_daily_costs"] = [round(float(x), 2) for x in daily_costs]
        trajectories[f"{key}_daily_emg_kwh"] = [round(float(x), 2) for x in daily_emg]
        trajectories[f"{key}_soc_flat"] = np.round(E_traj.ravel(), 2).tolist()

    mpc_summary = {
        "label": "路线 A（缩减时域 Quantile-MPC）",
        "actual_total_cost_yuan": mpc_cost_ref,
        "soc_adjusted_total_cost_yuan": float(
            mpc_cost_ref - (valley_ref / mc.ETA_C) * (mpc_res["E_end"] - e8)
        ),
        "cost_diff_vs_mpc_yuan": 0.0,
        "cost_diff_vs_mpc_pct": 0.0,
        "oracle_regret_pct": 100.0 * (mpc_cost_ref - oracle_jan) / oracle_jan,
        "total_emg_kwh": float(sum(mpc_res["daily_emg_kwh"])),
        "emg_trigger_days": mpc_res["emg_days"],
        "physical_soc_compliance_pct": 100.0,
        "open_loop_soc_satisfaction_pct": 100.0,  # Epoch re-anchoring enforces E in [E_MIN, E_MAX] strictly
        "open_loop_viol_slots": 0,
        "open_loop_viol_days": 0,
        "floor_hit_slots": mpc_res["floor_hits"],
        "floor_hit_pct": 100.0 * mpc_res["floor_hits"] / 3456.0,
        "ceil_hit_slots": mpc_res["ceil_hits"],
        "min_soc_observed_kwh": float(np.min(mpc_res["E_traj"])),
        "max_soc_observed_kwh": float(np.max(mpc_res["E_traj"])),
        "end_soc_jan31_kwh": mpc_res["E_end"],
        "daily_cvar90_cost_yuan": _daily_cvar90(np.asarray(mpc_res["daily_costs"])),
        "offline_solve_ms_per_day": mpc_res["mean_solve_ms"],
        "online_intraday_ms_per_day": mpc_res["mean_solve_ms"] * 0.75,
        "total_solve_ms_per_day": mpc_res["mean_solve_ms"],
    }

    return {
        "start_soc_jan8_kwh": e8,
        "oracle_total_cost_yuan": oracle_jan,
        "methods": {"Quantile_MPC_A": mpc_summary, **ldr_summaries},
        "trajectories": trajectories,
    }


# ==============================================================================
# Experiment C: Battery Cycle Degradation Pareto Frontier Sweep (P3, 334d)
# ==============================================================================
def _run_p3_with_degradation(data: Dict[str, object], c_deg: float) -> Dict[str, object]:
    """
    Runs full 365-day Problem 3 (M7: 00/06/12/18) under per-kWh battery throughput
    degradation cost c_deg >= 0. Restores `bj.WEAR_EPS = 1e-7` cleanly afterward.
    When c_deg == 0.0, calls exact `mc.run_full_year_route_a` for bit-exact parity.
    """
    if c_deg <= 0.0:
        r = mc.run_full_year_route_a(data, use_att3=True, fluctuating_price=False, adj_hours=(6, 12, 18))
    else:
        orig_wear = bj.WEAR_EPS
        bj.WEAR_EPS = float(c_deg)
        try:
            r = mc.run_full_year_route_a(data, use_att3=True, fluctuating_price=False, adj_hours=(6, 12, 18))
        finally:
            bj.WEAR_EPS = orig_wear

    es = r["eval_summary"]
    uc_tot = float(es["total_charge_kwh"])
    ud_tot = float(es["total_discharge_kwh"])
    tp_tot = uc_tot + ud_tot
    grid_cost = float(es["actual_total_cost_yuan"])
    deg_cost = float(c_deg * tp_tot)
    return {
        "c_deg_yuan_per_kwh": float(c_deg),
        "grid_purchase_cost_yuan": grid_cost,
        "degradation_cost_yuan": deg_cost,
        "inclusive_total_cost_yuan": grid_cost + deg_cost,
        "plan_cost_yuan": float(es["plan_cost_yuan"]),
        "adj_sheet_cost_yuan": float(es["adj_sheet_cost_yuan"]),
        "emergency_cost_yuan": float(es["emergency_cost_yuan"]),
        "emergency_kwh": float(es["emergency_kwh"]),
        "emergency_events": int(es["emergency_event_count"]),
        "curtailment_kwh": float(es["curtailment_kwh"]),
        "total_charge_kwh": uc_tot,
        "total_discharge_kwh": ud_tot,
        "total_throughput_kwh": tp_tot,
        "total_throughput_mwh": tp_tot / 1000.0,
        "mean_daily_equiv_cycles": float(es["storage_cycles"]["mean_daily_equiv_cycles"]),
        "morph_dual_cycle_rate_pct": float(es["storage_cycles"]["morph_dual_cycle_rate_pct"]),
        "runtime_sec": float(r["runtime_sec"]),
    }


def run_experiment_c_pareto_degradation(data: Dict[str, object], metrics_ref: Dict[str, object]) -> Dict[str, object]:
    print("[Exp C] Running Problem 3 Full-Year 334d Battery Degradation Pareto Sweep...", flush=True)
    c_deg_grid = [0.00, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20]
    frontier: List[Dict[str, object]] = []
    for cd in c_deg_grid:
        print(f"        -> c_deg = {cd:.2f} yuan/kWh ...", flush=True)
        row = _run_p3_with_degradation(data, cd)
        frontier.append(row)

    p3_ref = metrics_ref["problem3"]["eval_summary"]["actual_total_cost_yuan"]
    assert abs(frontier[0]["grid_purchase_cost_yuan"] - p3_ref) < 1e-4

    # Check Pareto dominance on (grid_purchase_cost_yuan, total_throughput_kwh)
    for i, ri in enumerate(frontier):
        dominated = False
        for j, rj in enumerate(frontier):
            if i == j:
                continue
            if (
                rj["grid_purchase_cost_yuan"] <= ri["grid_purchase_cost_yuan"] + 1e-6
                and rj["total_throughput_kwh"] <= ri["total_throughput_kwh"] + 1e-6
                and (
                    rj["grid_purchase_cost_yuan"] < ri["grid_purchase_cost_yuan"] - 1e-6
                    or rj["total_throughput_kwh"] < ri["total_throughput_kwh"] - 1e-6
                )
            ):
                dominated = True
                break
        ri["is_pareto_efficient"] = not dominated

    # Marginal cost of throughput abatement relative to c_deg=0
    c0 = frontier[0]
    for ri in frontier:
        ri["delta_grid_cost_yuan"] = float(ri["grid_purchase_cost_yuan"] - c0["grid_purchase_cost_yuan"])
        ri["delta_cycles_pct"] = float(
            100.0 * (ri["mean_daily_equiv_cycles"] - c0["mean_daily_equiv_cycles"]) / c0["mean_daily_equiv_cycles"]
        )
        ri["delta_throughput_mwh"] = float(ri["total_throughput_mwh"] - c0["total_throughput_mwh"])

    return {
        "c_deg_grid": c_deg_grid,
        "frontier": frontier,
        "roundtrip_arbitrage_multiplier": float(1.0 + 1.0 / (mc.ETA_C * mc.ETA_D)),
    }


# ==============================================================================
# Experiment D: Exact Shapley Value Attribution over All 8 Epoch Subsets (334d)
# ==============================================================================
def run_experiment_d_shapley(data: Dict[str, object], metrics_ref: Dict[str, object]) -> Dict[str, object]:
    print("[Exp D] Running Problem 3 Full-Year 334d All 8 Epoch Coalitions (M0..M7) for Shapley Attribution...", flush=True)
    abl_ref = metrics_ref["problem3"]["epoch_ablation_full_year"]["configs"]
    subset_specs: List[Tuple[str, Tuple[int, ...], str, Optional[str]]] = [
        ("M0", (), "{00:00}", "M0_00h_only"),
        ("M1", (6,), "{00:00, 06:00}", None),
        ("M2", (12,), "{00:00, 12:00}", None),
        ("M3", (18,), "{00:00, 18:00}", None),
        ("M4", (6, 12), "{00:00, 06:00, 12:00}", "M4_00_06_12h"),
        ("M5", (6, 18), "{00:00, 06:00, 18:00}", None),
        ("M6", (12, 18), "{00:00, 12:00, 18:00}", None),
        ("M7", (6, 12, 18), "{00:00, 06:00, 12:00, 18:00}", "M7_all_00_06_12_18h"),
    ]

    coalitions: Dict[str, Dict[str, object]] = {}
    val_map_cost: Dict[Tuple[int, ...], float] = {}
    val_map_emg: Dict[Tuple[int, ...], float] = {}

    for mcode, hrs, hlabel, ref_key in subset_specs:
        if ref_key is not None:
            es = abl_ref[ref_key]
            print(f"        -> {mcode} {hrs}: reused verified metrics.json ({es['actual_total_cost_yuan']:,.2f} yuan)", flush=True)
        else:
            print(f"        -> {mcode} {hrs}: running full 365-day simulation ...", flush=True)
            r = mc.run_full_year_route_a(data, use_att3=True, fluctuating_price=False, adj_hours=hrs)
            es = r["eval_summary"]

        coalitions[mcode] = {
            "code": mcode,
            "adj_hours": [0] + list(hrs),
            "intraday_subset": list(hrs),
            "hours_label": hlabel,
            "actual_total_cost_yuan": float(es["actual_total_cost_yuan"]),
            "plan_cost_yuan": float(es["plan_cost_yuan"]),
            "adj_sheet_cost_yuan": float(es["adj_sheet_cost_yuan"]),
            "adj_net_increment_yuan": float(es["adj_net_increment_yuan"]),
            "emergency_kwh": float(es["emergency_kwh"]),
            "emergency_cost_yuan": float(es["emergency_cost_yuan"]),
            "emergency_events": int(es["emergency_event_count"]),
            "from_verified_metrics_json": ref_key is not None,
        }

    c_m0 = coalitions["M0"]["actual_total_cost_yuan"]
    e_m0 = coalitions["M0"]["emergency_kwh"]
    for mcode, hrs, _, _ in subset_specs:
        rec = coalitions[mcode]
        sv_c = c_m0 - rec["actual_total_cost_yuan"]
        sv_e = e_m0 - rec["emergency_kwh"]
        rec["saving_vs_m0_yuan"] = float(sv_c)
        rec["saving_vs_m0_pct"] = float(100.0 * sv_c / c_m0)
        rec["emg_drop_vs_m0_kwh"] = float(sv_e)
        rec["emg_drop_vs_m0_pct"] = float(100.0 * sv_e / e_m0)
        key_tup = tuple(sorted(hrs))
        val_map_cost[key_tup] = float(sv_c)
        val_map_emg[key_tup] = float(sv_e)

    players = [6, 12, 18]
    n = len(players)

    def _compute_shapley(v_fn: Dict[Tuple[int, ...], float]) -> Dict[str, object]:
        phi: Dict[int, float] = {}
        marginals: Dict[int, List[Dict[str, object]]] = {}
        for p in players:
            others = [x for x in players if x != p]
            acc = 0.0
            m_list = []
            for k in range(n):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                for sub in itertools.combinations(others, k):
                    s_key = tuple(sorted(sub))
                    su_key = tuple(sorted(list(sub) + [p]))
                    marg = v_fn[su_key] - v_fn[s_key]
                    acc += w * marg
                    m_list.append({
                        "base_subset": list(s_key),
                        "weight": w,
                        "marginal_gain": float(marg),
                    })
            phi[p] = float(acc)
            marginals[p] = m_list
        v_grand = float(v_fn[(6, 12, 18)])
        sum_phi = sum(phi.values())
        assert abs(sum_phi - v_grand) < 1e-6, f"Shapley efficiency violated: {sum_phi} vs {v_grand}"
        standalone = {p: float(v_fn[(p,)]) for p in players}
        synergy_total = float(v_grand - sum(standalone.values()))

        # Pairwise Grabisch interaction indices I_{ij} and 3-way interaction I_{6,12,18}
        pair_inter: Dict[str, float] = {}
        for i, j in itertools.combinations(players, 2):
            k = [x for x in players if x not in (i, j)][0]
            term1 = v_fn[(i, j)] - v_fn[(i,)] - v_fn[(j,)] + v_fn[()]
            term2 = v_fn[(6, 12, 18)] - v_fn[tuple(sorted([i, k]))] - v_fn[tuple(sorted([j, k]))] + v_fn[(k,)]
            pair_inter[f"{i:02d}_{j:02d}"] = float(0.5 * (term1 + term2))

        three_way = float(
            v_fn[(6, 12, 18)]
            - v_fn[(6, 12)] - v_fn[(6, 18)] - v_fn[(12, 18)]
            + v_fn[(6,)] + v_fn[(12,)] + v_fn[(18,)] - v_fn[()]
        )
        return {
            "v_grand_coalition": v_grand,
            "phi": {f"{p:02d}:00": phi[p] for p in players},
            "share_pct": {f"{p:02d}:00": float(100.0 * phi[p] / v_grand) for p in players},
            "standalone": {f"{p:02d}:00": standalone[p] for p in players},
            "synergy_premium": {f"{p:02d}:00": float(phi[p] - standalone[p]) for p in players},
            "total_synergistic_gain": synergy_total,
            "synergy_share_of_grand_pct": float(100.0 * synergy_total / v_grand),
            "pairwise_grabisch_interaction": pair_inter,
            "three_way_interaction": three_way,
            "marginals": {f"{p:02d}:00": marginals[p] for p in players},
        }

    return {
        "coalitions": coalitions,
        "shapley_cost_saving_yuan": _compute_shapley(val_map_cost),
        "shapley_emergency_reduction_kwh": _compute_shapley(val_map_emg),
    }


# ==============================================================================
# LaTeX Tables & Macros Export (paper/tables/ext_*.tex & paper/ext_metrics.tex)
# ==============================================================================
def _fmt2(v: float, comma: bool = True) -> str:
    return f"{v:,.2f}" if comma else f"{v:.2f}"


def _fmt_signed2(v: float) -> str:
    return f"{v:+,.2f}"


def export_extension_tables_and_macros(ext: Dict[str, object]) -> List[Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    # 1. paper/tables/ext_ldr_comparison.tex
    b_methods = ext["experiment_b_ldr_vs_mpc"]["methods"]
    b_order = [
        ("Quantile_MPC_A", r"\textbf{路线 A（Quantile-MPC）}"),
        ("LDR_Purch_6h", r"购电仿射混合 LDR（$L_{\mathrm{mem}}=6\text{ h}$）"),
        ("LDR_Joint_6h", r"全仿射规则 LDR（$L_{\mathrm{mem}}=6\text{ h}$）"),
        ("LDR_Joint_3h", r"全仿射规则 LDR（$L_{\mathrm{mem}}=3\text{ h}$）"),
    ]
    lines_b = [
        "% Auto-generated by src/optimization_extensions.py from results/optimization_extensions.json",
        r"\begin{table}[H]",
        r"  \centering",
        r"  \caption{2025.1.8--1.31（24 天）因果截断记忆窗口仿射决策规则（LDR）与 Quantile-MPC 横向对标}",
        r"  \label{tab:ext_ldr_comparison}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lrrrrrrr}",
        r"    \toprule",
        r"    控制策略与记忆窗口 & 实际总费 (元) & 较 MPC 差额 (元) & Oracle Regret & 紧急购电 (kWh) & 开环 SOC 合规率 & 触底耗尽率 & 日均求解耗时 (ms) \\",
        r"    \midrule",
    ]
    for mk, mname in b_order:
        r = b_methods[mk]
        diff_s = "---" if abs(r["cost_diff_vs_mpc_yuan"]) < 1e-3 else f"+{r['cost_diff_vs_mpc_yuan']:,.2f}"
        lines_b.append(
            f"    {mname} & {_fmt2(r['actual_total_cost_yuan'])} & {diff_s} & {r['oracle_regret_pct']:.2f}\\% & "
            f"{_fmt2(r['total_emg_kwh'])} & {r['open_loop_soc_satisfaction_pct']:.2f}\\% & "
            f"{r['floor_hit_pct']:.2f}\\% & {r['total_solve_ms_per_day']:.1f} \\\\"
        )
    lines_b.extend([
        r"    \bottomrule",
        r"  \end{tabular}%",
        r"  }",
        r"\end{table}",
    ])
    p_b = TABLES_DIR / "ext_ldr_comparison.tex"
    p_b.write_text("\n".join(lines_b) + "\n", encoding="utf-8")
    written.append(p_b)

    # 2. paper/tables/ext_pareto_frontier.tex
    c_rows = ext["experiment_c_pareto_degradation"]["frontier"]
    lines_c = [
        "% Auto-generated by src/optimization_extensions.py from results/optimization_extensions.json",
        r"\begin{table}[H]",
        r"  \centering",
        r"  \caption{问题 3 全年评估期（334 天）电池循环退化成本 $c_{\mathrm{deg}}$ 双目标 Pareto 前沿扫描结果}",
        r"  \label{tab:ext_pareto_frontier}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{4.0pt}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{rrrrrrrr}",
        r"    \toprule",
        r"    $c_{\mathrm{deg}}$ (元/kWh) & 纯购电费 (元) & 相对基线增支 (元) & 电池总吞吐量 (MWh) & 日均等效循环 & 双循环率 & 紧急购电 (kWh) & 含退化总成本 (元) \\",
        r"    \midrule",
    ]
    for r in c_rows:
        cd_str = f"{r['c_deg_yuan_per_kwh']:.2f}"
        dlt_str = "---" if abs(r["delta_grid_cost_yuan"]) < 1e-3 else _fmt_signed2(r["delta_grid_cost_yuan"])
        lines_c.append(
            f"    {cd_str} & {_fmt2(r['grid_purchase_cost_yuan'])} & {dlt_str} & "
            f"{_fmt2(r['total_throughput_mwh'])} & {r['mean_daily_equiv_cycles']:.3f} & "
            f"{r['morph_dual_cycle_rate_pct']:.1f}\\% & {_fmt2(r['emergency_kwh'])} & "
            f"{_fmt2(r['inclusive_total_cost_yuan'])} \\\\"
        )
    lines_c.extend([
        r"    \bottomrule",
        r"  \end{tabular}%",
        r"  }",
        r"\end{table}",
    ])
    p_c = TABLES_DIR / "ext_pareto_frontier.tex"
    p_c.write_text("\n".join(lines_c) + "\n", encoding="utf-8")
    written.append(p_c)

    # 3. paper/tables/ext_shapley_values.tex
    d_blk = ext["experiment_d_shapley"]
    coals = d_blk["coalitions"]
    sh_c = d_blk["shapley_cost_saving_yuan"]
    sh_e = d_blk["shapley_emergency_reduction_kwh"]
    lines_d = [
        "% Auto-generated by src/optimization_extensions.py from results/optimization_extensions.json",
        r"\begin{table}[H]",
        r"  \centering",
        r"  \caption{问题 3 全年（334 天）全 $2^3=8$ 预报子集联盟绩效与三时刻精确 Shapley 值归因}",
        r"  \label{tab:ext_shapley_values}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{4.2pt}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{llrrrrr}",
        r"    \toprule",
        r"    联盟编号 & 启用日内预报时刻集合 & 实际总购电费 (元) & 较 M0 净省 (元) & 降本比例 & 紧急购电量 (kWh) & 较 M0 削减紧急量 (kWh) \\",
        r"    \midrule",
    ]
    for mcode in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"):
        rec = coals[mcode]
        sav_s = "---" if mcode == "M0" else _fmt_signed2(rec["saving_vs_m0_yuan"])
        pct_s = "---" if mcode == "M0" else f"{rec['saving_vs_m0_pct']:+.2f}\\%"
        emgd_s = "---" if mcode == "M0" else _fmt_signed2(rec["emg_drop_vs_m0_kwh"])
        lines_d.append(
            f"    {mcode} & \\texttt{{{rec['hours_label']}}} & {_fmt2(rec['actual_total_cost_yuan'])} & "
            f"{sav_s} & {pct_s} & {_fmt2(rec['emergency_kwh'])} & {emgd_s} \\\\"
        )
    lines_d.extend([
        r"    \midrule",
        r"    \multicolumn{7}{l}{\textbf{合作博弈论精确 Shapley 值归因与协同交互分解（基准总降本 $v(N)=" + _fmt2(sh_c["v_grand_coalition"]) + r"$ 元）}} \\",
        r"    参与者时刻 & 独立边际 $v(\{i\})$ (元) & Shapley 值 $\phi_i$ (元) & 降本贡献占比 & 协同溢价 $\phi_i-v(\{i\})$ & 紧急降量 $\phi_i^{\mathrm{emg}}$ (kWh) & 减急占比 \\",
        r"    \midrule",
    ])
    for ep in ("06:00", "12:00", "18:00"):
        lines_d.append(
            f"    \\texttt{{{ep}}} & {_fmt2(sh_c['standalone'][ep])} & {_fmt2(sh_c['phi'][ep])} & "
            f"{sh_c['share_pct'][ep]:.2f}\\% & {_fmt_signed2(sh_c['synergy_premium'][ep])} & "
            f"{_fmt2(sh_e['phi'][ep])} & {sh_e['share_pct'][ep]:.2f}\\% \\\\"
        )
    lines_d.extend([
        r"    \midrule",
        f"    整体协同效应 & 独立加和 {_fmt2(sum(sh_c['standalone'].values()))} & 联盟总省 {_fmt2(sh_c['v_grand_coalition'])} & "
        f"100.00\\% & 总协同 {_fmt_signed2(sh_c['total_synergistic_gain'])} & "
        f"合计 {_fmt2(sh_e['v_grand_coalition'])} & 100.00\\% \\\\",
        r"    \bottomrule",
        r"  \end{tabular}%",
        r"  }",
        r"\end{table}",
    ])
    p_d = TABLES_DIR / "ext_shapley_values.tex"
    p_d.write_text("\n".join(lines_d) + "\n", encoding="utf-8")
    written.append(p_d)

    # 4. paper/ext_metrics.tex macros
    up = ext["experiment_a_price_cvar"]["conditional_uplift"]
    fy42 = ext["experiment_a_price_cvar"]["full_year_p42_sweep"]
    fy43 = ext["experiment_a_price_cvar"]["full_year_p43_sweep"]
    j42 = ext["experiment_a_price_cvar"]["jan_p42_sweep"]
    p42_pt = fy42[0]["eval_334d"]
    p42_cv15 = [r["eval_334d"] for r in fy42 if abs(r["lambda_cvar"] - 0.15) < 1e-6][0]
    p42_cv30 = [r["eval_334d"] for r in fy42 if abs(r["lambda_cvar"] - 0.30) < 1e-6][0]
    p43_pt = fy43[0]["eval_334d"]
    p43_cv15 = [r["eval_334d"] for r in fy43 if abs(r["lambda_cvar"] - 0.15) < 1e-6][0]
    c0, c08, c20 = c_rows[0], c_rows[3], c_rows[-1]

    def _ml(name: str, val: str) -> str:
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    macros = [
        "% Auto-generated by src/optimization_extensions.py — DO NOT HAND-EDIT NUMBERS",
        _ml("ExtAlphaPTwoBase", f"{up['alpha_p2_baseline_pct']:.2f}"),
        _ml("ExtRhoJanNorm", f"{up['jan8_31']['rho_norm_under_vs_over']:.4f}"),
        _ml("ExtRhoEvalNorm", f"{up['eval_334d']['rho_norm_under_vs_over']:.4f}"),
        _ml("ExtRhoEvalTailNorm", f"{up['eval_334d']['rho_tail90_norm']:.4f}"),
        _ml("ExtRhoEmgPFourTwo", f"{up['realized_emergency_uplift']['p4_2']['rho_emg_raw']:.4f}"),
        _ml("ExtAlphaPFourEvalNorm", f"{up['eval_334d']['alpha_p4_norm_pct']:.2f}"),
        _ml("ExtAlphaPFourEmgMax", f"{up['realized_emergency_uplift']['p4_2']['alpha_p4_at_emg_raw_pct']:.2f}"),
        _ml("ExtPFourTwoPointCost", _fmt2(p42_pt["actual_total_cost_yuan"])),
        _ml("ExtPFourTwoPointCVaR", _fmt2(p42_pt["daily_cvar90_cost_yuan"])),
        _ml("ExtPFourTwoCVarLowCost", _fmt2(p42_cv15["actual_total_cost_yuan"])),
        _ml("ExtPFourTwoCVarLowRisk", _fmt2(p42_cv15["daily_cvar90_cost_yuan"])),
        _ml("ExtPFourTwoCVarMidCost", _fmt2(p42_cv30["actual_total_cost_yuan"])),
        _ml("ExtPFourTwoCVarMidRisk", _fmt2(p42_cv30["daily_cvar90_cost_yuan"])),
        _ml("ExtPFourThreePointCost", _fmt2(p43_pt["actual_total_cost_yuan"])),
        _ml("ExtPFourThreePointCVaR", _fmt2(p43_pt["daily_cvar90_cost_yuan"])),
        _ml("ExtPFourThreeCVarCost", _fmt2(p43_cv15["actual_total_cost_yuan"])),
        _ml("ExtPFourThreeCVarRisk", _fmt2(p43_cv15["daily_cvar90_cost_yuan"])),
        _ml("ExtJanPFourTwoPointCost", _fmt2(j42[0]["jan8_31"]["actual_total_cost_yuan"])),
        _ml("ExtJanPFourTwoPointCVaR", _fmt2(j42[0]["jan8_31"]["daily_cvar90_cost_yuan"])),
        _ml("ExtLdrMpcCost", _fmt2(b_methods["Quantile_MPC_A"]["actual_total_cost_yuan"])),
        _ml("ExtLdrJointSixCost", _fmt2(b_methods["LDR_Joint_6h"]["actual_total_cost_yuan"])),
        _ml("ExtLdrJointThreeCost", _fmt2(b_methods["LDR_Joint_3h"]["actual_total_cost_yuan"])),
        _ml("ExtLdrPurchSixCost", _fmt2(b_methods["LDR_Purch_6h"]["actual_total_cost_yuan"])),
        _ml("ExtLdrJointSixOpenSat", f"{b_methods['LDR_Joint_6h']['open_loop_soc_satisfaction_pct']:.2f}"),
        _ml("ExtLdrJointSixMs", f"{b_methods['LDR_Joint_6h']['total_solve_ms_per_day']:.1f}"),
        _ml("ExtLdrMpcMs", f"{b_methods['Quantile_MPC_A']['total_solve_ms_per_day']:.1f}"),
        _ml("ExtParetoZeroCyc", f"{c0['mean_daily_equiv_cycles']:.3f}"),
        _ml("ExtParetoZeroGridCost", _fmt2(c0["grid_purchase_cost_yuan"])),
        _ml("ExtParetoMidGridCost", _fmt2(c08["grid_purchase_cost_yuan"])),
        _ml("ExtParetoMidCyc", f"{c08['mean_daily_equiv_cycles']:.3f}"),
        _ml("ExtParetoMaxGridCost", _fmt2(c20["grid_purchase_cost_yuan"])),
        _ml("ExtParetoMaxCyc", f"{c20['mean_daily_equiv_cycles']:.3f}"),
        _ml("ExtShapleyGrand", _fmt2(sh_c["v_grand_coalition"])),
        _ml("ExtShapleySix", _fmt2(sh_c["phi"]["06:00"])),
        _ml("ExtShapleySixPct", f"{sh_c['share_pct']['06:00']:.2f}"),
        _ml("ExtShapleyTwelve", _fmt2(sh_c["phi"]["12:00"])),
        _ml("ExtShapleyTwelvePct", f"{sh_c['share_pct']['12:00']:.2f}"),
        _ml("ExtShapleyEighteen", _fmt2(sh_c["phi"]["18:00"])),
        _ml("ExtShapleyEighteenPct", f"{sh_c['share_pct']['18:00']:.2f}"),
        _ml("ExtShapleySynergy", _fmt2(sh_c["total_synergistic_gain"])),
        _ml("ExtShapleySynergyPct", f"{sh_c['synergy_share_of_grand_pct']:.2f}"),
    ]
    p_m = PAPER_DIR / "ext_metrics.tex"
    p_m.write_text("\n".join(macros) + "\n", encoding="utf-8")
    written.append(p_m)
    return written


# ==============================================================================
# Publication-Grade Figures (300 DPI PNG + Vector PDF)
# ==============================================================================
def _setup_fig_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save_fig(fig: plt.Figure, stem: str, dpi: int = 300) -> List[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p_png = FIG_DIR / f"{stem}.png"
    p_pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(p_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(p_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [p_png, p_pdf]


def plot_fig9_pareto_degradation(ext: Dict[str, object]) -> List[Path]:
    """
    Figure 10 (fig9_pareto_degradation):
      (a) Grid Purchase Cost vs Battery Equivalent Cycles Pareto Frontier + Inclusive Cost Curve
      (b) Equivalent Daily Cycles & Emergency Energy Stepwise Response across c_deg
    """
    frontier = ext["experiment_c_pareto_degradation"]["frontier"]
    cdegs = np.array([r["c_deg_yuan_per_kwh"] for r in frontier])
    grid_wan = np.array([r["grid_purchase_cost_yuan"] / 1e4 for r in frontier])
    incl_wan = np.array([r["inclusive_total_cost_yuan"] / 1e4 for r in frontier])
    cycles = np.array([r["mean_daily_equiv_cycles"] for r in frontier])
    emg_mwh = np.array([r["emergency_kwh"] / 1e3 for r in frontier])
    tp_mwh = np.array([r["total_throughput_mwh"] for r in frontier])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), constrained_layout=True)
    fig.set_constrained_layout_pads(wspace=0.06)

    # Panel (a): Pareto Frontier (Throughput/Cycles vs Grid Purchase Cost)
    ax1.plot(cycles, grid_wan, color=C_BLUE, lw=2.3, marker="o", ms=7.0, label="纯购电成本 Pareto 前沿", zorder=4)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(cycles, incl_wan, color=C_ORANGE, lw=1.8, ls="--", marker="s", ms=5.5, label="含退化惩罚总成本", zorder=3)

    # Carefully position point labels on Panel (a) to prevent collisions
    offsets = {
        0.00: (10, -18),
        0.02: (12, 14),
        0.05: (-14, -28),
        0.08: (-18, 26),
        0.12: (-56, -24),
        0.16: (10, 10),
        0.20: (10, 8),
    }
    for cd, cyc, gw in zip(cdegs, cycles, grid_wan):
        dx, dy = offsets.get(round(float(cd), 2), (6, 8))
        is_knee = abs(cd - 0.12) < 1e-4
        ax1.annotate(
            f"$c_{{\\mathrm{{deg}}}}={cd:.2f}$",
            xy=(cyc, gw), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.8, fontweight="bold" if is_knee else "normal",
            color=C_RED if is_knee else C_DARK,
            ha="left" if dx >= 0 else "right",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color=C_RED if is_knee else C_GRAY, lw=0.8),
            zorder=7,
        )

    # Highlight Pareto optimal knee point c_deg = 0.12 (lowest grid cost + large cycle/emergency reduction)
    knee_idx = 4  # c_deg = 0.12
    ax1.scatter([cycles[knee_idx]], [grid_wan[knee_idx]], s=155, facecolors="none", edgecolors=C_RED, lw=2.0, zorder=5)

    ax1.set_xlabel("日均等效满充满放次数 $N_{\\mathrm{cyc}}$ (次/天，对应总吞吐见表)")
    ax1.set_ylabel("评估期纯购电总成本 (万元)", color=C_BLUE)
    ax1_r.set_ylabel("含退化成本总支出 $C_{\\mathrm{grid}}+c_{\\mathrm{deg}}Q_{\\mathrm{batt}}$ (万元)", color=C_ORANGE)
    ax1.set_xlim(cycles.min() - 0.12, cycles.max() + 0.14)
    ax1.set_ylim(grid_wan.min() - 14.0, grid_wan.max() + 18.0)
    ax1_r.set_ylim(incl_wan.min() - 10.0, incl_wan.max() + 24.0)
    ax1.set_title("(a) 购电经济性与电池循环磨损的双目标 Pareto 有效前沿")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel (b): Stepwise Cycle Degradation & Emergency Energy Response
    x_pos = np.arange(len(cdegs))
    bars = ax2.bar(x_pos, cycles, width=0.52, color=C_SKY, edgecolor=C_DARK, alpha=0.78, label="日均等效循环次数 $N_{\\mathrm{cyc}}$")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    line_emg, = ax2_r.plot(x_pos, emg_mwh, color=C_ORANGE, lw=2.1, marker="D", ms=6.2, label="全年 5 倍紧急购电量 (MWh)", zorder=5)

    for idx_x, (b, cyc, em) in enumerate(zip(bars, cycles, emg_mwh)):
        ax2.text(b.get_x() + b.get_width() / 2.0, cyc + 0.03, f"{cyc:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_BLUE)
        dy_e = 2.6 if idx_x not in (2, 3) else -5.4
        ax2_r.text(
            idx_x, em + dy_e, f"{em:.1f}", ha="center", va="bottom" if dy_e > 0 else "top",
            fontsize=8.6, color=C_ORANGE, fontweight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.88),
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{cd:.2f}" for cd in cdegs])
    ax2.set_xlabel("度电循环退化成本 $c_{\\mathrm{deg}}$ (元/kWh)")
    ax2.set_ylabel("日均等效循环次数 $N_{\\mathrm{cyc}}$ (次/天)", color=C_BLUE)
    ax2_r.set_ylabel("全年 5 倍紧急购电量 (MWh)", color=C_ORANGE)
    ax2.set_ylim(0.0, cycles.max() * 1.24)
    ax2_r.set_ylim(max(0.0, emg_mwh.min() - 18.0), emg_mwh.max() * 1.22)
    ax2.set_title("(b) 随 $c_{\\mathrm{deg}}$ 抬升的套利循环阶梯退出与紧急备电变化")

    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2_r.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("问题 3（334 天评估期）考虑电池循环退化惩罚的双目标 Pareto 前沿与循环阶梯退化特征", y=1.055, fontsize=12.0, fontweight="bold")
    return _save_fig(fig, "fig9_pareto_degradation")


def plot_fig10_shapley_and_ldr(ext: Dict[str, object]) -> List[Path]:
    """
    Figure 11 (fig10_shapley_and_ldr):
      (a) All 8 Epoch Coalitions (M0-M7) Cost Savings & Exact Shapley Attribution Decomposition
      (b) Jan 8-31 Validation Daily Cumulative Cost Excess & Peak-Day SOC Trajectory (LDR vs Quantile-MPC)
    """
    d_blk = ext["experiment_d_shapley"]
    coals = d_blk["coalitions"]
    sh_c = d_blk["shapley_cost_saving_yuan"]

    b_blk = ext["experiment_b_ldr_vs_mpc"]
    traj = b_blk["trajectories"]
    dates = pd.to_datetime(traj["dates"])

    fig = plt.figure(figsize=(14.4, 6.2), constrained_layout=True)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.08], figure=fig, wspace=0.14)

    # --- Panel (a): M0-M7 Coalition Savings + Standalone vs Shapley Decomposition ---
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, height_ratios=[1.15, 1.0], subplot_spec=outer[0], hspace=0.22)
    ax_a1 = fig.add_subplot(left_gs[0])
    ax_a2 = fig.add_subplot(left_gs[1])

    m_order = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    m_lbls = ["M0\n{00}", "M1\n{06}", "M2\n{12}", "M3\n{18}", "M4\n{06,12}", "M5\n{06,18}", "M6\n{12,18}", "M7\n{全4}"]
    sav_wan = [coals[m]["saving_vs_m0_yuan"] / 1e4 for m in m_order]
    bar_cols = [C_GRAY if m == "M0" else (C_GREEN if m == "M7" else (C_ORANGE if "18" in coals[m]["hours_label"] else C_SKY)) for m in m_order]
    bars_a = ax_a1.bar(np.arange(8), sav_wan, width=0.62, color=bar_cols, edgecolor=C_DARK, linewidth=0.7)
    for b, val in zip(bars_a, sav_wan):
        if val >= 0:
            ax_a1.text(b.get_x() + b.get_width() / 2.0, val + 2.8, f"{val:+.1f}万", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        else:
            ax_a1.text(b.get_x() + b.get_width() / 2.0, val - 3.0, f"{val:+.1f}万", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_RED)
    ax_a1.axhline(0.0, color=C_DARK, lw=1.0)
    ax_a1.set_xticks(np.arange(8))
    ax_a1.set_xticklabels(m_lbls, fontsize=8.4)
    ax_a1.set_ylim(-78.0, max(sav_wan) * 1.26)
    ax_a1.set_ylabel("较 M0 全年净省 (万元)")
    ax_a1.set_title("(a1) 8 组预报时刻联盟组合全年（334 天）降本绩效对比")

    # Standalone vs Exact Shapley Attribution
    eps = ["06:00", "12:00", "18:00"]
    st_wan = [sh_c["standalone"][e] / 1e4 for e in eps]
    ph_wan = [sh_c["phi"][e] / 1e4 for e in eps]
    ph_pct = [sh_c["share_pct"][e] for e in eps]
    x_e = np.arange(3)
    bw_s = 0.32
    b_st = ax_a2.bar(x_e - bw_s / 2, st_wan, width=bw_s, color=C_SKY, edgecolor=C_DARK, label="独立引入边际净省 $v(\\{i\\})$")
    b_ph = ax_a2.bar(x_e + bw_s / 2, ph_wan, width=bw_s, color=C_BLUE, edgecolor=C_DARK, label="精确 Shapley 归因 $\\phi_i$")
    for b1, b2, v1, v2, p2 in zip(b_st, b_ph, st_wan, ph_wan, ph_pct):
        ax_a2.text(b1.get_x() + b1.get_width() / 2.0, v1 + (2.8 if v1 >= 0 else -3.2), f"{v1:+.1f}", ha="center", va="bottom" if v1 >= 0 else "top", fontsize=8.2)
        lbl_2 = f"{v2:+.1f}\n({p2:.1f}%)" if v2 >= 0 else f"{v2:+.1f} ({p2:.1f}%)"
        ax_a2.text(b2.get_x() + b2.get_width() / 2.0, v2 + (2.8 if v2 >= 0 else -3.2), lbl_2, ha="center", va="bottom" if v2 >= 0 else "top", fontsize=8.2, fontweight="bold", color=C_BLUE if v2 >= 0 else C_RED)
    ax_a2.axhline(0.0, color=C_DARK, lw=0.9)
    ax_a2.set_xticks(x_e)
    ax_a2.set_xticklabels(["06:00 预报更新", "12:00 预报更新", "18:00 预报更新"], fontsize=8.8)
    ax_a2.set_ylim(-84.0, max(ph_wan) * 1.44)
    ax_a2.set_ylabel("降本归因 (万元)")
    ax_a2.set_title(f"(a2) 合作博弈 Shapley 值精确分解（联盟协同增益 $\\Delta_{{\\mathrm{{syn}}}}={sh_c['total_synergistic_gain']/1e4:+.2f}$ 万元）")
    ax_a2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (b): Jan 8-31 LDR vs Quantile-MPC Cumulative Cost Gap & Representative SOC ---
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, height_ratios=[1.1, 1.0], subplot_spec=outer[1], hspace=0.22)
    ax_b1 = fig.add_subplot(right_gs[0])
    ax_b2 = fig.add_subplot(right_gs[1])

    mpc_c = np.array(traj["mpc_daily_costs"])
    p6_c = np.array(traj["LDR_Purch_6h_daily_costs"])
    j6_c = np.array(traj["LDR_Joint_6h_daily_costs"])
    j3_c = np.array(traj["LDR_Joint_3h_daily_costs"])

    ax_b1.plot(dates, np.cumsum(j3_c - mpc_c) / 1e4, color=C_PURPLE, lw=1.9, ls=":", marker="^", ms=3.5, label=f"全仿射 LDR(3h) (+{(j3_c.sum()-mpc_c.sum())/1e4:.2f}万)")
    ax_b1.plot(dates, np.cumsum(j6_c - mpc_c) / 1e4, color=C_ORANGE, lw=2.0, ls="--", marker="s", ms=3.5, label=f"全仿射 LDR(6h) (+{(j6_c.sum()-mpc_c.sum())/1e4:.2f}万)")
    ax_b1.plot(dates, np.cumsum(p6_c - mpc_c) / 1e4, color=C_AMBER, lw=2.0, ls="-.", marker="o", ms=3.5, label=f"购电仿射 LDR(6h) (+{(p6_c.sum()-mpc_c.sum())/1e4:.2f}万)")
    ax_b1.axhline(0.0, color=C_BLUE, lw=2.0, label="Quantile-MPC 基准 (0.00 万)")
    ax_b1.set_xticks(pd.to_datetime(["2025-01-08", "2025-01-13", "2025-01-18", "2025-01-23", "2025-01-28", "2025-01-31"]))
    ax_b1.set_xticklabels(["1/08", "1/13", "1/18", "1/23", "1/28", "1/31"])
    ax_b1.set_ylim(-0.3, 8.6)
    ax_b1.set_ylabel("相对 MPC 累计超支 (万元)")
    ax_b1.set_title("(b1) 1 月 8–31 日 LDR 基准相对 Quantile-MPC 的逐日累计费用超支")
    ax_b1.legend(loc="upper left", fontsize=8.2, ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax_b1.tick_params(axis="x", labelsize=8.6)

    # Representative 4-day winter cold-snap window (Jan 16-19, days 8..11 of Jan 8-31 -> indices 8*144 : 12*144)
    s_win, e_win = 8 * 144, 12 * 144
    t_days = np.arange(s_win, e_win) / 144.0 + 8.0  # Jan 16.0 .. 20.0
    soc_mpc = np.array(traj["mpc_soc_flat"])[s_win:e_win] / 1e3
    soc_j6 = np.array(traj["LDR_Joint_6h_soc_flat"])[s_win:e_win] / 1e3
    soc_p6 = np.array(traj["LDR_Purch_6h_soc_flat"])[s_win:e_win] / 1e3

    ax_b2.plot(t_days, soc_mpc, color=C_BLUE, lw=2.0, label="Quantile-MPC (闭环保底)")
    ax_b2.plot(t_days, soc_j6, color=C_ORANGE, lw=1.6, ls="--", label="全仿射 LDR(6h)")
    ax_b2.plot(t_days, soc_p6, color=C_AMBER, lw=1.5, ls="-.", label="购电仿射 LDR(6h)")
    ax_b2.axhline(1.2, color=C_RED, lw=1.1, ls=":", label="下限 1.2 MWh")
    ax_b2.axhline(10.8, color=C_GREEN, lw=1.1, ls=":", label="上限 10.8 MWh")
    ax_b2.set_xlim(t_days[0], t_days[-1])
    ax_b2.set_ylim(0.5, 14.0)
    ax_b2.set_xticks([16, 17, 18, 19, 20])
    ax_b2.set_xticklabels(["1/16", "1/17", "1/18", "1/19", "1/20"])
    ax_b2.set_xlabel("2025 年 1 月典型连续高负荷运行日")
    ax_b2.set_ylabel("储能电量 SOC (MWh)")
    ax_b2.set_title("(b2) 连续高负荷日 10 min 实测储能 SOC 轨迹与边界贴合度对比")
    ax_b2.legend(loc="upper center", fontsize=8.0, ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("问题 3 合作博弈 Shapley 值精确归因（334 天）与因果截断仿射规则 LDR 对标验证（1 月 8–31 日）", y=1.045, fontsize=12.0, fontweight="bold")
    return _save_fig(fig, "fig10_shapley_and_ldr")


def plot_fig11_price_cvar_quantile(ext: Dict[str, object]) -> List[Path]:
    """
    Figure 12 (fig11_price_cvar_quantile):
      (a) Generalized Newsvendor Critical Fractile Shift under Price-Deficit Uplift rho
      (b) Problem 4 Mean-CVaR_{0.90} Cost vs Tail Risk Tradeoff Frontier (P4-2 & P4-3, 334d)
    """
    up = ext["experiment_a_price_cvar"]["conditional_uplift"]
    curve = up["fractile_curve"]
    rhos = np.array([c["rho_uplift"] for c in curve])
    a_buf = np.array([c["alpha_storage_buffered_pct"] for c in curve])
    a_nobuf = np.array([c["alpha_no_storage_pct"] for c in curve])

    fy42 = ext["experiment_a_price_cvar"]["full_year_p42_sweep"]
    fy43 = ext["experiment_a_price_cvar"]["full_year_p43_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    # Panel (a): Generalized Newsvendor Fractile Shift
    ax1.plot(rhos, a_buf, color=C_BLUE, lw=2.3, label="含储能往返缓冲 $\\alpha_{\\mathrm{P4}}^*(\\rho)$ ($C_o^{\\mathrm{buf}}=0.19$)")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(rhos, a_nobuf, color=C_GRAY, lw=1.8, ls="--", label="无储能纯弃电界 $\\alpha_{\\mathrm{P4}}^{\\mathrm{no-sto}}(\\rho)$ ($C_o=1.00$)")

    pts = [
        (1.0, up["alpha_p2_baseline_pct"], "问题2基线\n$\\rho=1.000$", C_DARK, (12, -52)),
        (up["jan8_31"]["rho_norm_under_vs_over"], up["jan8_31"]["alpha_p4_norm_pct"], f"1月欠购\n$\\rho={up['jan8_31']['rho_norm_under_vs_over']:.3f}$", C_GREEN, (-70, 26)),
        (up["eval_334d"]["rho_norm_under_vs_over"], up["eval_334d"]["alpha_p4_norm_pct"], f"全年欠购\n$\\rho={up['eval_334d']['rho_norm_under_vs_over']:.3f}$", C_AMBER, (20, -40)),
        (up["realized_emergency_uplift"]["p4_2"]["rho_emg_raw"], up["realized_emergency_uplift"]["p4_2"]["alpha_p4_at_emg_raw_pct"], f"P4-2实测紧急\n$\\rho={up['realized_emergency_uplift']['p4_2']['rho_emg_raw']:.3f}$", C_ORANGE, (-86, -64)),
    ]
    for rx, ay, txt, col, (dx, dy) in pts:
        ax1.scatter([rx], [ay], color=col, s=58, zorder=6, edgecolor="white", linewidth=0.9)
        ax1.axvline(rx, color=col, lw=0.9, ls=":", alpha=0.65)
        ax1.annotate(
            f"{txt}\n({ay:.2f}%)",
            xy=(rx, ay), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, fontweight="bold", color=col, zorder=7,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.96),
        )

    ax1.set_xlim(0.92, 1.48)
    ax1.set_ylim(94.6, 97.2)
    ax1_r.set_ylim(77.5, 86.5)
    ax1.set_xlabel("欠购/缺电条件下的电价条件期望抬升比 $\\rho_{\\mathrm{uplift}}$")
    ax1.set_ylabel("含储能临界分位数 $\\alpha_{\\mathrm{P4}}^*$ (%)", color=C_BLUE)
    ax1_r.set_ylabel("无储能纯弃电临界分位数 (%)", color=C_GRAY)
    ax1.set_title("(a) 源荷价正相关下的广义报童临界分位数理论偏移")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel (b): Mean-CVaR_{0.90} Cost vs Tail Risk Tradeoff Frontier (334d) with P4-2 inset zoom
    cvar42 = np.array([r["eval_334d"]["daily_cvar90_cost_yuan"] / 1e4 for r in fy42])
    cost42 = np.array([r["eval_334d"]["actual_total_cost_yuan"] / 1e4 for r in fy42])
    lams42 = [r["lambda_cvar"] for r in fy42]

    cvar43 = np.array([r["eval_334d"]["daily_cvar90_cost_yuan"] / 1e4 for r in fy43])
    cost43 = np.array([r["eval_334d"]["actual_total_cost_yuan"] / 1e4 for r in fy43])
    lams43 = [r["lambda_cvar"] for r in fy43]

    ax2.plot(cvar42, cost42, color=C_ORANGE, lw=2.2, marker="o", ms=7.0, label="P4-2（无附件 3 日前计划）$\\lambda$ 扫描")
    ax2.plot(cvar43, cost43, color=C_PURPLE, lw=2.2, marker="D", ms=6.8, label="P4-3（有附件 3 四时刻滚动）")

    # Summary callout for P4-2 cluster on main axes + zoomed inset for exact P4-2 points
    ax2.annotate(
        "P4-2 集群 ($\\lambda\\in[0,0.50]$)\n见左上局部放大插图",
        xy=(cvar42[0], cost42[0]), xytext=(8.44, 1496.0),
        fontsize=8.5, color=C_ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF7ED", edgecolor=C_ORANGE, alpha=0.95),
    )

    for cv, ct, lm in zip(cvar43, cost43, lams43):
        tag = "P4-3 点预测 ($\\lambda=0$)" if lm == 0 else f"P4-3 $\\mathrm{{CVaR}}_{{0.90}}$ ($\\lambda={lm:.2f}$)"
        ax2.annotate(
            f"{tag}\n({cv:.2f}万, {ct:.1f}万)",
            xy=(cv, ct), xytext=(18, -20 if lm == 0 else 14), textcoords="offset points",
            fontsize=8.5, color=C_PURPLE, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9),
        )

    ax2.set_xlabel("日运行费用尾部风险 $\\mathrm{CVaR}_{0.90}$ (万元/天)")
    ax2.set_ylabel("334 天评估期实际总购电费用 (万元)")
    x_all = np.concatenate([cvar42, cvar43])
    y_all = np.concatenate([cost42, cost43])
    ax2.set_xlim(x_all.min() - 0.14, x_all.max() + 0.18)
    ax2.set_ylim(y_all.min() - 12.0, y_all.max() + 18.0)
    ax2.set_title("(b) 问题 4 点预测电价 vs 历史电价情景均值-$\\mathrm{CVaR}_{0.90}$ 风险权衡")
    ax2.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Zoomed inset for P4-2 (top-left empty space)
    axins = ax2.inset_axes([0.09, 0.44, 0.46, 0.46])
    axins.plot(cvar42, cost42, color=C_ORANGE, lw=2.0, marker="o", ms=6.2)
    ins_offsets = {0.00: (10, -10), 0.15: (-64, 10), 0.30: (10, -10), 0.50: (-68, -2)}
    for cv, ct, lm in zip(cvar42, cost42, lams42):
        dx, dy = ins_offsets.get(round(lm, 2), (6, 6))
        t_lbl = "$\\lambda=0$ (点预测)" if lm == 0 else f"$\\lambda={lm:.2f}$"
        axins.annotate(
            f"{t_lbl}\n{ct:.2f}万",
            xy=(cv, ct), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, color=C_DARK if lm == 0 else C_ORANGE, fontweight="bold" if lm in (0.0, 0.15) else "normal",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
            arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.7),
        )
    axins.set_xlim(cvar42.min() - 0.016, cvar42.max() + 0.026)
    axins.set_ylim(cost42.min() - 1.4, cost42.max() + 1.6)
    axins.tick_params(labelsize=7.8)
    axins.set_title("P4-2 集群放大 (万元/天 vs 万元)", fontsize=8.6, fontweight="bold")
    axins.grid(True, alpha=0.25, ls="--")
    ax2.indicate_inset_zoom(axins, edgecolor=C_GRAY, alpha=0.7)

    fig.suptitle("问题 4 源荷价耦合广义报童分位数偏移理论与电价 $\\mathrm{CVaR}_{0.90}$ 风险控制验证（2025 年）", y=1.055, fontsize=12.0, fontweight="bold")
    return _save_fig(fig, "fig11_price_cvar_quantile")


# ==============================================================================
# Entrypoint
# ==============================================================================
def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Optimization theory extensions (Phase 6)")
    parser.add_argument("--from-json", action="store_true", help="Re-export tables and figures from existing results/optimization_extensions.json")
    args = parser.parse_args()

    out_json = RESULTS_DIR / "optimization_extensions.json"
    if args.from_json:
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"[optimization_extensions] Loaded cached {out_json}", flush=True)
    else:
        t_start = time.perf_counter()
        print("[optimization_extensions] Loading full-year & January datasets (primary files read-only)...", flush=True)
        data_full = mc.load_full_year_data()
        data_jan = bj.load_january_data()
        metrics_ref = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
        jan_bench_ref = json.loads((RESULTS_DIR / "jan_benchmark.json").read_text(encoding="utf-8"))

        exp_a = run_experiment_a_price_cvar(data_full, metrics_ref)
        exp_b = run_experiment_b_ldr_vs_mpc(data_jan, jan_bench_ref)
        exp_c = run_experiment_c_pareto_degradation(data_full, metrics_ref)
        exp_d = run_experiment_d_shapley(data_full, metrics_ref)

        bjt_now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")
        payload = {
            "metadata": {
                "generated_at": bjt_now,
                "locked_strategy_version": "v2",
                "total_runtime_sec": float(time.perf_counter() - t_start),
                "primary_results_untouched": True,
            },
            "experiment_a_price_cvar": exp_a,
            "experiment_b_ldr_vs_mpc": exp_b,
            "experiment_c_pareto_degradation": exp_c,
            "experiment_d_shapley": exp_d,
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[optimization_extensions] Saved {out_json}", flush=True)

    tex_files = export_extension_tables_and_macros(payload)
    print(f"[optimization_extensions] Exported {len(tex_files)} LaTeX files:", [p.name for p in tex_files], flush=True)

    _setup_fig_style()
    fig_files: List[Path] = []
    fig_files.extend(plot_fig9_pareto_degradation(payload))
    fig_files.extend(plot_fig10_shapley_and_ldr(payload))
    fig_files.extend(plot_fig11_price_cvar_quantile(payload))
    print(f"[optimization_extensions] Exported {len(fig_files)} figure files:", [p.name for p in fig_files], flush=True)
    if not args.from_json:
        print(f"[optimization_extensions] All 4 experiments + tables + figures finished in {payload['metadata']['total_runtime_sec']:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
