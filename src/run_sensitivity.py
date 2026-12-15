"""
Full-Year Real Parameter Sensitivity Sweep for Figure 5
=====================================================
Safely sweeps:
  1. Safety Quantile Level shift (delta_alpha in [-0.12, -0.08, -0.04, 0.00, +0.04, +0.06])
  2. Rolling Historical Residual Window Length (W_scen in [7, 14, 21, 28, 42, 60] days)
for both Problem 2 (P2-A) and Problem 3 (P3-A) over the full 365-day causal run
(evaluating 2025-02-01..12-31, 334 days), saving strictly to `results/sensitivity_cache.json`.
Does NOT modify any audited `results/*.xlsx` or `results/metrics.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_jan as bj
import microgrid_core as mc


def make_quantile_aware_decide_at_epoch(delta_alpha: float, max_scenarios: int, pv_window: int):
    """
    Wraps the locked v2 Route A logic in benchmark_jan.decide_at_epoch with configurable
    safety quantile shift `delta_alpha`, residual window `max_scenarios`, and PV prior window `pv_window`.
    When delta_alpha == 0.0, max_scenarios == 28, pv_window == 14, output is bit-for-bit identical to v2.
    """
    def _decide(
        data: Dict[str, object],
        d: int,
        h: int,
        E_curr: float,
        route: str,
        use_att3: bool,
        fluctuating_price: bool,
        has_intraday_recourse: bool,
        p_fixed_full: Optional[np.ndarray] = None,
        allow_intraday_load_feedback: bool = True,
        strategy_version: str = bj.DEFAULT_STRATEGY_VERSION,
    ) -> np.ndarray:
        assert route == "A"
        t0 = 6 * h
        T_rem = 144 - t0
        p_fixed_rem = p_fixed_full[t0:].copy() if (h > 0 and p_fixed_full is not None) else None

        pred_load_full = bj.causal_load_forecast_day(
            data, d, h=h, allow_intraday_feedback=allow_intraday_load_feedback
        )
        pred_load_rem = pred_load_full[t0:]
        tom_dow = (int(data["dow"][d]) + 1) % 7
        tom_load_72 = bj.causal_load_forecast_day(
            data, d, h=0, target_dow=tom_dow, target_wkend=(tom_dow >= 5)
        )[:72]

        if use_att3:
            pred_pv_rem, tom_pv_72 = bj.causal_att3_pv_forecast(data, d, h)
        else:
            pv_hist_full = bj.causal_hist_pv_profile(data, d, max_window=pv_window)
            pred_pv_rem = pv_hist_full[t0:]
            tom_pv_72 = pv_hist_full[:72]

        pred_c_rem = data["att1_price"][t0:].copy()
        tom_c_72 = data["att1_price"][:72].copy()

        err_D, err_G, _, _ = bj.build_causal_joint_residuals(
            data, d, h,
            use_att3=use_att3,
            fluctuating_price=fluctuating_price,
            coupled_price=False,
            max_scenarios=max_scenarios,
        )
        S_hist = err_D.shape[0]
        net_err = err_D - err_G

        def _clip_q(q: float) -> float:
            return float(np.clip(q + delta_alpha, 0.50, 0.99))

        prm = bj.V2_ROUTE_A_PARAMS
        slots_abs = np.arange(t0, 144)
        is_peak = pred_c_rem >= 1.05
        is_mid = (pred_c_rem >= 0.60) & (~is_peak)
        solar_heavy = pred_pv_rem >= (0.35 * np.maximum(pred_load_rem, 1.0))
        e_floor = np.full(T_rem, mc.E_MIN, dtype=float)

        if not has_intraday_recourse:
            qp, qm, qv = prm["no_rec_quantiles"]
            dp, dm, dv = prm["no_rec_damping"]
            q_peak = np.quantile(net_err, _clip_q(qp), axis=0) if S_hist > 2 else np.full(T_rem, 25.0)
            q_mid = np.quantile(net_err, _clip_q(qm), axis=0) if S_hist > 2 else np.full(T_rem, 16.0)
            q_val = np.quantile(net_err, _clip_q(qv), axis=0) if S_hist > 2 else np.full(T_rem, 8.0)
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
                q_peak = np.quantile(net_err, _clip_q(qp), axis=0) if S_hist > 2 else np.full(T_rem, 15.0)
                q_mid = np.quantile(net_err, _clip_q(qm), axis=0) if S_hist > 2 else np.full(T_rem, 10.0)
                q_val = np.quantile(net_err, _clip_q(qv), axis=0) if S_hist > 2 else np.full(T_rem, 5.0)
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
                qp = float(np.clip(min(0.92, q0 + h_shift) + delta_alpha, 0.50, 0.99))
                qm = float(np.clip(min(0.88, q1 + h_shift) + delta_alpha, 0.50, 0.99))
                qv = float(np.clip(min(0.82, q2 + h_shift) + delta_alpha, 0.50, 0.99))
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
        if t0 <= 105:
            eve_peak_slots = (slots_abs >= 105) & (slots_abs < 126)
            eve_net_need = float(
                np.sum(np.maximum(0.0, D_eff[eve_peak_slots] - pred_pv_rem[eve_peak_slots]))
            ) * mc.INV_ETA_D
            e_pre_peak = float(np.clip(mc.E_MIN + eve_ratio * eve_net_need, eve_lo, eve_hi))
            if h > 0:
                build_slots = (slots_abs >= t0) & (slots_abs <= 104)
                n_prof = int(np.sum(pred_c_rem[build_slots] < (mc.ETA_C * mc.ETA_D * eve_mean_price)))
                pv_in = mc.ETA_C * float(np.sum(np.maximum(0.0, pred_pv_rem[build_slots] - D_eff[build_slots])))
                econ_lim = E_curr + pv_in + n_prof * (0.85 * mc.ETA_C * mc.U_MAX)
                e_pre_peak = min(e_pre_peak, max(mc.E_MIN + base_floor, econ_lim))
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

        steps_from_now = np.arange(1, T_rem + 1, dtype=float)
        e_reachable = np.minimum(mc.E_MAX, max(mc.E_MIN, E_curr) + 0.65 * mc.ETA_C * mc.U_MAX * steps_from_now)
        immediate_cap = np.where(
            steps_from_now <= 3,
            np.maximum(mc.E_MIN, E_curr - 120.0 + 180.0 * steps_from_now),
            mc.E_MAX,
        )
        e_floor = np.clip(np.minimum(e_floor, np.minimum(e_reachable, immediate_cap)), mc.E_MIN, mc.E_MAX - 100.0)

        return bj.solve_stochastic_stage_lp(
            E_init=E_curr,
            D_scen=D_eff[None, :],
            G_scen=pred_pv_rem[None, :],
            c_scen=pred_c_rem[None, :],
            probs=np.array([1.0]),
            D_tail=tom_load_72,
            G_tail=tom_pv_72,
            c_tail=tom_c_72,
            p_fixed_rem=p_fixed_rem,
            lambda_cvar=0.0,
            e_min_profile=e_floor,
        )
    return _decide


def eval_config(data: Dict[str, object], delta_alpha: float, max_scenarios: int, pv_window: int) -> Dict[str, float]:
    orig_fn = bj.decide_at_epoch
    bj.decide_at_epoch = make_quantile_aware_decide_at_epoch(delta_alpha, max_scenarios, pv_window)
    try:
        r2 = mc.run_full_year_route_a(data, use_att3=False, fluctuating_price=False, adj_hours=())
        r3 = mc.run_full_year_route_a(data, use_att3=True, fluctuating_price=False, adj_hours=(6, 12, 18))
    finally:
        bj.decide_at_epoch = orig_fn

    e2 = r2["eval_summary"]
    e3 = r3["eval_summary"]
    return {
        "p2_plan_cost_yuan": float(e2["plan_cost_yuan"]),
        "p2_emg_cost_yuan": float(e2["emergency_cost_yuan"]),
        "p2_total_cost_yuan": float(e2["actual_total_cost_yuan"]),
        "p2_emg_kwh": float(e2["emergency_kwh"]),
        "p2_emg_events": int(e2["emergency_event_count"]),
        "p3_adj_sheet_cost_yuan": float(e3["adj_sheet_cost_yuan"]),
        "p3_emg_cost_yuan": float(e3["emergency_cost_yuan"]),
        "p3_total_cost_yuan": float(e3["actual_total_cost_yuan"]),
        "p3_emg_kwh": float(e3["emergency_kwh"]),
        "p3_emg_events": int(e3["emergency_event_count"]),
    }


def main() -> None:
    t0 = time.perf_counter()
    data = mc.load_full_year_data()

    # 1. Quantile Level Sweep (fixed baseline window: max_scenarios=28, pv_window=14)
    deltas = [-0.12, -0.08, -0.04, 0.00, 0.04, 0.06]
    quantile_sweep: List[Dict[str, object]] = []
    for d_a in deltas:
        res = eval_config(data, delta_alpha=d_a, max_scenarios=28, pv_window=14)
        row = {
            "delta": float(d_a),
            "p2_peak_quantile": float(np.clip(0.93 + d_a, 0.50, 0.99)),
            "p3_h0_peak_quantile": float(np.clip(0.80 + d_a, 0.50, 0.99)),
            "is_baseline": bool(abs(d_a) < 1e-9),
            **res,
        }
        quantile_sweep.append(row)
        print(f"[Quantile delta={d_a:+.2f}] P2={res['p2_total_cost_yuan']:,.2f} (emg={res['p2_emg_kwh']:,.1f}), "
              f"P3={res['p3_total_cost_yuan']:,.2f} (emg={res['p3_emg_kwh']:,.1f})")

    # 2. Rolling Window Length Sweep (fixed baseline delta_alpha=0.0)
    # Scale PV prior window proportionally around (W_scen=28, pv_window=14), or keep pv_window = max(5, W//2)
    windows = [(7, 5), (14, 7), (21, 10), (28, 14), (42, 21), (60, 28)]
    window_sweep: List[Dict[str, object]] = []
    for w_scen, w_pv in windows:
        if w_scen == 28 and w_pv == 14:
            # Reuse baseline result identically
            base_row = next(x for x in quantile_sweep if x["is_baseline"])
            res = {k: base_row[k] for k in base_row if k not in ("delta", "p2_peak_quantile", "p3_h0_peak_quantile", "is_baseline")}
        else:
            res = eval_config(data, delta_alpha=0.0, max_scenarios=w_scen, pv_window=w_pv)
        row = {
            "window_days": int(w_scen),
            "pv_window_days": int(w_pv),
            "is_baseline": bool(w_scen == 28 and w_pv == 14),
            **res,
        }
        window_sweep.append(row)
        print(f"[Window W={w_scen:2d}, PV={w_pv:2d}] P2={res['p2_total_cost_yuan']:,.2f} (emg={res['p2_emg_kwh']:,.1f}), "
              f"P3={res['p3_total_cost_yuan']:,.2f} (emg={res['p3_emg_kwh']:,.1f})")

    out = {
        "eval_window": [mc.EVAL_START_DATE, mc.EVAL_END_DATE],
        "n_eval_days": 334,
        "runtime_sec": float(time.perf_counter() - t0),
        "quantile_sweep": quantile_sweep,
        "window_sweep": window_sweep,
    }
    out_path = mc.RESULTS_DIR / "sensitivity_cache.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Sensitivity] Saved {out_path} in {out['runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
