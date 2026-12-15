"""
Problem 3 Official Solver & Full-Year Forecast-Epoch Ablation (Route P3-A)
========================================================================
Produces:
  - results/result3.xlsx (2025-02-01 .. 2025-12-31, 334 days)
  - results/metrics.json["problem3"] (full-year stats, Table 1-3 for 4 specified dates,
    M0/M4/M7/M7_PVOnly ablation, plus 09:00/15:00 forecast epoch marginal-benefit experiments)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_jan as bj
import microgrid_core as mc


def make_09_15_epoch_fn(
    mode: str,
) -> Callable[[Dict[str, object], int, int, float, np.ndarray, bool], np.ndarray]:
    """
    Constructs intraday adjustment handler at h in {9, 15} for quantitative comparison:
      - 'causal_feedback': strictly causal; re-uses h_prev in {6, 12} Att3 PV calibrated by
        recent 3h observed PV ratio + causal intraday load feedback + true E_curr.
      - 'simulated_nwp': counterfactual mid-window NWP forecast (error reduced by rho=0.45 vs h_prev)
        to estimate marginal value if 09:00/15:00 NWP bulletins were purchased.
      - 'oracle_pv': hypothetical information-theoretic ceiling (0 PV forecast error at 09:00/15:00).
    """
    assert mode in ("causal_feedback", "simulated_nwp", "oracle_pv")

    def _epoch_fn(
        data: Dict[str, object],
        d: int,
        h: int,
        E_curr: float,
        p_fixed_full: np.ndarray,
        fluctuating_price: bool,
    ) -> np.ndarray:
        t0 = 6 * h
        T_rem = 144 - t0
        h_prev = 6 if h == 9 else 12
        offset = t0 - 6 * h_prev  # 18 slots = 3 hours

        pred_load_full = bj.causal_load_forecast_day(data, d, h=h, allow_intraday_feedback=True)
        pred_load_rem = pred_load_full[t0:]

        tom_dow = (int(data["dow"][d]) + 1) % 7
        tom_load_72 = bj.causal_load_forecast_day(
            data, d, h=0, target_dow=tom_dow, target_wkend=(tom_dow >= 5)
        )[:72]

        pv_prev_full, tom_pv_72 = bj.causal_att3_pv_forecast(data, d, h_prev)
        pv_base_rem = pv_prev_full[offset:]

        # Historical residual pool from latest published NWP epoch h_prev, sliced from t0
        err_D_prev, err_G_prev, _, _ = bj.build_causal_joint_residuals(
            data, d, h_prev, use_att3=True, fluctuating_price=fluctuating_price, coupled_price=False
        )
        err_D = err_D_prev[:, offset:]
        err_G = err_G_prev[:, offset:]
        S_hist = err_D.shape[0]

        if mode == "causal_feedback":
            fc_recent = float(np.sum(pv_prev_full[:offset]))
            act_recent = float(np.sum(data["pv_kwh"][d, 6 * h_prev : t0]))
            if fc_recent > 20.0:
                ratio = float(np.clip(act_recent / fc_recent, 0.65, 1.35))
                scale = 0.50 + 0.50 * ratio
            else:
                scale = 1.0
            pred_pv_rem = np.maximum(0.0, pv_base_rem * scale)
            net_err = err_D - err_G
        elif mode == "simulated_nwp":
            rho = 0.45
            pred_pv_rem = np.maximum(0.0, (1.0 - rho) * pv_base_rem + rho * data["pv_kwh"][d, t0:])
            net_err = err_D - (1.0 - rho) * err_G
        else:  # oracle_pv upper bound
            pred_pv_rem = data["pv_kwh"][d, t0:].copy()
            net_err = err_D

        if fluctuating_price:
            pred_c_rem, tom_c_72, _ = bj.causal_price_forecast(
                data, d, h,
                coupled_netload=False,
                use_att3=True,
                pred_load_rem_kwh=pred_load_rem,
                pred_pv_rem_kwh=pred_pv_rem,
                tom_load_72_kwh=tom_load_72,
                tom_pv_72_kwh=tom_pv_72,
            )
        else:
            pred_c_rem = data["att1_price"][t0:].copy()
            tom_c_72 = data["att1_price"][:72].copy()

        prm = bj.V2_ROUTE_A_PARAMS
        slots_abs = np.arange(t0, 144)
        is_peak = pred_c_rem >= 1.05
        is_mid = (pred_c_rem >= 0.60) & (~is_peak)
        h_shift = 0.02 if h == 9 else 0.06
        q0, q1, q2 = prm["rec_intra_base_quantiles"]
        qp = min(0.92, q0 + h_shift)
        qm = min(0.88, q1 + h_shift)
        qv = min(0.82, q2 + h_shift)
        dp, dm, dv = prm["rec_intra_damping"]
        q_peak = np.quantile(net_err, qp, axis=0) if S_hist > 2 else np.full(T_rem, 10.0)
        q_mid = np.quantile(net_err, qm, axis=0) if S_hist > 2 else np.full(T_rem, 8.0)
        q_val = np.quantile(net_err, qv, axis=0) if S_hist > 2 else np.full(T_rem, 4.0)
        buf = np.where(
            is_peak,
            dp * np.maximum(0.0, q_peak),
            np.where(is_mid, dm * np.maximum(0.0, q_mid), dv * np.maximum(0.0, q_val)),
        )
        D_eff = np.maximum(0.0, pred_load_rem + buf)

        # Apply matching v2 dynamic pre-evening-peak SOC floor & causal reachability guard
        base_floor = float(prm["rec_intra_base_floor_addon_kwh"])
        eve_ratio = float(prm["rec_pre_eve_ratio"])
        eve_lo, eve_hi = prm["rec_pre_eve_bounds_kwh"]
        e_floor = np.full(T_rem, mc.E_MIN, dtype=float)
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
            p_fixed_rem=p_fixed_full[t0:].copy(),
            lambda_cvar=0.0,
            e_min_profile=e_floor,
        )

    return _epoch_fn


def main() -> None:
    data = mc.load_full_year_data()

    # 1. Official P3-A Run (M7: {00, 06, 12, 18})
    print("[Problem 3] Running official P3-A (M7: 00/06/12/18)...")
    res_m7 = mc.run_full_year_route_a(
        data, use_att3=True, fluctuating_price=False, adj_hours=(6, 12, 18)
    )
    mc.verify_jan8_31_parity(res_m7["jan8_31_summary"], "P3")

    out_xlsx = mc.RESULTS_DIR / "result3.xlsx"
    write_info = mc.write_multiday_xlsx(
        template_name="result3.xlsx",
        data=data,
        run_res=res_m7,
        has_adjustment=True,
        out_path=out_xlsx,
    )

    ev_m7 = res_m7["eval_summary"]
    oracle = mc.solve_full_year_oracle(
        data, fluctuating_price=False, E_init_eval=ev_m7["E_start_first_day_kwh"]
    )
    regret_yuan = ev_m7["actual_total_cost_yuan"] - oracle["oracle_total_cost_yuan"]
    regret_pct = 100.0 * regret_yuan / oracle["oracle_total_cost_yuan"]

    spec_dates = mc.extract_specified_date_tables(data, res_m7, has_adjustment=True)

    # Save trajectory for Phase 4 figures & Problem 4 baseline comparison
    traj_dir = mc.DATA_DIR / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    sl = slice(mc.EVAL_START_IDX, len(data["date_strs"]))
    np.savez(
        traj_dir / "problem3_p3a.npz",
        p_plan=res_m7["p_plan"][sl],
        q_exec=res_m7["q_exec"][sl],
        uc=res_m7["uc"][sl],
        ud=res_m7["ud"][sl],
        E_start=res_m7["E_start"][sl],
        E_end=res_m7["E_end"][sl],
        E_slots=res_m7["E_slots"][sl],
        emg=res_m7["emg"][sl],
        curt=res_m7["curt"][sl],
        plan_cost_day=res_m7["plan_cost_day"][sl],
        adj_cost_day=res_m7["adj_cost_day"][sl],
        emg_cost_day=res_m7["emg_cost_day"][sl],
        actual_total_cost_day=res_m7["actual_total_cost_day"][sl],
    )

    # 2. Full-Year Forecast-Epoch Ablation (M0, M4, M7, M7_PVOnly + 09:00/15:00 experiments)
    print("[Problem 3] Running full-year epoch ablation suite (M0, M4, M7_PVOnly, +09/15)...")
    ablation_configs = [
        ("M0_00h_only", "00:00 仅日前计划(无日内调整)", (), True, None),
        ("M4_00_06_12h", "00:00 + 06:00 + 12:00", (6, 12), True, None),
        ("M7_all_00_06_12_18h", "00:00 + 06:00 + 12:00 + 18:00 (正式方案)", (6, 12, 18), True, None),
        ("M7_PVOnly_no18h_load_fb", "00/06/12/18(18点禁用负载实时反馈)", (6, 12, 18), False, None),
        (
            "M8a_add09_15_CausalFeedback",
            "增设09:00/15:00(严格因果闭环+观测光伏校正)",
            (6, 9, 12, 15, 18),
            True,
            make_09_15_epoch_fn("causal_feedback"),
        ),
        (
            "M8b_add09_15_SimulatedNWP",
            "增设09:00/15:00(模拟中程气象预报误差降45%)",
            (6, 9, 12, 15, 18),
            True,
            make_09_15_epoch_fn("simulated_nwp"),
        ),
        (
            "M8c_add09_15_OraclePV_UpperBound",
            "增设09:00/15:00(完美光伏信息理论上界)",
            (6, 9, 12, 15, 18),
            True,
            make_09_15_epoch_fn("oracle_pv"),
        ),
    ]

    ablation_results: Dict[str, object] = {}
    base_m0_cost = None
    m7_cost = ev_m7["actual_total_cost_yuan"]

    for key, desc, hours, fb18, custom_fn in ablation_configs:
        if key == "M7_all_00_06_12_18h":
            r = res_m7
        else:
            r = mc.run_full_year_route_a(
                data,
                use_att3=True,
                fluctuating_price=False,
                adj_hours=hours,
                allow_18h_load_feedback=fb18,
                custom_intraday_epoch_fn=custom_fn,
            )
        es = dict(r["eval_summary"])
        es["label"] = desc
        es["adj_hours"] = [0] + list(hours)
        es["runtime_sec"] = float(r["runtime_sec"])
        ablation_results[key] = es
        if key == "M0_00h_only":
            base_m0_cost = es["actual_total_cost_yuan"]

    assert base_m0_cost is not None
    for key, es in ablation_results.items():
        cost = es["actual_total_cost_yuan"]
        es["saving_vs_M0_yuan"] = float(base_m0_cost - cost)
        es["saving_vs_M0_pct"] = float(100.0 * (base_m0_cost - cost) / base_m0_cost)
        es["extra_saving_vs_M7_yuan"] = float(m7_cost - cost)
        es["extra_saving_vs_M7_pct"] = float(100.0 * (m7_cost - cost) / m7_cost)

    # Check Problem 2 comparison
    m4_c = ablation_results["M4_00_06_12h"]["actual_total_cost_yuan"]
    m7pv_c = ablation_results["M7_PVOnly_no18h_load_fb"]["actual_total_cost_yuan"]
    m8a_c = ablation_results["M8a_add09_15_CausalFeedback"]["actual_total_cost_yuan"]
    m8b_c = ablation_results["M8b_add09_15_SimulatedNWP"]["actual_total_cost_yuan"]
    m8c_c = ablation_results["M8c_add09_15_OraclePV_UpperBound"]["actual_total_cost_yuan"]

    ablation_summary = {
        "configs": ablation_results,
        "marginal_decomposition": {
            "M0_to_M4_daytime_saving_yuan": float(base_m0_cost - m4_c),
            "M4_to_M7_18h_total_saving_yuan": float(m4_c - m7_cost),
            "M4_to_M7PVOnly_lookahead_saving_yuan": float(m4_c - m7pv_c),
            "M7PVOnly_to_M7_load_fb_saving_yuan": float(m7pv_c - m7_cost),
            "M7_to_M8a_add09_15_causal_saving_yuan": float(m7_cost - m8a_c),
            "M7_to_M8a_add09_15_causal_saving_pct": float(100.0 * (m7_cost - m8a_c) / m7_cost),
            "M7_to_M8b_add09_15_simNWP_saving_yuan": float(m7_cost - m8b_c),
            "M7_to_M8b_add09_15_simNWP_saving_pct": float(100.0 * (m7_cost - m8b_c) / m7_cost),
            "M7_to_M8c_add09_15_oraclePV_ceiling_yuan": float(m7_cost - m8c_c),
            "M7_to_M8c_add09_15_oraclePV_ceiling_pct": float(100.0 * (m7_cost - m8c_c) / m7_cost),
        },
    }

    p3_metrics = {
        "route": "P3-A",
        "runtime_sec": res_m7["runtime_sec"],
        "jan8_31_parity_check": res_m7["jan8_31_summary"],
        "eval_summary": ev_m7,
        "oracle_benchmark": oracle,
        "regret_yuan": float(regret_yuan),
        "regret_pct": float(regret_pct),
        "specified_dates": spec_dates,
        "epoch_ablation_full_year": ablation_summary,
        "xlsx_export": write_info,
    }
    mc.update_metrics_json({"problem3": p3_metrics})

    print(f"[Problem 3] Written {out_xlsx} (runtime={res_m7['runtime_sec']:.2f}s)")
    print(f"  Jan 8-31 parity verified: {res_m7['jan8_31_summary']['actual_total_cost_yuan']:,.2f} yuan")
    print(
        f"  Eval (334d): PlanCost={ev_m7['plan_cost_yuan']:,.2f}, AdjSheet={ev_m7['adj_sheet_cost_yuan']:,.2f}, "
        f"EmgCost={ev_m7['emergency_cost_yuan']:,.2f} ({ev_m7['emergency_kwh']:,.2f} kWh / {ev_m7['emergency_event_count']} events), "
        f"ActualTotal={ev_m7['actual_total_cost_yuan']:,.2f} yuan (Regret={regret_pct:.2f}%)"
    )
    print("  Epoch Ablation Summary (334d):")
    for k, es in ablation_results.items():
        print(
            f"    {k:34s}: Total={es['actual_total_cost_yuan']:12,.2f}, "
            f"vsM0={es['saving_vs_M0_yuan']:+10,.2f} ({es['saving_vs_M0_pct']:+5.2f}%), "
            f"vsM7={es['extra_saving_vs_M7_yuan']:+9,.2f} ({es['extra_saving_vs_M7_pct']:+5.2f}%)"
        )


if __name__ == "__main__":
    main()
