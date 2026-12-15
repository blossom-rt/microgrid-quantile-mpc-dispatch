"""
Problem 4 Official Solver: Fluctuating Real-Time Pricing (Routes P4_2-A & P4_3-A)
================================================================================
Produces:
  - results/result4-2.xlsx (2025-02-01 .. 2025-12-31, P4_2-A, Att2+Att4 history, no Att3)
  - results/result4-3.xlsx (2025-02-01 .. 2025-12-31, P4_3-A, Att2+Att3+Att4)
  - results/metrics.json["problem4"] (fluctuating vs fixed TOU costs, oracle regrets,
    storage double-cycle arbitrage frequency, and Table 1-3 for 4 specified dates)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import microgrid_core as mc


def main() -> None:
    data = mc.load_full_year_data()

    # 1. Run P4_2-A (Fluctuating price, day-ahead 0:00 without Att3)
    print("[Problem 4] Running P4_2-A (Fluctuating Price, 0:00 no Att3)...", flush=True)
    res_42 = mc.run_full_year_route_a(
        data, use_att3=False, fluctuating_price=True, adj_hours=()
    )
    mc.verify_jan8_31_parity(res_42["jan8_31_summary"], "P4_2")
    out_42 = mc.RESULTS_DIR / "result4-2.xlsx"
    info_42 = mc.write_multiday_xlsx(
        template_name="result4-2.xlsx",
        data=data,
        run_res=res_42,
        has_adjustment=False,
        out_path=out_42,
    )

    ev_42 = res_42["eval_summary"]
    oracle_42 = mc.solve_full_year_oracle(
        data, fluctuating_price=True, E_init_eval=ev_42["E_start_first_day_kwh"]
    )
    reg_42_yuan = ev_42["actual_total_cost_yuan"] - oracle_42["oracle_total_cost_yuan"]
    reg_42_pct = 100.0 * reg_42_yuan / oracle_42["oracle_total_cost_yuan"]
    spec_42 = mc.extract_specified_date_tables(data, res_42, has_adjustment=False)

    # 2. Run P4_3-A (Fluctuating price, intraday recourse with Att3 at 00/06/12/18)
    print("[Problem 4] Running P4_3-A (Fluctuating Price, 00/06/12/18 with Att3)...", flush=True)
    res_43 = mc.run_full_year_route_a(
        data, use_att3=True, fluctuating_price=True, adj_hours=(6, 12, 18)
    )
    mc.verify_jan8_31_parity(res_43["jan8_31_summary"], "P4_3")
    out_43 = mc.RESULTS_DIR / "result4-3.xlsx"
    info_43 = mc.write_multiday_xlsx(
        template_name="result4-3.xlsx",
        data=data,
        run_res=res_43,
        has_adjustment=True,
        out_path=out_43,
    )

    ev_43 = res_43["eval_summary"]
    oracle_43 = mc.solve_full_year_oracle(
        data, fluctuating_price=True, E_init_eval=ev_43["E_start_first_day_kwh"]
    )
    reg_43_yuan = ev_43["actual_total_cost_yuan"] - oracle_43["oracle_total_cost_yuan"]
    reg_43_pct = 100.0 * reg_43_yuan / oracle_43["oracle_total_cost_yuan"]
    spec_43 = mc.extract_specified_date_tables(data, res_43, has_adjustment=True)

    # Save trajectories for figures
    traj_dir = mc.DATA_DIR / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    sl = slice(mc.EVAL_START_IDX, len(data["date_strs"]))
    for name, res_obj in [("problem4_p42a.npz", res_42), ("problem4_p43a.npz", res_43)]:
        np.savez(
            traj_dir / name,
            p_plan=res_obj["p_plan"][sl],
            q_exec=res_obj["q_exec"][sl],
            uc=res_obj["uc"][sl],
            ud=res_obj["ud"][sl],
            E_start=res_obj["E_start"][sl],
            E_end=res_obj["E_end"][sl],
            E_slots=res_obj["E_slots"][sl],
            emg=res_obj["emg"][sl],
            curt=res_obj["curt"][sl],
            plan_cost_day=res_obj["plan_cost_day"][sl],
            adj_cost_day=res_obj["adj_cost_day"][sl],
            emg_cost_day=res_obj["emg_cost_day"][sl],
            actual_total_cost_day=res_obj["actual_total_cost_day"][sl],
        )

    # 3. Cross-compare fluctuating pricing vs fixed TOU (from metrics.json problem2 & problem3)
    mpath = mc.RESULTS_DIR / "metrics.json"
    fixed_comp = {}
    if mpath.exists():
        with open(mpath, "r", encoding="utf-8") as f:
            cur_m = json.load(f)
        p2_ev = cur_m.get("problem2", {}).get("eval_summary")
        p3_ev = cur_m.get("problem3", {}).get("eval_summary")
        if p2_ev and p3_ev:
            fixed_comp = {
                "P2_fixed_tou_total_cost_yuan": p2_ev["actual_total_cost_yuan"],
                "P4_2_fluctuating_total_cost_yuan": ev_42["actual_total_cost_yuan"],
                "P4_2_vs_P2_cost_diff_yuan": float(
                    ev_42["actual_total_cost_yuan"] - p2_ev["actual_total_cost_yuan"]
                ),
                "P4_2_vs_P2_cost_diff_pct": float(
                    100.0
                    * (ev_42["actual_total_cost_yuan"] - p2_ev["actual_total_cost_yuan"])
                    / p2_ev["actual_total_cost_yuan"]
                ),
                "P3_fixed_tou_total_cost_yuan": p3_ev["actual_total_cost_yuan"],
                "P4_3_fluctuating_total_cost_yuan": ev_43["actual_total_cost_yuan"],
                "P4_3_vs_P3_cost_diff_yuan": float(
                    ev_43["actual_total_cost_yuan"] - p3_ev["actual_total_cost_yuan"]
                ),
                "P4_3_vs_P3_cost_diff_pct": float(
                    100.0
                    * (ev_43["actual_total_cost_yuan"] - p3_ev["actual_total_cost_yuan"])
                    / p3_ev["actual_total_cost_yuan"]
                ),
                "intraday_saving_P4_2_to_P4_3_yuan": float(
                    ev_42["actual_total_cost_yuan"] - ev_43["actual_total_cost_yuan"]
                ),
                "intraday_saving_P4_2_to_P4_3_pct": float(
                    100.0
                    * (ev_42["actual_total_cost_yuan"] - ev_43["actual_total_cost_yuan"])
                    / ev_42["actual_total_cost_yuan"]
                ),
                "storage_arbitrage_comparison": {
                    "P2_dual_cycle_rate_pct": p2_ev["storage_cycles"]["dual_cycle_rate_pct"],
                    "P2_morph_dual_days": p2_ev["storage_cycles"]["morph_dual_cycle_days"],
                    "P2_mean_equiv_cycles": p2_ev["storage_cycles"]["mean_daily_equiv_cycles"],
                    "P3_dual_cycle_rate_pct": p3_ev["storage_cycles"]["dual_cycle_rate_pct"],
                    "P3_morph_dual_days": p3_ev["storage_cycles"]["morph_dual_cycle_days"],
                    "P3_mean_equiv_cycles": p3_ev["storage_cycles"]["mean_daily_equiv_cycles"],
                    "P4_2_dual_cycle_rate_pct": ev_42["storage_cycles"]["dual_cycle_rate_pct"],
                    "P4_2_morph_dual_days": ev_42["storage_cycles"]["morph_dual_cycle_days"],
                    "P4_2_mean_equiv_cycles": ev_42["storage_cycles"]["mean_daily_equiv_cycles"],
                    "P4_3_dual_cycle_rate_pct": ev_43["storage_cycles"]["dual_cycle_rate_pct"],
                    "P4_3_morph_dual_days": ev_43["storage_cycles"]["morph_dual_cycle_days"],
                    "P4_3_mean_equiv_cycles": ev_43["storage_cycles"]["mean_daily_equiv_cycles"],
                },
            }

    p4_metrics = {
        "p4_2": {
            "route": "P4_2-A",
            "runtime_sec": res_42["runtime_sec"],
            "jan8_31_parity_check": res_42["jan8_31_summary"],
            "eval_summary": ev_42,
            "oracle_benchmark": oracle_42,
            "regret_yuan": float(reg_42_yuan),
            "regret_pct": float(reg_42_pct),
            "specified_dates": spec_42,
            "xlsx_export": info_42,
        },
        "p4_3": {
            "route": "P4_3-A",
            "runtime_sec": res_43["runtime_sec"],
            "jan8_31_parity_check": res_43["jan8_31_summary"],
            "eval_summary": ev_43,
            "oracle_benchmark": oracle_43,
            "regret_yuan": float(reg_43_yuan),
            "regret_pct": float(reg_43_pct),
            "specified_dates": spec_43,
            "xlsx_export": info_43,
        },
        "fluctuating_vs_fixed_tou_comparison": fixed_comp,
    }
    mc.update_metrics_json({"problem4": p4_metrics})

    print(f"[Problem 4-2] Written {out_42} (runtime={res_42['runtime_sec']:.2f}s)")
    print(f"  Jan 8-31 parity verified: {res_42['jan8_31_summary']['actual_total_cost_yuan']:,.2f} yuan")
    print(
        f"  Eval (334d): PlanCost={ev_42['plan_cost_yuan']:,.2f}, EmgCost={ev_42['emergency_cost_yuan']:,.2f} "
        f"({ev_42['emergency_kwh']:,.2f} kWh / {ev_42['emergency_event_count']} events), "
        f"ActualTotal={ev_42['actual_total_cost_yuan']:,.2f} yuan (Oracle={oracle_42['oracle_total_cost_yuan']:,.2f}, Regret={reg_42_pct:.2f}%)"
    )
    print(f"[Problem 4-3] Written {out_43} (runtime={res_43['runtime_sec']:.2f}s)")
    print(f"  Jan 8-31 parity verified: {res_43['jan8_31_summary']['actual_total_cost_yuan']:,.2f} yuan")
    print(
        f"  Eval (334d): PlanCost={ev_43['plan_cost_yuan']:,.2f}, AdjSheet={ev_43['adj_sheet_cost_yuan']:,.2f}, "
        f"EmgCost={ev_43['emergency_cost_yuan']:,.2f} ({ev_43['emergency_kwh']:,.2f} kWh / {ev_43['emergency_event_count']} events), "
        f"ActualTotal={ev_43['actual_total_cost_yuan']:,.2f} yuan (Oracle={oracle_43['oracle_total_cost_yuan']:,.2f}, Regret={reg_43_pct:.2f}%)"
    )
    if fixed_comp:
        sc = fixed_comp["storage_arbitrage_comparison"]
        print(
            f"  Dual-Cycle Arbitrage: P2={sc['P2_dual_cycle_rate_pct']:.1f}% ({sc['P2_morph_dual_days']}d), "
            f"P3={sc['P3_dual_cycle_rate_pct']:.1f}% ({sc['P3_morph_dual_days']}d), "
            f"P4-2={sc['P4_2_dual_cycle_rate_pct']:.1f}% ({sc['P4_2_morph_dual_days']}d), "
            f"P4-3={sc['P4_3_dual_cycle_rate_pct']:.1f}% ({sc['P4_3_morph_dual_days']}d)"
        )


if __name__ == "__main__":
    main()
