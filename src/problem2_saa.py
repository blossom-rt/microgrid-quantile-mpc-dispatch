"""
Problem 2 Official Solver: Causal Day-Ahead Quantile-Safety LP (Route P2-A)
==========================================================================
Produces:
  - results/result2.xlsx (2025-02-01 .. 2025-12-31, 334 days)
  - results/metrics.json["problem2"] (itemized/total costs, oracle regret, storage cycles,
    and Table 1-3 records for 2025-03-20 / 06-21 / 09-23 / 12-21)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import microgrid_core as mc


def main() -> None:
    data = mc.load_full_year_data()

    run_res = mc.run_full_year_route_a(
        data,
        use_att3=False,
        fluctuating_price=False,
        adj_hours=(),
    )
    mc.verify_jan8_31_parity(run_res["jan8_31_summary"], "P2")

    out_xlsx = mc.RESULTS_DIR / "result2.xlsx"
    write_info = mc.write_multiday_xlsx(
        template_name="result2.xlsx",
        data=data,
        run_res=run_res,
        has_adjustment=False,
        out_path=out_xlsx,
    )

    ev = run_res["eval_summary"]
    oracle = mc.solve_full_year_oracle(
        data,
        fluctuating_price=False,
        E_init_eval=ev["E_start_first_day_kwh"],
    )
    regret_yuan = ev["actual_total_cost_yuan"] - oracle["oracle_total_cost_yuan"]
    regret_pct = 100.0 * regret_yuan / oracle["oracle_total_cost_yuan"]

    spec_dates = mc.extract_specified_date_tables(data, run_res, has_adjustment=False)

    # Save trajectory for Phase 4 figures & Problem 4 baseline comparison
    traj_dir = mc.DATA_DIR / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    sl = slice(mc.EVAL_START_IDX, len(data["date_strs"]))
    np.savez(
        traj_dir / "problem2_p2a.npz",
        p_plan=run_res["p_plan"][sl],
        uc=run_res["uc"][sl],
        ud=run_res["ud"][sl],
        E_start=run_res["E_start"][sl],
        E_end=run_res["E_end"][sl],
        E_slots=run_res["E_slots"][sl],
        emg=run_res["emg"][sl],
        curt=run_res["curt"][sl],
        plan_cost_day=run_res["plan_cost_day"][sl],
        emg_cost_day=run_res["emg_cost_day"][sl],
        actual_total_cost_day=run_res["actual_total_cost_day"][sl],
    )

    p2_metrics = {
        "route": "P2-A",
        "runtime_sec": run_res["runtime_sec"],
        "jan8_31_parity_check": run_res["jan8_31_summary"],
        "eval_summary": ev,
        "oracle_benchmark": oracle,
        "regret_yuan": float(regret_yuan),
        "regret_pct": float(regret_pct),
        "specified_dates": spec_dates,
        "xlsx_export": write_info,
    }
    mc.update_metrics_json({"problem2": p2_metrics})

    print(f"[Problem 2] Written {out_xlsx} (runtime={run_res['runtime_sec']:.2f}s)")
    print(f"  Jan 8-31 parity verified: {run_res['jan8_31_summary']['actual_total_cost_yuan']:,.2f} yuan")
    print(
        f"  Eval (334d): PlanCost={ev['plan_cost_yuan']:,.2f}, EmgCost={ev['emergency_cost_yuan']:,.2f} "
        f"({ev['emergency_kwh']:,.2f} kWh / {ev['emergency_event_count']} events / {ev['emergency_days']} days), "
        f"ActualTotal={ev['actual_total_cost_yuan']:,.2f} yuan (Oracle={oracle['oracle_total_cost_yuan']:,.2f}, Regret={regret_pct:.2f}%)"
    )


if __name__ == "__main__":
    main()
