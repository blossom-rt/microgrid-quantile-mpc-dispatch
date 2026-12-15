"""
Problem 1 Official Solver: Deterministic Periodic Steady-State Linear Program
=============================================================================
Produces:
  - results/result1.xlsx (Option 1A: E_0 = E_144 free in [1200, 10800] kWh)
  - results/metrics.json["problem1"] (Option 1A main + Option 1B fixed 6000 kWh comparison)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import microgrid_core as mc


def solve_problem1_lp(
    c_p: np.ndarray,
    D: np.ndarray,
    G: np.ndarray,
    fix_6000: bool,
) -> Dict[str, object]:
    # Variables: p(144), uc(144), ud(144), E(145: E_0 .. E_144)
    n_vars = 144 * 3 + 145
    obj = np.zeros(n_vars)
    obj[:144] = c_p
    obj[144:432] = mc.WEAR_EPS

    rows_ub, cols_ub, vals_ub, b_ub = [], [], [], []
    for t in range(144):
        rows_ub.extend([t, t, t])
        cols_ub.extend([t, 144 + t, 288 + t])
        vals_ub.extend([-1.0, 1.0, -1.0])
        b_ub.append(G[t] - D[t])

    rows_eq, cols_eq, vals_eq, b_eq = [], [], [], []
    for t in range(144):
        rows_eq.extend([t, t, t, t])
        cols_eq.extend([432 + t + 1, 432 + t, 144 + t, 288 + t])
        vals_eq.extend([1.0, -1.0, -mc.ETA_C, mc.INV_ETA_D])
        b_eq.append(0.0)
    rows_eq.extend([144, 144])
    cols_eq.extend([432, 432 + 144])
    vals_eq.extend([1.0, -1.0])
    b_eq.append(0.0)

    A_ub = sparse.csc_matrix((vals_ub, (rows_ub, cols_ub)), shape=(144, n_vars))
    A_eq = sparse.csc_matrix((vals_eq, (rows_eq, cols_eq)), shape=(145, n_vars))
    bounds = (
        [(0.0, None)] * 144
        + [(0.0, mc.U_MAX)] * 288
        + [
            (6000.0, 6000.0) if (fix_6000 and i in (0, 144)) else (mc.E_MIN, mc.E_MAX)
            for i in range(145)
        ]
    )
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert res.success, f"Problem 1 LP failed (fix_6000={fix_6000}): {res.message}"

    p = res.x[:144]
    uc = res.x[144:288]
    ud = res.x[288:432]
    E = res.x[432:]
    curt = np.maximum(0.0, p + G + ud - uc - D)

    t1_slots = {lbl: float(p[idx]) for lbl, idx in mc.TABLE1_SLOT_LABELS}
    t2_blocks = {
        lbl: {
            "charge_kwh": float(np.sum(uc[s0:s1])),
            "discharge_kwh": float(np.sum(ud[s0:s1])),
        }
        for lbl, s0, s1 in mc.BLOCK_LABELS
    }

    return {
        "arrays": {"p": p, "uc": uc, "ud": ud, "E": E, "curt": curt},
        "summary": {
            "E_0_kwh": float(E[0]),
            "E_144_kwh": float(E[-1]),
            "E_min_reached_kwh": float(np.min(E)),
            "E_max_reached_kwh": float(np.max(E)),
            "total_purchase_kwh": float(np.sum(p)),
            "total_cost_yuan": float(np.dot(c_p, p)),
            "total_charge_kwh": float(np.sum(uc)),
            "total_discharge_kwh": float(np.sum(ud)),
            "total_curtailment_kwh": float(np.sum(curt)),
            "max_simultaneous_uc_ud": float(np.max(np.minimum(uc, ud))),
            "table1_purchase": {
                "slots_kwh": t1_slots,
                "total_purchase_kwh": float(np.sum(p)),
                "total_cost_yuan": float(np.dot(c_p, p)),
            },
            "table2_storage": {
                "blocks": t2_blocks,
                "E_00_kwh": float(E[0]),
                "E_24_kwh": float(E[-1]),
            },
        },
    }


def main() -> None:
    data = mc.load_full_year_data()
    c_p = data["att1_price"]
    D = data["att1_load_kw"] * mc.DT
    G = data["att1_pv_kw"] * mc.DT

    opt1a = solve_problem1_lp(c_p, D, G, fix_6000=False)
    opt1b = solve_problem1_lp(c_p, D, G, fix_6000=True)

    arr = opt1a["arrays"]
    out_xlsx = mc.RESULTS_DIR / "result1.xlsx"
    mc.write_result1_xlsx(arr["p"], arr["uc"], arr["ud"], arr["E"], c_p, out_xlsx)

    # Also save 10-min trajectory for plotting in Phase 4
    traj_dir = mc.DATA_DIR / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        traj_dir / "problem1_opt1a.npz",
        p=arr["p"], uc=arr["uc"], ud=arr["ud"], E=arr["E"], curt=arr["curt"],
        price=c_p, load_kwh=D, pv_kwh=G,
        p_1b=opt1b["arrays"]["p"], E_1b=opt1b["arrays"]["E"],
    )

    p1_metrics = {
        "option_1A_main": opt1a["summary"],
        "option_1B_fixed_6000": opt1b["summary"],
        "cost_saving_1A_vs_1B_yuan": float(
            opt1b["summary"]["total_cost_yuan"] - opt1a["summary"]["total_cost_yuan"]
        ),
        "xlsx_path": str(out_xlsx),
    }
    mc.update_metrics_json({"problem1": p1_metrics}, embed_jan_benchmark=True)

    s1a = opt1a["summary"]
    s1b = opt1b["summary"]
    print(f"[Problem 1] Written {out_xlsx}")
    print(f"  Option 1A (main): E0=E144={s1a['E_0_kwh']:.2f} kWh, Purchase={s1a['total_purchase_kwh']:.2f} kWh, Cost={s1a['total_cost_yuan']:.2f} yuan")
    print(f"  Option 1B (6000): E0=E144={s1b['E_0_kwh']:.2f} kWh, Purchase={s1b['total_purchase_kwh']:.2f} kWh, Cost={s1b['total_cost_yuan']:.2f} yuan (diff={p1_metrics['cost_saving_1A_vs_1B_yuan']:.2f} yuan)")


if __name__ == "__main__":
    main()
