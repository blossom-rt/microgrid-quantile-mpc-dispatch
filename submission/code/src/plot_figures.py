"""
Publication-Grade Scientific Figure Generator (Phase 5)
=======================================================
Follows academic scientific publication style & color standards (Okabe-Ito palette,
300 DPI PNG + vector PDF dual export, verified Chinese typography, zero fabricated data).

Outputs in `paper/figures/`:
  - fig1_seasonal_balance.{png,pdf}        : Four typical seasonal days power balance & P2 vs P3 purchase
  - fig2_soc_dual_cycle.{png,pdf}          : Fixed TOU vs RT Duck-Curve price & storage SOC dual-cycle
  - fig3_algorithm_comparison.{png,pdf}    : Jan Horse Race (Routes A/B/C) & Full-Year multi-policy comparison
  - fig4_epoch_ablation.{png,pdf}          : P3 forecast epoch ablation (M0..M8c) & 18:00 feedback isolation
  - fig5_sensitivity_analysis.{png,pdf}    : Real 334-day sensitivity to quantile shift & rolling window
  - fig6_forecast_error_decay.{png,pdf}    : Att3 multi-epoch (0/6/12/18h) PV error step decay & residual boxplots
  - fig7_cumulative_cost_evolution.{png,pdf}: 334-day cumulative cost & emergency energy evolution (P2/P3/P4-2/P4-3)
  - fig8_emergency_heatmap.{png,pdf}       : 334-day Month x 24h emergency purchase heatmap (P2 vs P3)
  - system_architecture.{png,pdf}          : Non-isolated microgrid energy flow & causal rolling MPC schematic
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_processed"
TRAJ_DIR = DATA_DIR / "trajectories"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"

# Okabe-Ito colorblind-safe academic palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#111827"

SPEC_DATES = [
    ("2025-03-20", "2025.3.20（春分典型日）"),
    ("2025-06-21", "2025.6.21（夏至典型日）"),
    ("2025-09-23", "2025.9.23（秋分典型日）"),
    ("2025-12-21", "2025.12.21（冬至典型日）"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_fig(fig: plt.Figure, stem: str, dpi: int = 300) -> List[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p_png = FIG_DIR / f"{stem}.png"
    p_pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(p_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(p_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [p_png, p_pdf]


# ==============================================================================
# Figure 1: Four Seasonal Typical Days Power Balance & P2 vs P3 Purchase
# ==============================================================================
def plot_fig1_seasonal_balance(metrics: Dict[str, object]) -> List[Path]:
    load_df = pd.read_csv(DATA_DIR / "att24_load_kw.csv", index_col="date")
    pv_df = pd.read_csv(DATA_DIR / "att24_pv_kw.csv", index_col="date")
    eval_dates = list(load_df.index)[31:]

    p2_npz = np.load(TRAJ_DIR / "problem2_p2a.npz")
    p3_npz = np.load(TRAJ_DIR / "problem3_p3a.npz")

    t_hours = (np.arange(144) + 0.5) / 6.0  # slot midpoints in hours [0..24]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), sharex=True, constrained_layout=True)
    axes_flat = axes.ravel()

    handles_for_legend = None
    labels_for_legend = None

    for idx_ax, ((d_str, title_str), ax) in enumerate(zip(SPEC_DATES, axes_flat)):
        ev_idx = eval_dates.index(d_str)
        load_kw = load_df.loc[d_str].to_numpy(dtype=float)
        pv_raw_kw = pv_df.loc[d_str].to_numpy(dtype=float)

        q3_kw = p3_npz["q_exec"][ev_idx] * 6.0
        p2_kw = p2_npz["p_plan"][ev_idx] * 6.0
        ud3_kw = p3_npz["ud"][ev_idx] * 6.0
        emg3_kw = p3_npz["emg"][ev_idx] * 6.0
        curt3_kw = p3_npz["curt"][ev_idx] * 6.0
        pv_used_kw = np.maximum(0.0, pv_raw_kw - curt3_kw)

        # Stacked supply layers on AC bus: PV_used + q_adj + ud + emergency = load + uc
        polys = ax.stackplot(
            t_hours,
            pv_used_kw,
            q3_kw,
            ud3_kw,
            emg3_kw,
            colors=[C_AMBER, C_BLUE, C_GREEN, C_ORANGE],
            alpha=0.82,
            labels=["光伏实际利用 $G_t-\\mathrm{curt}_t$", "P3 调整后外网购电 $q_t$", "储能放电功率 $u_{d,t}$", "紧急购电功率 $\\mathrm{emg}_t$"],
        )
        l_load, = ax.plot(t_hours, load_kw, color=C_DARK, lw=1.8, label="实际小区负载 $D_t$", zorder=5)
        l_p2, = ax.plot(t_hours, p2_kw, color=C_PURPLE, lw=1.4, ls="--", label="P2 日前计划购电对比 $p_t^{\\mathrm{P2}}$", zorder=4)

        if idx_ax == 0:
            handles_for_legend = list(polys) + [l_load, l_p2]
            labels_for_legend = [h.get_label() for h in handles_for_legend]

        # Key metrics annotation box in upper left
        c_p2 = metrics["problem2"]["specified_dates"][d_str]["table1_display_purchase"]["actual_total_cost_yuan"]
        c_p3 = metrics["problem3"]["specified_dates"][d_str]["table1_display_purchase"]["actual_total_cost_yuan"]
        emg3_kwh = metrics["problem3"]["specified_dates"][d_str]["table3_emergency"]["total_emergency_kwh"]
        emg_str = "无紧急购电" if emg3_kwh < 1e-6 else f"紧急购电 {emg3_kwh:.2f} kWh"
        badge = f"P2总费 {c_p2:,.0f} 元 | P3总费 {c_p3:,.0f} 元\nP3 {emg_str}"
        ax.text(
            0.02, 0.96, badge,
            transform=ax.transAxes, va="top", ha="left", fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        )

        ax.set_title(f"({chr(97 + idx_ax)}) {title_str}")
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax.set_xticklabels(["0:00", "4:00", "8:00", "12:00", "16:00", "20:00", "24:00"])
        ymax = max(float(np.max(pv_used_kw + q3_kw + ud3_kw + emg3_kw)), float(np.max(load_kw))) * 1.26
        ax.set_ylim(0, ymax)
        if idx_ax % 2 == 0:
            ax.set_ylabel("功率 (kW)")
        if idx_ax >= 2:
            ax.set_xlabel("时刻 (10 分钟分辨率)")

    fig.legend(
        handles_for_legend, labels_for_legend,
        loc="upper center", ncol=3, frameon=True, fontsize=9.2,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 1.075),
    )
    fig.suptitle("四季典型日微网交流母线功率平衡与日前/滚动购电策略对比（注：供给堆叠高于负载曲线部分为储能充电功率）", y=1.135, fontsize=12.5, fontweight="bold")
    return save_fig(fig, "fig1_seasonal_balance")


# ==============================================================================
# Figure 2: Fixed TOU vs RT Duck-Curve Price & Storage Dual-Cycle Linkage
# ==============================================================================
def plot_fig2_soc_dual_cycle() -> List[Path]:
    att1_price = pd.read_csv(DATA_DIR / "att1_clean.csv")["price"].to_numpy(dtype=float)
    rt_df = pd.read_csv(DATA_DIR / "att24_price.csv", index_col="date")
    eval_dates = list(rt_df.index)[31:]
    rt_eval = rt_df.iloc[31:].to_numpy(dtype=float)

    p3_npz = np.load(TRAJ_DIR / "problem3_p3a.npz")
    p43_npz = np.load(TRAJ_DIR / "problem4_p43a.npz")

    # 145 SOC points (0:00 .. 24:00)
    soc_p3_all = np.column_stack([p3_npz["E_start"], p3_npz["E_slots"]])
    soc_p43_all = np.column_stack([p43_npz["E_start"], p43_npz["E_slots"]])

    t_soc = np.arange(145) / 6.0
    t_mid = (np.arange(144) + 0.5) / 6.0

    # Panel (a) focal duck-curve day: 2025-06-21 (midday dip 0.183 -> evening spike 1.263)
    d_focal = "2025-06-21"
    idx_f = eval_dates.index(d_focal)
    rt_focal = rt_df.loc[d_focal].to_numpy(dtype=float)
    net_pwr_p43_f = (p43_npz["uc"][idx_f] - p43_npz["ud"][idx_f]) * 6.0  # +charge / -discharge kW

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), constrained_layout=True)

    # --- Panel (a): 2025.6.21 Dual-Axis Linkage ---
    ax1.axhspan(1200, 10800, color="#F1F5F9", alpha=0.55, zorder=0)
    ax1.axhline(1200, color=C_GRAY, ls=":", lw=1.0)
    ax1.axhline(10800, color=C_GRAY, ls=":", lw=1.0)

    # Net charge/discharge scaled smoothly on background using secondary-like overlay or sub-bars near bottom
    l_soc3, = ax1.plot(t_soc, soc_p3_all[idx_f], color=C_BLUE, lw=2.0, label="P3 SOC（固定分时电价）", zorder=4)
    l_soc43, = ax1.plot(t_soc, soc_p43_all[idx_f], color=C_ORANGE, lw=2.1, label="P4-3 SOC（实时波动电价）", zorder=5)
    ax1.set_ylim(500, 12200)
    ax1.set_xlim(0, 24)
    ax1.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax1.set_xticklabels(["0:00", "4:00", "8:00", "12:00", "16:00", "20:00", "24:00"])
    ax1.set_xlabel("时刻")
    ax1.set_ylabel("储能储电量 SOC (kWh)")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l_pr1, = ax1_r.plot(t_mid, att1_price, color=C_SKY, lw=1.6, ls="--", label="附件 1 固定分时电价", zorder=3)
    l_pr4, = ax1_r.plot(t_mid, rt_focal, color="#991B1B", lw=1.8, ls="-.", label="附件 4 实时波动电价（6.21）", zorder=3)
    ax1_r.set_ylim(0, 1.85)
    ax1_r.set_ylabel("外网购电电价 (元/kWh)", color="#7F1D1D")

    # Highlight midday duck valley & evening peak
    ax1_r.axvspan(11.0, 14.5, color="#FEF3C7", alpha=0.45, zorder=1)
    ax1_r.annotate(
        f"正午鸭子深谷\n最低 {rt_focal[66:84].min():.3f} 元/kWh",
        xy=(12.5, rt_focal[75]), xytext=(14.8, 0.14),
        arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.1),
        fontsize=8.2, color="#92400E", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#FDE68A", alpha=0.9),
    )
    pk_idx = int(np.argmax(rt_focal))
    ax1_r.annotate(
        f"晚高峰尖峰\n{rt_focal[pk_idx]:.3f} 元/kWh",
        xy=(t_mid[pk_idx], rt_focal[pk_idx]), xytext=(18.3, 1.62),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1),
        fontsize=8.2, color="#991B1B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#FECACA", alpha=0.92),
    )
    ax1.set_title("(a) 2025.6.21 固定分时 vs 波动电价“鸭子曲线”双循环联动")
    h1 = [l_soc3, l_soc43, l_pr1, l_pr4]
    ax1.legend(h1, [x.get_label() for x in h1], loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (b): 334-Day Intraday Mean & IQR ---
    p3_q25, p3_med, p3_q75 = np.quantile(soc_p3_all, [0.25, 0.50, 0.75], axis=0)
    p43_q25, p43_med, p43_q75 = np.quantile(soc_p43_all, [0.25, 0.50, 0.75], axis=0)
    rt_mean = np.mean(rt_eval, axis=0)

    ax2.axhspan(1200, 10800, color="#F1F5F9", alpha=0.55, zorder=0)
    ax2.axhline(1200, color=C_GRAY, ls=":", lw=1.0)
    ax2.axhline(10800, color=C_GRAY, ls=":", lw=1.0)
    ax2.fill_between(t_soc, p3_q25, p3_q75, color=C_BLUE, alpha=0.16, label="P3 SOC 日内四分位带 (IQR)")
    ax2.fill_between(t_soc, p43_q25, p43_q75, color=C_ORANGE, alpha=0.16, label="P4-3 SOC 日内四分位带 (IQR)")
    l_m3, = ax2.plot(t_soc, p3_med, color=C_BLUE, lw=2.1, label="P3 SOC 中位轨迹（100% 双循环）")
    l_m43, = ax2.plot(t_soc, p43_med, color=C_ORANGE, lw=2.1, label="P4-3 SOC 中位轨迹（100% 双循环）")

    ax2.set_ylim(500, 12200)
    ax2.set_xlim(0, 24)
    ax2.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax2.set_xticklabels(["0:00", "4:00", "8:00", "12:00", "16:00", "20:00", "24:00"])
    ax2.set_xlabel("时刻")
    ax2.set_ylabel("储能储电量 SOC (kWh)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l_p1m, = ax2_r.plot(t_mid, att1_price, color=C_SKY, lw=1.5, ls="--", label="固定分时电价")
    l_p4m, = ax2_r.plot(t_mid, rt_mean, color="#991B1B", lw=1.8, ls="-.", label="334 天实时电价均值")
    ax2_r.set_ylim(0, 1.85)
    ax2_r.set_ylabel("外网购电电价 (元/kWh)", color="#7F1D1D")

    # Cycle phase annotations along top/bottom
    for x_txt, txt in [(3.0, "I.夜充"), (8.8, "II.早放"), (13.3, "III.午充"), (19.6, "IV.晚放")]:
        ax2.text(x_txt, 11100, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_DARK)

    ax2.set_title("(b) 全年 334 天日内 SOC 统计规律（夜充–早放–午充–晚放）")
    h2 = [l_m3, l_m43, l_p1m, l_p4m]
    ax2.legend(h2, [x.get_label() for x in h2], loc="lower left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("分时与波动电价激励下的储能 SOC“两充两放”双循环套利机制（运行安全区间 $[1200, 10800]$ kWh）", y=1.03, fontsize=11.5, fontweight="bold")
    return save_fig(fig, "fig2_soc_dual_cycle")


# ==============================================================================
# Figure 3: Jan Three-Route Horse Race & Full-Year Multi-Policy Comparison
# ==============================================================================
def plot_fig3_algorithm_comparison(metrics: Dict[str, object]) -> List[Path]:
    hr = metrics["jan_benchmark_summary"]["horse_race"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), constrained_layout=True)

    # --- Panel (a): Jan 8-31 Horse Race (P2 & P3 across Routes A/B/C) ---
    groups = ["问题 2（日前计划）", "问题 3（4 时刻滚动）"]
    x = np.arange(len(groups))
    w = 0.24
    routes = [("A", "路线 A：分位数 LP / MPC (冠军)", C_BLUE),
              ("B", "路线 B：轨迹 SAA / CVaR-MSP", C_ORANGE),
              ("C", "路线 C：盒子鲁棒 + 情景随机", C_GREEN)]

    for j, (rk, rlabel, rcol) in enumerate(routes):
        vals = [hr["P2"]["routes"][rk]["actual_total_cost_yuan"] / 1e4,
                hr["P3"]["routes"][rk]["actual_total_cost_yuan"] / 1e4]
        regs = [hr["P2"]["routes"][rk]["oracle_regret_pct"],
                hr["P3"]["routes"][rk]["oracle_regret_pct"]]
        ms_vals = [hr["P2"]["routes"][rk]["mean_solve_ms_per_day"],
                   hr["P3"]["routes"][rk]["mean_solve_ms_per_day"]]
        bars = ax1.bar(x + (j - 1) * w, vals, width=w * 0.92, color=rcol, alpha=0.88, label=rlabel)
        for bx, val, reg, ms in zip(bars, vals, regs, ms_vals):
            ax1.text(
                bx.get_x() + bx.get_width() / 2, val + 0.6,
                f"{val:.1f}万\n(+{reg:.2f}%)\n{ms:.0f}ms",
                ha="center", va="bottom", fontsize=8.2, color=C_DARK,
            )

    orc_p2 = hr["P2"]["oracle"]["oracle_total_cost_yuan"] / 1e4
    ax1.axhline(orc_p2, color=C_DARK, ls="--", lw=1.4, label=f"全知 Oracle 下界（{orc_p2:.2f} 万元）")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(100, 148)
    ax1.set_ylabel("24 天实际总购电费用 (万元)")
    ax1.set_title("(a) 1 月 8–31 日三流派严格因果赛马（含 Oracle 差距与单日耗时）")
    ax1.legend(loc="upper right", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (b): Full-Year 334-Day Cost Stack & Emergency Purchase ---
    p2e = metrics["problem2"]["eval_summary"]
    p3e = metrics["problem3"]["eval_summary"]
    p42e = metrics["problem4"]["p4_2"]["eval_summary"]
    p43e = metrics["problem4"]["p4_3"]["eval_summary"]

    scen_labels = ["问题 2\n(固定·日前)", "问题 3\n(固定·滚动)", "问题 4-2\n(波动·日前)", "问题 4-3\n(波动·滚动)"]
    sched_costs = np.array([
        p2e["plan_cost_yuan"], p3e["adj_sheet_cost_yuan"],
        p42e["plan_cost_yuan"], p43e["adj_sheet_cost_yuan"]
    ]) / 1e4
    emg_costs = np.array([
        p2e["emergency_cost_yuan"], p3e["emergency_cost_yuan"],
        p42e["emergency_cost_yuan"], p43e["emergency_cost_yuan"]
    ]) / 1e4
    tot_costs = sched_costs + emg_costs
    oracles = np.array([
        metrics["problem2"]["oracle_benchmark"]["oracle_total_cost_yuan"],
        metrics["problem3"]["oracle_benchmark"]["oracle_total_cost_yuan"],
        metrics["problem4"]["p4_2"]["oracle_benchmark"]["oracle_total_cost_yuan"],
        metrics["problem4"]["p4_3"]["oracle_benchmark"]["oracle_total_cost_yuan"],
    ]) / 1e4
    emg_mwh = np.array([
        p2e["emergency_kwh"], p3e["emergency_kwh"],
        p42e["emergency_kwh"], p43e["emergency_kwh"]
    ]) / 1e3

    xp = np.arange(4)
    wb = 0.48
    ax2.bar(xp, sched_costs, width=wb, color=C_BLUE, alpha=0.86, label="计划 / 调整结算电费")
    ax2.bar(xp, emg_costs, bottom=sched_costs, width=wb, color=C_ORANGE, alpha=0.90, label="5 倍惩罚紧急购电费")
    ax2.scatter(xp, oracles, marker="_", s=380, linewidths=2.5, color=C_DARK, zorder=6, label="全知 Oracle 理论下界")

    for i in range(4):
        ax2.text(xp[i], tot_costs[i] + 18, f"{tot_costs[i]:.1f} 万", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_DARK)

    # Cost reduction arrows P2->P3 and P4-2->P4-3
    p23_save_pct = 100.0 * (tot_costs[0] - tot_costs[1]) / tot_costs[0]
    p4_save_pct = 100.0 * (tot_costs[2] - tot_costs[3]) / tot_costs[2]
    ax2.annotate(f"滚动降本\n-{p23_save_pct:.2f}%", xy=(1, tot_costs[1] + 75), xytext=(0.95, 1665),
                 ha="center", fontsize=8.6, fontweight="bold", color=C_GREEN,
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3))
    ax2.annotate(f"滚动降本\n-{p4_save_pct:.2f}%", xy=(3, tot_costs[3] + 75), xytext=(2.85, 1725),
                 ha="center", fontsize=8.6, fontweight="bold", color=C_GREEN,
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3))

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l_emg, = ax2_r.plot(xp, emg_mwh, color="#991B1B", marker="D", ms=6.5, lw=1.8, ls="-", label="全年紧急购电量 (MWh)")
    for i in range(4):
        ax2_r.text(
            xp[i] + 0.14, emg_mwh[i] + 8, f"{emg_mwh[i]:.1f}",
            fontsize=8.6, fontweight="bold", color="#991B1B", zorder=7,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.88),
        )
    ax2_r.set_ylim(0, 520)
    ax2_r.set_ylabel("全年紧急购电量 (MWh)", color="#991B1B")

    ax2.set_xticks(xp)
    ax2.set_xticklabels(scen_labels)
    ax2.set_ylim(0, 2180)
    ax2.set_ylabel("334 天实际总费用 (万元)")
    ax2.set_title("(b) 全年 334 天费用结构、Oracle 下界与紧急购电降幅对比")
    h_b, l_b = ax2.get_legend_handles_labels()
    ax2.legend(h_b + [l_emg], l_b + [l_emg.get_label()], loc="upper left", ncol=2, fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("算法流派离线赛马优选与全周期多情景经济性及风险对比", y=1.055, fontsize=12.0, fontweight="bold")
    return save_fig(fig, "fig3_algorithm_comparison")


# ==============================================================================
# Figure 4: P3 Forecast Epoch Ablation (M0..M8c) & 18:00 Feedback Split
# ==============================================================================
def plot_fig4_epoch_ablation(metrics: Dict[str, object]) -> List[Path]:
    abl = metrics["problem3"]["epoch_ablation_full_year"]
    cfgs = abl["configs"]
    marg = abl["marginal_decomposition"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), constrained_layout=True)

    # --- Panel (a): Marginal Saving Decomposition Waterfall (relative to M0) ---
    # Steps from M0 -> M4 -> M7_PVOnly -> M7 -> M8a -> M8b -> M8c
    s_m0_m4 = marg["M0_to_M4_daytime_saving_yuan"] / 1e4
    s_m4_m7pv = marg["M4_to_M7PVOnly_lookahead_saving_yuan"] / 1e4
    s_m7pv_m7 = marg["M7PVOnly_to_M7_load_fb_saving_yuan"] / 1e4
    s_m7_m8a = marg["M7_to_M8a_add09_15_causal_saving_yuan"] / 1e4
    s_m8a_m8b = (cfgs["M8a_add09_15_CausalFeedback"]["actual_total_cost_yuan"] - cfgs["M8b_add09_15_SimulatedNWP"]["actual_total_cost_yuan"]) / 1e4
    s_m8b_m8c = (cfgs["M8b_add09_15_SimulatedNWP"]["actual_total_cost_yuan"] - cfgs["M8c_add09_15_OraclePV_UpperBound"]["actual_total_cost_yuan"]) / 1e4

    step_names = [
        "06/12 时\n日间滚动\n(M0→M4)",
        "18 时次日\n光伏前瞻\n(M4→PVOnly)",
        "18 时负载\n实时反馈\n(PVOnly→M7)",
        "09/15 因果\n闭环校正\n(M7→M8a)",
        "09/15 模拟\n中程气象\n(M8a→M8b)",
        "09/15 完美\n光伏上界\n(M8b→M8c)",
    ]
    deltas = np.array([s_m0_m4, s_m4_m7pv, s_m7pv_m7, s_m7_m8a, s_m8a_m8b, s_m8b_m8c])
    cum_before = np.concatenate([[0.0], np.cumsum(deltas[:-1])])
    colors = [C_BLUE, C_SKY, C_GREEN, C_PURPLE, "#9CA3AF", "#CBD5E1"]
    hatches = ["", "", "", "", "//", ".."]

    x = np.arange(len(step_names))
    for i in range(len(step_names)):
        bottom = min(cum_before[i], cum_before[i] + deltas[i])
        height = abs(deltas[i])
        ax1.bar(
            x[i], height, bottom=bottom, width=0.58,
            color=colors[i], hatch=hatches[i], edgecolor=C_DARK, linewidth=0.7,
        )
        y_top = cum_before[i] + deltas[i]
        va = "bottom" if deltas[i] >= 0 else "top"
        dy = 1.6 if deltas[i] >= 0 else -1.6
        ax1.text(x[i], y_top + dy, f"{deltas[i]:+.2f}万", ha="center", va=va, fontsize=8.0, fontweight="bold")
        if i < len(step_names) - 1:
            ax1.plot([x[i] + 0.29, x[i + 1] - 0.29], [y_top, y_top], color=C_GRAY, ls=":", lw=1.0)

    fb_pct = 100.0 * s_m7pv_m7 / (s_m4_m7pv + s_m7pv_m7)
    y_max_a1 = max(124.0, float(np.max(np.cumsum(deltas))) + 20.0)
    ax1.annotate(
        f"18:00 总降本 {s_m4_m7pv + s_m7pv_m7:.2f} 万元中\n{fb_pct:.1f}% 来自负载状态反馈",
        xy=(1.71, cum_before[2] + 0.5 * deltas[2]), xytext=(0.95, y_max_a1 * 0.84),
        ha="center", fontsize=8.2, fontweight="bold", color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=C_GREEN),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2, connectionstyle="arc3,rad=0.15"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(step_names, fontsize=8.0)
    ax1.set_ylim(0, y_max_a1)
    ax1.set_ylabel("较 M0 基准累计节省费用 (万元)")
    ax1.set_title("(a) 预报时刻边际降本瀑布分解与 18:00 反馈剥离")

    # --- Panel (b): Total Cost & Emergency Energy Across M0..M8c ---
    order = [
        ("M0_00h_only", "M0 仅日前(00h)"),
        ("M4_00_06_12h", "M4 (00/06/12h)"),
        ("M7_PVOnly_no18h_load_fb", "M7_PVOnly(禁18h负载反馈)"),
        ("M7_all_00_06_12_18h", "M7 正式方案(00/06/12/18h)"),
        ("M8a_add09_15_CausalFeedback", "M8a 增设09/15(因果反馈)"),
        ("M8b_add09_15_SimulatedNWP", "M8b 增设09/15(模拟NWP)*"),
        ("M8c_add09_15_OraclePV_UpperBound", "M8c 增设09/15(完美光伏)*"),
    ]
    y_pos = np.arange(len(order))[::-1]
    save_m0 = np.array([cfgs[k]["saving_vs_M0_yuan"] / 1e4 for k, _ in order])
    emg_mwh = np.array([cfgs[k]["emergency_kwh"] / 1e3 for k, _ in order])
    lbls = [lbl for _, lbl in order]
    bar_cols = [C_GRAY, C_SKY, C_AMBER, C_BLUE, C_PURPLE, "#9CA3AF", "#CBD5E1"]
    bar_hats = ["", "", "", "", "", "//", ".."]

    for yp, sv, em, col, ht in zip(y_pos, save_m0, emg_mwh, bar_cols, bar_hats):
        ax2.barh(yp, sv, height=0.56, color=col, hatch=ht, edgecolor=C_DARK, linewidth=0.7, alpha=0.9)
        ax2.text(
            max(sv, 0) + 1.5, yp,
            f"降本 {sv:.2f} 万 | 紧急购电 {em:.1f} MWh",
            va="center", ha="left", fontsize=7.9, color=C_DARK,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lbls, fontsize=8.3)
    ax2.set_xlim(0, max(155.0, float(np.max(save_m0)) + 52.0))
    ax2.set_xlabel("较 M0（仅 00:00 计划）全年净节省费用 (万元)")
    ax2.set_title("(b) 全年消融总对比（* 为反事实/理论上界参照）")

    fig.suptitle("问题 3 日内预报时刻消融实验与增设 09:00/15:00 边际价值诊断（2025.2.1–12.31）", y=1.03, fontsize=11.5, fontweight="bold")
    return save_fig(fig, "fig4_epoch_ablation")


# ==============================================================================
# Figure 5: Sensitivity Analysis (Quantile Shift & Rolling History Window)
# ==============================================================================
def plot_fig5_sensitivity() -> List[Path]:
    sens_path = RESULTS_DIR / "sensitivity_cache.json"
    if not sens_path.exists():
        raise FileNotFoundError(f"Missing {sens_path}; run src/run_sensitivity.py first.")
    sens = json.loads(sens_path.read_text(encoding="utf-8"))

    q_rows = sens["quantile_sweep"]
    w_rows = sens["window_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), constrained_layout=True)

    # --- Panel (a): Quantile Level Shift Sensitivity ---
    deltas = np.array([r["delta"] for r in q_rows])
    p2_tot = np.array([r["p2_total_cost_yuan"] / 1e4 for r in q_rows])
    p3_tot = np.array([r["p3_total_cost_yuan"] / 1e4 for r in q_rows])
    p2_emg = np.array([r["p2_emg_kwh"] / 1e3 for r in q_rows])
    p3_emg = np.array([r["p3_emg_kwh"] / 1e3 for r in q_rows])

    l1, = ax1.plot(deltas, p2_tot, color=C_BLUE, marker="o", lw=2.0, label="P2 实际总费用 (万元, 左轴)")
    l2, = ax1.plot(deltas, p3_tot, color=C_GREEN, marker="s", lw=2.0, label="P3 实际总费用 (万元, 左轴)")
    ax1.axvline(0.0, color=C_GRAY, ls=":", lw=1.3, label="采用基准参数 ($\\Delta\\alpha=0$)")
    for d, v2, v3 in zip(deltas, p2_tot, p3_tot):
        ax1.text(d, v2 + 3.0, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_BLUE)
        ax1.text(d, v3 - 3.5, f"{v3:.1f}", ha="center", va="top", fontsize=7.5, color=C_GREEN)

    ax1.set_xlabel("安全分位数偏移量 $\\Delta\\alpha$（P2 峰荷基准 0.93，P3 日内基准 0.77–0.85）")
    ax1.set_ylabel("334 天实际总费用 (万元)")
    ax1.set_ylim(min(p3_tot.min(), p2_tot.min()) - 25, max(p2_tot.max(), p3_tot.max()) + 40)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l3, = ax1_r.plot(deltas, p2_emg, color=C_ORANGE, marker="^", ls="--", lw=1.5, label="P2 紧急购电量 (MWh, 右轴)")
    l4, = ax1_r.plot(deltas, p3_emg, color=C_PURPLE, marker="v", ls="--", lw=1.5, label="P3 紧急购电量 (MWh, 右轴)")
    ax1_r.set_ylabel("全年紧急购电量 (MWh)", color=C_ORANGE)
    ax1_r.set_ylim(0, max(p2_emg.max(), p3_emg.max()) * 1.65)
    ax1.set_title("(a) 安全分位数水平对总费用与紧急购电风险的双重影响")
    h1 = [l1, l2, l3, l4]
    ax1.legend(h1, [x.get_label() for x in h1], loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (b): Rolling History Window Length Sensitivity ---
    ws = np.array([r["window_days"] for r in w_rows])
    p2_wt = np.array([r["p2_total_cost_yuan"] / 1e4 for r in w_rows])
    p3_wt = np.array([r["p3_total_cost_yuan"] / 1e4 for r in w_rows])
    p2_we = np.array([r["p2_emg_kwh"] / 1e3 for r in w_rows])
    p3_we = np.array([r["p3_emg_kwh"] / 1e3 for r in w_rows])

    m1, = ax2.plot(ws, p2_wt, color=C_BLUE, marker="o", lw=2.0, label="P2 实际总费用 (万元, 左轴)")
    m2, = ax2.plot(ws, p3_wt, color=C_GREEN, marker="s", lw=2.0, label="P3 实际总费用 (万元, 左轴)")
    ax2.axvline(28, color=C_GRAY, ls=":", lw=1.3, label="采用基准窗口 ($W=28$ 天)")
    for wv, v2, v3 in zip(ws, p2_wt, p3_wt):
        ax2.text(wv, v2 + 3.0, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_BLUE)
        ax2.text(wv, v3 - 3.5, f"{v3:.1f}", ha="center", va="top", fontsize=7.5, color=C_GREEN)

    ax2.set_xlabel("历史残差池滑动窗口长度 $W$ (天)")
    ax2.set_ylabel("334 天实际总费用 (万元)")
    ax2.set_xticks(ws)
    ax2.set_ylim(min(p3_wt.min(), p2_wt.min()) - 25, max(p2_wt.max(), p3_wt.max()) + 40)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    m3, = ax2_r.plot(ws, p2_we, color=C_ORANGE, marker="^", ls="--", lw=1.5, label="P2 紧急购电量 (MWh, 右轴)")
    m4, = ax2_r.plot(ws, p3_we, color=C_PURPLE, marker="v", ls="--", lw=1.5, label="P3 紧急购电量 (MWh, 右轴)")
    ax2_r.set_ylabel("全年紧急购电量 (MWh)", color=C_ORANGE)
    ax2_r.set_ylim(0, max(p2_we.max(), p3_we.max()) * 1.65)
    ax2.set_title("(b) 滑动窗口长度对非平稳季节漂移适应性与尾部风险的影响")
    h2 = [m1, m2, m3, m4]
    ax2.legend(h2, [x.get_label() for x in h2], loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("关键超参数（安全分位数水平与历史滑动窗口）全周期（334 天）灵敏度与权衡分析", y=1.03, fontsize=11.5, fontweight="bold")
    return save_fig(fig, "fig5_sensitivity_analysis")


# ==============================================================================
# System Architecture Schematic (Vector Matplotlib Fallback when drawio MCP absent)
# ==============================================================================
def plot_system_architecture() -> List[Path]:
    fig, ax = plt.subplots(figsize=(13.5, 7.2), constrained_layout=True)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F8FAFC", ec=C_BLUE, title_col=C_BLUE, lw=1.6):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=9.6, fontweight="bold", color=title_col, zorder=3)
        if body:
            ax.text(x + w / 2, y + (h - 2.6) / 2, body, ha="center", va="center", fontsize=8.1, color=C_DARK, linespacing=1.32, zorder=3)

    def draw_arrow(p0, p1, label="", col=C_DARK, rad=0.0, ls="-", lpos=(0.0, 0.0)):
        arr = FancyArrowPatch(
            p0, p1, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color=col, linewidth=1.6, linestyle=ls, zorder=4,
        )
        ax.add_patch(arr)
        if label:
            mx = 0.5 * (p0[0] + p1[0]) + lpos[0]
            my = 0.5 * (p0[1] + p1[1]) + lpos[1]
            ax.text(
                mx, my, label, ha="center", va="center", fontsize=8.0, color=col,
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="white",
                    edgecolor="#E2E8F0",
                    linewidth=0.6,
                    alpha=0.98,
                ),
                zorder=6,
            )

    # Background Zone Banners
    z_phys = FancyBboxPatch((2, 34), 96, 25.5, boxstyle="round,pad=0.4,rounding_size=1.5",
                            facecolor="#F0F9FF", edgecolor="#BAE6FD", linewidth=1.2, zorder=0)
    z_ctrl = FancyBboxPatch((2, 2.5), 96, 26.5, boxstyle="round,pad=0.4,rounding_size=1.5",
                            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=0)
    ax.add_patch(z_phys)
    ax.add_patch(z_ctrl)
    ax.text(4, 58.0, "物理能量流与硬约束层（10 分钟步长 Δt = 1/6 h，单向购电与功率平衡）", fontsize=10.0, fontweight="bold", color="#0369A1")
    ax.text(4, 27.3, "严格因果信息流与多阶段滚动优化决策层（严禁未来信息泄露：仅使用 s < d 历史与 τ < 6h 已观测实绩）", fontsize=10.0, fontweight="bold", color=C_DARK)

    # Physical Layer Nodes
    draw_box(5, 38, 20, 16, "外部电网（外网）",
             "• 计划购电 $p_t \\geq 0$（不可倒卖）\n• 调整购电 $q_t$（50%违约 / 1.5×超额）\n• 5×紧急购电 $\\mathrm{emg}_t$ 兜底\n• 固定分时(附件1) / 波动(附件4)",
             fc="white", ec=C_BLUE, title_col=C_BLUE)
    draw_box(39, 44.5, 22, 10, "微网交流母线（物理平衡节点）",
             "$q_t + G_t + u_{d,t} + \\mathrm{emg}_t - u_{c,t} - \\mathrm{curt}_t = D_t$\n过剩弃电 $\\mathrm{curt}_t \\geq 0$",
             fc="#EFF6FF", ec=C_DARK, title_col=C_DARK, lw=2.0)
    draw_box(75, 45.5, 20, 9.5, "小区用能负载 $D_t$",
             "• 附件 1 静态日负载\n• 附件 2 全年 365 天实测负载\n• 工作日/双休日强周期性",
             fc="white", ec=C_DARK, title_col=C_DARK)
    draw_box(39, 35.2, 22, 7.2, "分布式光伏电源 $G_t$",
             "附件 2 实发功率 · 附件 3 整点预报",
             fc="#FFFBEB", ec=C_AMBER, title_col="#B45309")
    draw_box(75, 35.2, 20, 8.2, "储能设备（BESS）",
             "12000 kWh · SOC∈[1200,10800]\nPmax=5000 kW · 效率 η=90%",
             fc="#ECFDF5", ec=C_GREEN, title_col=C_GREEN)

    draw_arrow((25.5, 48.5), (38.5, 48.5), "$p_t, q_t, \\mathrm{emg}_t$", col=C_BLUE, lpos=(0.0, 0.0))
    draw_arrow((61.5, 49.5), (74.5, 49.5), "满足负载 $D_t$", col=C_DARK, lpos=(0.0, 0.0))
    draw_arrow((50, 42.8), (50, 44.1), "", col=C_AMBER)
    draw_arrow((61.5, 46.0), (74.5, 40.5), "$u_{c,t}$ (×0.9)", col=C_GREEN, rad=-0.14, lpos=(0.2, 0.9))
    draw_arrow((74.5, 38.2), (61.5, 44.5), "$u_{d,t}$ (/0.9)", col=C_GREEN, rad=-0.14, lpos=(-0.3, -1.0))

    # Control Layer Nodes
    draw_box(5, 5, 22, 19.5, "1. 严格因果特征与残差池",
             "• 负载：指数衰减同星期回归+短时反馈\n• 光伏：历史先验 + Att3 MSE 最优收缩 θ\n• 电价：日基准 + Ridge 净负载斜率 + AR(1)\n• 联合残差窗 $W=28$ 天（严格 $s<d$）",
             fc="white", ec=C_PURPLE, title_col="#86198F")
    draw_box(32, 5, 20, 19.5, "2. 异方差分位数安全裕度 (v2)",
             "• 峰/平/谷分时临界分位数映射\n  P2: (0.93, 0.87, 0.74) + 日照防弃电门控\n  P3: (0.80, 0.75, 0.68) / 0.77–0.85\n• 17:30 晚峰前动态 SOC 保底与价敏蓄能",
             fc="white", ec=C_AMBER, title_col="#B45309")
    draw_box(57, 5, 20, 19.5, "3. 多阶段滚动 LP / MPC",
             "• 00:00 日前计划 $p_t$（含次日 12h 尾段）\n• 06/12/18 时滚动调整 $q_t$（HiGHS 38ms）\n• 问题 3/4-3 分段违约/超额精确线性化",
             fc="#EFF6FF", ec=C_BLUE, title_col=C_BLUE, lw=1.8)
    draw_box(81, 5, 15, 19.5, "4. 实时闭环结算",
             "• 10 分钟逐步物理仿真\n• 越限/缺口触发 5× 紧急\n• SOC $E_{\\mathrm{end}}$ 无缝\n  滚动至下一周期",
             fc="#FFF7ED", ec=C_ORANGE, title_col=C_ORANGE)

    draw_arrow((27.5, 14.5), (31.5, 14.5), "", col=C_DARK)
    draw_arrow((52.5, 14.5), (56.5, 14.5), "$D_{\\mathrm{eff}}, \\hat{G}, \\hat{c}$", col=C_DARK, lpos=(0.0, 2.2))
    draw_arrow((77.5, 14.5), (80.5, 14.5), "$q_t$", col=C_BLUE, lpos=(0.0, 2.0))
    draw_arrow((88.5, 25.0), (86.5, 34.8), "更新 $E_{t+1}$", col=C_ORANGE, ls="--", lpos=(0.0, 0.0))
    draw_arrow((63, 25.0), (15, 37.5), "下发外网购电指令", col=C_BLUE, ls="--", rad=0.06, lpos=(0.0, 0.0))

    ax.set_title("非孤岛式微网物理能量流与多阶段严格因果滚动调控系统架构图", fontsize=12.5, fontweight="bold", pad=8)
    return save_fig(fig, "system_architecture")


# ==============================================================================
# Figure 6 (New #7): Attachment-3 Multi-Epoch PV Error Decay & Residual Boxplot
# ==============================================================================
def plot_fig6_forecast_error_decay() -> List[Path]:
    pv_df = pd.read_csv(DATA_DIR / "att24_pv_kw.csv", index_col="date")
    fc_df = pd.read_csv(DATA_DIR / "att3_pv_forecast_10min_kw.csv")
    eval_dates = list(pv_df.index)[31:]
    pv_eval = pv_df.loc[eval_dates].to_numpy(dtype=float)  # (334, 144) in kW

    step_cols = [f"step_{i:03d}" for i in range(1, 145)]
    fc_aligned: Dict[int, np.ndarray] = {}
    for h in (0, 6, 12, 18):
        sub = fc_df[fc_df["issue_hour"] == h].set_index("date").loc[eval_dates]
        raw_fc = sub[step_cols].to_numpy(dtype=float)
        arr = np.full((len(eval_dates), 144), np.nan)
        n_rem = 144 - 6 * h
        arr[:, 6 * h :] = raw_fc[:, :n_rem]
        fc_aligned[h] = arr

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    # --- Panel (a): Target Window RMSE & MAE Step-Decay Grouped Bars ---
    win_defs = [
        ("早间爬坡\n06:10–12:00", 36, 72, [0, 6]),
        ("午后主力\n12:10–18:00", 72, 108, [0, 6, 12]),
        ("黄昏日落\n18:10–20:00", 108, 120, [0, 6, 12, 18]),
    ]
    epoch_colors = {0: C_BLUE, 6: C_SKY, 12: C_GREEN, 18: C_ORANGE}
    epoch_labels = {0: "00:00 发布", 6: "06:00 发布", 12: "12:00 发布", 18: "18:00 发布"}

    # Place bars sequentially with clear group spacing
    group_centers: List[float] = []
    cur_x = 0.0
    bw = 0.34
    plotted_epochs = set()

    for w_name, s0, s1, hs in win_defs:
        xs_grp = []
        rmses_grp = []
        for idx_h, h in enumerate(hs):
            x_pos = cur_x + idx_h * 0.92
            xs_grp.append(x_pos)
            err = fc_aligned[h][:, s0:s1] - pv_eval[:, s0:s1]
            rmse_val = float(np.sqrt(np.nanmean(err ** 2)))
            mae_val = float(np.nanmean(np.abs(err)))
            rmses_grp.append(rmse_val)

            lbl_r = f"{epoch_labels[h]} RMSE" if h not in plotted_epochs else None
            lbl_m = "MAE（浅色右柱）" if not plotted_epochs else None
            plotted_epochs.add(h)

            ax1.bar(
                x_pos - bw / 2, rmse_val, width=bw,
                color=epoch_colors[h], edgecolor=C_DARK, linewidth=0.6, alpha=0.92,
                label=lbl_r,
            )
            ax1.bar(
                x_pos + bw / 2, mae_val, width=bw,
                color=epoch_colors[h], edgecolor=C_DARK, linewidth=0.6, alpha=0.40,
                hatch="//", label=lbl_m,
            )
            ax1.text(x_pos - bw / 2, rmse_val + 8, f"{rmse_val:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)
            ax1.text(x_pos + bw / 2, mae_val + 8, f"{mae_val:.0f}", ha="center", va="bottom", fontsize=7.3, color=C_GRAY)

        if len(rmses_grp) >= 2 and rmses_grp[0] > 100.0:
            drop_pct = 100.0 * (1.0 - rmses_grp[-1] / rmses_grp[0])
            ax1.annotate(
                f"RMSE -{drop_pct:.1f}%",
                xy=(xs_grp[-1], rmses_grp[-1] + 55),
                xytext=(0.5 * (xs_grp[0] + xs_grp[-1]), max(rmses_grp) + 92),
                ha="center", fontsize=8.0, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1, connectionstyle="arc3,rad=-0.15"),
            )
        group_centers.append(float(np.mean(xs_grp)))
        cur_x = xs_grp[-1] + 1.55

    ax1.set_xticks(group_centers)
    ax1.set_xticklabels([w[0] for w in win_defs], fontsize=9.0)
    ax1.set_ylim(0, 760)
    ax1.set_ylabel("光伏功率预报误差 (kW)")
    ax1.set_title("(a) 评估期各关键白昼窗口 RMSE / MAE 随预报更新的阶梯衰减")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (b): Remaining-Horizon Daytime Residual Boxplots (Actual - Forecast) ---
    res_groups: List[np.ndarray] = []
    box_labels: List[str] = []
    box_cols: List[str] = []
    for h in (0, 6, 12, 18):
        s0 = 6 * h
        act_rem = pv_eval[:, s0:]
        fc_rem = fc_aligned[h][:, s0:]
        # Daytime active PV mask to exclude trivial night-zero pairs
        day_mask = (act_rem > 1.0) | (fc_rem > 1.0)
        signed_res = act_rem[day_mask] - fc_rem[day_mask]
        res_groups.append(signed_res)
        iqr_val = float(np.quantile(signed_res, 0.75) - np.quantile(signed_res, 0.25))
        box_labels.append(f"{h:02d}:00 发布\n(n={signed_res.size:,})\nIQR={iqr_val:.0f} kW")
        box_cols.append(epoch_colors[h])

    bp = ax2.boxplot(
        res_groups,
        positions=np.arange(1, 5),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops=dict(color=C_DARK, linewidth=2.0),
        whiskerprops=dict(color=C_GRAY, linewidth=1.2, ls="--"),
        capprops=dict(color=C_GRAY, linewidth=1.2),
    )
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.68)
        patch.set_edgecolor(C_DARK)
        patch.set_linewidth(1.0)

    ax2.axhline(0.0, color=C_DARK, ls=":", lw=1.2, label="无偏零残差线")
    for idx_b, r_arr in enumerate(res_groups, start=1):
        p05, p95 = np.quantile(r_arr, [0.05, 0.95])
        ax2.text(idx_b, p95 + 45, f"95%:{p95:+.0f}", ha="center", va="bottom", fontsize=7.4, color=C_DARK)
        ax2.text(idx_b, p05 - 55, f"5%:{p05:+.0f}", ha="center", va="top", fontsize=7.4, color="#991B1B")

    ax2.set_xticks(np.arange(1, 5))
    ax2.set_xticklabels(box_labels, fontsize=8.3)
    ax2.set_ylim(-1450, 1450)
    ax2.set_ylabel("白昼残差 $G_t - \\hat{G}_t^{(h)}$ (kW，须线为 5%–95% 分位)")
    ax2.set_title("(b) 日内剩余窗口白昼光伏预报残差分布收敛箱线图（负值代表实际阴云欠发）")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("附件 3 多时刻光伏预报日内误差阶梯塌缩与残差尾部收敛特征（2025.2.1–12.31，334 天）", y=1.03, fontsize=11.5, fontweight="bold")
    return save_fig(fig, "fig6_forecast_error_decay")


# ==============================================================================
# Figure 7 (New #8): 334-Day Cumulative Cost & Emergency Energy Evolution
# ==============================================================================
def plot_fig7_cumulative_cost_evolution(metrics: Dict[str, object]) -> List[Path]:
    pv_df = pd.read_csv(DATA_DIR / "att24_pv_kw.csv", index_col="date")
    eval_dates = pd.to_datetime(list(pv_df.index)[31:])

    p2 = np.load(TRAJ_DIR / "problem2_p2a.npz")
    p3 = np.load(TRAJ_DIR / "problem3_p3a.npz")
    p42 = np.load(TRAJ_DIR / "problem4_p42a.npz")
    p43 = np.load(TRAJ_DIR / "problem4_p43a.npz")

    series_specs = [
        ("问题 2（固定·日前 P2）", p2, C_BLUE, "--", 1.9),
        ("问题 3（固定·滚动 P3）", p3, C_GREEN, "-", 2.2),
        ("问题 4-2（波动·日前 P4-2）", p42, C_ORANGE, "--", 1.9),
        ("问题 4-3（波动·滚动 P4-3）", p43, C_PURPLE, "-", 2.2),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), sharex=True, constrained_layout=True)

    month_ticks = pd.to_datetime([f"2025-{m:02d}-01" for m in range(2, 13)])
    month_lbls = [f"{m}月" for m in range(2, 13)]

    # End-of-year label vertical offset nudges to prevent collisions
    y_end_costs: List[Tuple[float, str, str]] = []
    y_end_emgs: List[Tuple[float, str, str]] = []

    for label, npz_obj, col, ls, lw in series_specs:
        cum_cost_wan = np.cumsum(npz_obj["actual_total_cost_day"]) / 1e4
        cum_emg_mwh = np.cumsum(np.sum(npz_obj["emg"], axis=1)) / 1e3

        ax1.plot(eval_dates, cum_cost_wan, color=col, ls=ls, lw=lw, label=label)
        ax2.plot(eval_dates, cum_emg_mwh, color=col, ls=ls, lw=lw, label=label)

        y_end_costs.append((float(cum_cost_wan[-1]), col, f"{cum_cost_wan[-1]:,.1f} 万"))
        y_end_emgs.append((float(cum_emg_mwh[-1]), col, f"{cum_emg_mwh[-1]:.1f} MWh"))

    # Separate close endpoint labels cleanly
    x_end = eval_dates[-1] + pd.Timedelta(days=3)
    for ax_cur, items, min_gap in [(ax1, y_end_costs, 72.0), (ax2, y_end_emgs, 22.0)]:
        sorted_items = sorted(items, key=lambda t: t[0])
        placed_y: List[float] = []
        for val, col, txt in sorted_items:
            y_pos = val
            if placed_y and (y_pos - placed_y[-1]) < min_gap:
                y_pos = placed_y[-1] + min_gap
            placed_y.append(y_pos)
            ax_cur.text(x_end, y_pos, txt, va="center", ha="left", fontsize=8.8, fontweight="bold", color=col)

    # Savings callout badges
    c2_tot = float(metrics["problem2"]["eval_summary"]["actual_total_cost_yuan"])
    c3_tot = float(metrics["problem3"]["eval_summary"]["actual_total_cost_yuan"])
    c42_tot = float(metrics["problem4"]["p4_2"]["eval_summary"]["actual_total_cost_yuan"])
    c43_tot = float(metrics["problem4"]["p4_3"]["eval_summary"]["actual_total_cost_yuan"])
    ax1.text(
        0.03, 0.70,
        f"滚动 MPC 全年净省：\n"
        f"• 固定电价 P2→P3：-{(c2_tot - c3_tot)/1e4:.2f} 万元 (-{100*(c2_tot-c3_tot)/c2_tot:.2f}%)\n"
        f"• 波动电价 P4-2→P4-3：-{(c42_tot - c43_tot)/1e4:.2f} 万元 (-{100*(c42_tot-c43_tot)/c42_tot:.2f}%)",
        transform=ax1.transAxes, va="top", ha="left", fontsize=8.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )

    e2_kwh = float(metrics["problem2"]["eval_summary"]["emergency_kwh"])
    e3_kwh = float(metrics["problem3"]["eval_summary"]["emergency_kwh"])
    e42_kwh = float(metrics["problem4"]["p4_2"]["eval_summary"]["emergency_kwh"])
    e43_kwh = float(metrics["problem4"]["p4_3"]["eval_summary"]["emergency_kwh"])
    ax2.text(
        0.03, 0.70,
        f"5 倍紧急购电量降幅：\n"
        f"• 固定电价 P2→P3：-{100*(e2_kwh-e3_kwh)/e2_kwh:.1f}%\n"
        f"• 波动电价 P4-2→P4-3：-{100*(e42_kwh-e43_kwh)/e42_kwh:.1f}%",
        transform=ax2.transAxes, va="top", ha="left", fontsize=8.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor="#FED7AA", alpha=0.95),
    )

    x_max = eval_dates[-1] + pd.Timedelta(days=52)
    for ax_cur in (ax1, ax2):
        ax_cur.set_xlim(eval_dates[0], x_max)
        ax_cur.set_xticks(month_ticks)
        ax_cur.set_xticklabels(month_lbls, fontsize=9.0)
        ax_cur.set_xlabel("评估日期（2025 年 2 月–12 月）")

    ax1.set_ylim(0, max(c42_tot, c2_tot) / 1e4 * 1.15)
    ax1.set_ylabel("累积实际总购电费用 (万元)")
    ax1.set_title("(a) 334 天评估期四大策略累积实际运行成本演化轨迹")
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax2.set_ylim(0, max(e2_kwh, e42_kwh) / 1e3 * 1.18)
    ax2.set_ylabel("累积 5 倍紧急购电量 (MWh)")
    ax2.set_title("(b) 334 天评估期四大策略累积紧急购电量演化对比")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("全周期（2025.2.1–12.31）四大策略累积购电费用与高倍率紧急购电演化轨迹对比（路线 A v2）", y=1.055, fontsize=12.0, fontweight="bold")
    return save_fig(fig, "fig7_cumulative_cost_evolution")


# ==============================================================================
# Figure 8 (New #9): 334-Day Month x 24-Hour Emergency Purchase Heatmap (P2 vs P3)
# ==============================================================================
def plot_fig8_emergency_heatmap() -> List[Path]:
    pv_df = pd.read_csv(DATA_DIR / "att24_pv_kw.csv", index_col="date")
    eval_dts = pd.to_datetime(list(pv_df.index)[31:])
    months = eval_dts.month.to_numpy()  # 2..12

    p2_emg = np.load(TRAJ_DIR / "problem2_p2a.npz")["emg"]  # (334, 144) kWh
    p3_emg = np.load(TRAJ_DIR / "problem3_p3a.npz")["emg"]  # (334, 144) kWh

    # Aggregate into (11 months [Feb..Dec] x 24 hours) daily-mean emergency kWh per hour
    def _build_month_hour_mat(emg_mat: np.ndarray) -> np.ndarray:
        hourly = emg_mat.reshape(emg_mat.shape[0], 24, 6).sum(axis=2)  # (334, 24)
        out = np.zeros((11, 24), dtype=float)
        for idx_m, m_val in enumerate(range(2, 13)):
            mask = months == m_val
            out[idx_m] = np.mean(hourly[mask], axis=0)
        return out

    mat_p2 = _build_month_hour_mat(p2_emg)
    mat_p3 = _build_month_hour_mat(p3_emg)
    vmax = float(max(np.max(mat_p2), np.max(mat_p3)))

    # Evening peak 18:00-21:00 statistics (hours 18, 19, 20 -> slots 108..125)
    p2_eve_kwh = float(np.sum(p2_emg[:, 108:126]))
    p3_eve_kwh = float(np.sum(p3_emg[:, 108:126]))
    eve_drop_pct = 100.0 * (p2_eve_kwh - p3_eve_kwh) / p2_eve_kwh

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5), sharey=True, constrained_layout=True)

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#F8FAFC")

    m_labels = [f"{m}月" for m in range(2, 13)]
    h_ticks = [0, 3, 6, 9, 12, 15, 18, 21, 23]

    for ax_cur, mat, title_str, tag_txt in [
        (ax1, mat_p2, "(a) 问题 2（日前计划 P2-A）：晚高峰高额紧急缺电聚集", f"晚高峰 18:00–21:00\n合计 {p2_eve_kwh/1e3:.1f} MWh"),
        (ax2, mat_p3, f"(b) 问题 3（四时刻滚动 MPC P3-A）：晚高峰缺电锐减 {eve_drop_pct:.1f}%", f"晚高峰 18:00–21:00\n降至 {p3_eve_kwh/1e3:.1f} MWh"),
    ]:
        masked = np.ma.masked_where(mat < 1e-3, mat)
        im = ax_cur.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest")

        # Highlight 18:00-21:00 evening peak window (hours 18, 19, 20 -> x in [17.5, 20.5])
        rect = mpatches.Rectangle(
            (17.5, -0.5), 3.0, 11.0,
            fill=False, edgecolor="#1D4ED8", linewidth=2.0, linestyle="--", zorder=5,
        )
        ax_cur.add_patch(rect)
        ax_cur.text(
            19.0, 0.3, tag_txt,
            ha="center", va="top", fontsize=7.6, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#93C5FD", alpha=0.92),
            zorder=6,
        )

        # Annotate top hotspots inside cells with readable contrast
        for r in range(11):
            for c in range(24):
                v = mat[r, c]
                if v >= vmax * 0.42:
                    tcol = "white" if v >= vmax * 0.62 else C_DARK
                    ax_cur.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=6.6, color=tcol, fontweight="bold")

        ax_cur.set_xticks(h_ticks)
        ax_cur.set_xticklabels([f"{h:02d}h" for h in h_ticks], fontsize=8.2)
        ax_cur.set_yticks(np.arange(11))
        ax_cur.set_yticklabels(m_labels, fontsize=8.5)
        ax_cur.set_xlabel("日内整点小时时段")
        ax_cur.set_title(title_str)
        ax_cur.grid(False)

    ax1.set_ylabel("评估月份 (2025 年 2 月–12 月)")
    cbar = fig.colorbar(im, ax=[ax1, ax2], shrink=0.92, pad=0.02)
    cbar.set_label("日均小时紧急购电量 (kWh/天·h，灰白格表示零紧急购电)", fontsize=9.0)

    fig.suptitle("334 天评估期“月份 × 24 小时”紧急购电时空分布对比（P2 日前 vs P3 四时刻滚动 MPC）", y=1.03, fontsize=11.5, fontweight="bold")
    return save_fig(fig, "fig8_emergency_heatmap")


def _load_or_build_v1_dec21_cache() -> Dict[str, np.ndarray]:
    """
    Loads cached v1 2025-12-21 trajectories for P3 & P4-3, or computes them once
    via microgrid_core.run_full_year_route_a(..., strategy_version='v1') without
    modifying any primary result files or metrics.json.
    """
    cache_path = TRAJ_DIR / "v1_dec21_comparison.npz"
    if cache_path.exists():
        return dict(np.load(cache_path))

    import microgrid_core as mc

    data = mc.load_full_year_data()
    sl = slice(mc.EVAL_START_IDX, len(data["date_strs"]))
    eval_dates = data["date_strs"][sl]
    idx_1221 = eval_dates.index("2025-12-21")

    res_p3_v1 = mc.run_full_year_route_a(
        data, use_att3=True, fluctuating_price=False, adj_hours=(6, 12, 18), strategy_version="v1"
    )
    res_p43_v1 = mc.run_full_year_route_a(
        data, use_att3=True, fluctuating_price=True, adj_hours=(6, 12, 18), strategy_version="v1"
    )

    payload = {
        "p3_v1_E_start": np.array([res_p3_v1["E_start"][sl][idx_1221]], dtype=float),
        "p3_v1_E_slots": res_p3_v1["E_slots"][sl][idx_1221],
        "p3_v1_emg": res_p3_v1["emg"][sl][idx_1221],
        "p3_v1_cost": np.array([res_p3_v1["actual_total_cost_day"][sl][idx_1221]], dtype=float),
        "p43_v1_E_start": np.array([res_p43_v1["E_start"][sl][idx_1221]], dtype=float),
        "p43_v1_E_slots": res_p43_v1["E_slots"][sl][idx_1221],
        "p43_v1_emg": res_p43_v1["emg"][sl][idx_1221],
        "p43_v1_cost": np.array([res_p43_v1["actual_total_cost_day"][sl][idx_1221]], dtype=float),
    }
    np.savez(cache_path, **payload)
    return payload


def plot_fig12_v1_v2_comparison() -> List[Path]:
    """
    Figure 12: Extreme High-Load Day (2025.12.21) v1 vs v2 Storage SOC Trajectory
    & Evening/Morning Peak Emergency Purchase Comparison.
    """
    v1_cache = _load_or_build_v1_dec21_cache()
    eval_dates = pd.date_range("2025-02-01", "2025-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    idx_1221 = eval_dates.index("2025-12-21")

    p3_v2 = np.load(TRAJ_DIR / "problem3_p3a.npz")
    p43_v2 = np.load(TRAJ_DIR / "problem4_p43a.npz")

    t_soc = np.arange(145) / 6.0  # 0.0 .. 24.0 h
    soc_p3_v1 = np.concatenate([v1_cache["p3_v1_E_start"], v1_cache["p3_v1_E_slots"]]) / 1e3
    soc_p3_v2 = np.concatenate([[p3_v2["E_start"][idx_1221]], p3_v2["E_slots"][idx_1221]]) / 1e3
    soc_p43_v1 = np.concatenate([v1_cache["p43_v1_E_start"], v1_cache["p43_v1_E_slots"]]) / 1e3
    soc_p43_v2 = np.concatenate([[p43_v2["E_start"][idx_1221]], p43_v2["E_slots"][idx_1221]]) / 1e3

    emg_p3_v1 = v1_cache["p3_v1_emg"]
    emg_p3_v2 = p3_v2["emg"][idx_1221]
    emg_p43_v1 = v1_cache["p43_v1_emg"]
    emg_p43_v2 = p43_v2["emg"][idx_1221]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), constrained_layout=True)

    # --- Panel (a): 24h SOC trajectory (v1 vs v2) with evening-peak zoom inset ---
    ax1.axvspan(18.0, 21.0, color="#FEF3C7", alpha=0.55, label="晚高峰窗口 (18:00–21:00)")
    ax1.axhline(1.2, color="#DC2626", lw=1.1, ls=":", label="SOC 下限 1.2 MWh")
    ax1.axhline(10.8, color=C_GREEN, lw=1.1, ls=":", label="SOC 上限 10.8 MWh")

    ax1.plot(t_soc, soc_p3_v1, color=C_SKY, lw=1.8, ls="--", label="P3 基线 v1")
    ax1.plot(t_soc, soc_p3_v2, color=C_BLUE, lw=2.3, ls="-", label="P3 正式版 v2（晚峰前保底）")
    ax1.plot(t_soc, soc_p43_v1, color=C_AMBER, lw=1.6, ls="-.", label="P4-3 基线 v1")
    ax1.plot(t_soc, soc_p43_v2, color=C_ORANGE, lw=2.0, ls="-", label="P4-3 正式版 v2（保底+价格感知）")

    ax1.set_xlim(0.0, 24.0)
    ax1.set_ylim(0.5, 12.6)
    ax1.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 24])
    ax1.set_xticklabels(["0:00", "3:00", "6:00", "9:00", "12:00", "15:00", "18:00", "21:00", "24:00"])
    ax1.set_xlabel("冬至高负荷日（2025.12.21）运行时刻")
    ax1.set_ylabel("储能电量 SOC (MWh)")
    ax1.set_title("(a) 2025.12.21 全天 10 min 储能 SOC 轨迹对比 (v1 vs v2)")
    ax1.legend(loc="lower left", fontsize=8.2, ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Clean white backdrop behind zoomed inset so main-panel curves/lines never cross inset ticks
    inset_bg = mpatches.FancyBboxPatch(
        (0.495, 0.435), 0.495, 0.545,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        transform=ax1.transAxes, facecolor="white", edgecolor="#CBD5E1",
        linewidth=0.9, alpha=0.96, zorder=6,
    )
    ax1.add_patch(inset_bg)

    # Zoomed inset for evening ramp (18:30 - 20:50) placed cleanly in upper-right space
    axins = ax1.inset_axes([0.56, 0.50, 0.41, 0.42], zorder=7)
    axins.axvspan(18.5, 20.85, color="#FEF3C7", alpha=0.45)
    axins.axhline(1.2, color="#DC2626", lw=1.0, ls=":")
    axins.plot(t_soc, soc_p3_v1, color=C_SKY, lw=1.9, ls="--", label="v1")
    axins.plot(t_soc, soc_p3_v2, color=C_BLUE, lw=2.3, ls="-", label="v2 (P3/P4-3 晚峰重合)")
    axins.set_xlim(18.5, 20.85)
    axins.set_ylim(1.0, 10.6)
    axins.set_xticks([18.5, 19.0, 19.5, 20.0, 20.5])
    axins.set_xticklabels(["18:30", "19:00", "19:30", "20:00", "20:30"], fontsize=8.0)
    axins.tick_params(axis="y", labelsize=8.0)
    axins.set_title("晚峰放大：v2 多留存 +183.5 kWh", fontsize=8.6, fontweight="bold", color=C_DARK, pad=4)
    axins.grid(True, alpha=0.25, ls="--")
    axins.annotate(
        "20:30 仍余 1.86 MWh\n(v1 仅 1.68 MWh)",
        xy=(20.5, soc_p3_v2[123]), xytext=(18.56, 3.0),
        fontsize=8.0, color=C_BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )

    # --- Panel (b): Active emergency-purchase slots on 2025.12.21 (P3 v1 vs v2) ---
    # Select all slots with any non-zero emergency purchase on 2025.12.21 in P3
    active_slots = [i for i in range(144) if (emg_p3_v1[i] > 1e-2 or emg_p3_v2[i] > 1e-2)]
    slot_labels = [f"{((i + 1) * 10) // 60:02d}:{((i + 1) * 10) % 60:02d}" for i in active_slots]
    v1_vals = np.array([emg_p3_v1[i] for i in active_slots])
    v2_vals = np.array([emg_p3_v2[i] for i in active_slots])

    x = np.arange(len(active_slots))
    w = 0.38
    # Split boundary between morning (slot < 108) and evening (slot >= 108)
    n_morn = sum(1 for i in active_slots if i < 108)

    ax2.axvspan(n_morn - 0.5, len(active_slots) - 0.5, color="#FEF3C7", alpha=0.55, zorder=0)
    ax2.axvline(n_morn - 0.5, color=C_GRAY, lw=1.2, ls="--", zorder=2)

    ax2.bar(x - w / 2, v1_vals, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.6, alpha=0.88, label="v1 基线紧急购电量", zorder=3)
    ax2.bar(x + w / 2, v2_vals, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, alpha=0.92, label="v2 正式版紧急购电量", zorder=3)

    # Annotate key peak reductions (10:00 morning peak & 20:40 evening peak) cleanly below header band
    for idx_pos, slot_idx in enumerate(active_slots):
        if slot_idx == 59:  # 10:00
            drop_pct = 100.0 * (v1_vals[idx_pos] - v2_vals[idx_pos]) / v1_vals[idx_pos]
            ax2.annotate(
                f"10:00 削峰\n{v1_vals[idx_pos]:.0f}→{v2_vals[idx_pos]:.0f}\n(-{drop_pct:.0f}%)",
                xy=(x[idx_pos] + w / 2, v2_vals[idx_pos]),
                xytext=(x[idx_pos] - 1.55, 285.0),
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0, connectionstyle="arc3,rad=-0.15"),
            )
        elif slot_idx == 123:  # 20:40
            drop_pct = 100.0 * (v1_vals[idx_pos] - v2_vals[idx_pos]) / v1_vals[idx_pos]
            ax2.annotate(
                f"20:40 削峰\n{v1_vals[idx_pos]:.0f}→{v2_vals[idx_pos]:.0f} (-{drop_pct:.0f}%)",
                xy=(x[idx_pos] + w / 2, v2_vals[idx_pos]),
                xytext=(x[idx_pos] + 0.9, 320.0),
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF3C7", edgecolor="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
            )

    ax2.text(n_morn / 2 - 0.5, 425, "早高峰缺电时段", ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_DARK)
    ax2.text((n_morn + len(active_slots) - 1) / 2, 425, "晚高峰缺电时段\n(P3/P4-3 晚峰同构)", ha="center", va="top", fontsize=8.6, fontweight="bold", color="#92400E")

    p3_day_drop = 100.0 * (emg_p3_v1.sum() - emg_p3_v2.sum()) / emg_p3_v1.sum()
    p43_day_drop = 100.0 * (emg_p43_v1.sum() - emg_p43_v2.sum()) / emg_p43_v1.sum()
    p3_save_yuan = float(v1_cache["p3_v1_cost"][0] - p3_v2["actual_total_cost_day"][idx_1221])
    p43_save_yuan = float(v1_cache["p43_v1_cost"][0] - p43_v2["actual_total_cost_day"][idx_1221])
    summary_txt = (
        f"2025.12.21 全日紧急购电削减：\n"
        f"• P3：{emg_p3_v1.sum():.1f} → {emg_p3_v2.sum():.1f} kWh（-{p3_day_drop:.1f}%，省 {p3_save_yuan:,.0f} 元）\n"
        f"• P4-3：{emg_p43_v1.sum():.1f} → {emg_p43_v2.sum():.1f} kWh（-{p43_day_drop:.1f}%，省 {p43_save_yuan:,.0f} 元）"
    )
    ax2.text(
        0.02, 0.97, summary_txt,
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#94A3B8", alpha=0.96),
        zorder=6,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(slot_labels, rotation=32, ha="right", fontsize=8.5)
    ax2.set_ylim(0.0, 545.0)
    ax2.set_xlabel("2025.12.21 触发紧急购电的 10 min 时段")
    ax2.set_ylabel("单时段 5 倍紧急购电量 (kWh)")
    ax2.set_title("(b) 2025.12.21 早/晚峰逐时段紧急购电量削减对比 (v1 vs v2)")
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("策略迭代验证：冬至典型高负荷日（2025.12.21）v1 基线与 v2 正式版 SOC 轨迹及缺电削减对比", y=1.055, fontsize=12.0, fontweight="bold")
    return save_fig(fig, "fig12_v1_v2_comparison")


def main() -> None:
    setup_style()
    with open(RESULTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    generated: List[Path] = []
    generated.extend(plot_fig1_seasonal_balance(metrics))
    generated.extend(plot_fig2_soc_dual_cycle())
    generated.extend(plot_fig3_algorithm_comparison(metrics))
    generated.extend(plot_fig4_epoch_ablation(metrics))
    generated.extend(plot_fig5_sensitivity())
    generated.extend(plot_fig6_forecast_error_decay())
    generated.extend(plot_fig7_cumulative_cost_evolution(metrics))
    generated.extend(plot_fig8_emergency_heatmap())
    generated.extend(plot_fig12_v1_v2_comparison())
    generated.extend(plot_system_architecture())

    print(f"[plot_figures] Generated {len(generated)} files in {FIG_DIR}:")
    for p in sorted(generated):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
