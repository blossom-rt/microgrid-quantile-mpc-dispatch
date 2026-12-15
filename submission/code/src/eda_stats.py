"""Reproducible data-mechanism statistics for the paper (Section 1 and Section 3.4).

Reads only data_processed/*.csv and data_processed/trajectories/*.npz,
writes results/eda_stats.json and paper/eda_metrics.tex (LaTeX macros).
Every statistic is a causal, descriptive diagnostic: lag-7 means "same weekday last week".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_processed"
OUT_JSON = ROOT / "results" / "eda_stats.json"
OUT_TEX = ROOT / "paper" / "eda_metrics.tex"

N_JAN = 31
DT = 1.0 / 6.0


def _read_day_matrix(name: str) -> np.ndarray:
    df = pd.read_csv(DATA / name)
    return df.iloc[:, 1:].to_numpy(dtype=float)


def _lag_stats(x: np.ndarray, d0: int, d1: int) -> Dict[str, float]:
    """Lag-1 vs lag-7 persistence on days [d0, d1) (all inputs strictly earlier days)."""
    y = x[d0:d1]
    l7 = x[d0 - 7:d1 - 7]
    l1 = x[d0 - 1:d1 - 1]
    sst = float(np.sum((y - y.mean()) ** 2))
    out = {}
    for tag, p in (("lag1", l1), ("lag7", l7)):
        err = y - p
        out[f"{tag}_mae"] = float(np.mean(np.abs(err)))
        out[f"{tag}_rmse"] = float(np.sqrt(np.mean(err ** 2)))
        out[f"{tag}_r2"] = float(1.0 - np.sum(err ** 2) / sst)
        out[f"{tag}_mape_pct"] = float(100.0 * np.mean(np.abs(err) / np.maximum(np.abs(y), 1e-9)))
    return out


def _att3_matrix(issue_hour: int) -> np.ndarray:
    f = pd.read_csv(DATA / "att3_pv_forecast_10min_kw.csv")
    sub = f[f["issue_hour"] == issue_hour].sort_values("date")
    return sub.iloc[:, 2:].to_numpy(dtype=float)  # (365, 144) steps


def _aligned_forecast(fc: np.ndarray, h: int) -> np.ndarray:
    """Place step k of issue hour h at day-slot 6h + k - 1 (NaN outside the same day)."""
    out = np.full((fc.shape[0], 144), np.nan)
    n = 144 - 6 * h
    out[:, 6 * h:] = fc[:, :n]
    return out


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def main() -> None:
    load = _read_day_matrix("att24_load_kw.csv")
    price = _read_day_matrix("att24_price.csv")
    pv = _read_day_matrix("att24_pv_kw.csv")
    att1 = pd.read_csv(DATA / "att1_clean.csv")
    stats: Dict[str, object] = {}

    # ---- 1. Lag-7 periodicity (load and real-time price) ----
    stats["load_jan"] = _lag_stats(load, 7 + 1, N_JAN)  # 1.8-1.31 (24 days)
    stats["price_jan"] = _lag_stats(price, 7 + 1, N_JAN)
    stats["load_eval"] = _lag_stats(load, N_JAN, 365)
    stats["price_eval"] = _lag_stats(price, N_JAN, 365)
    # fix: Jan window is days index 7..30 (1.8-1.31)
    stats["load_jan"] = _lag_stats(load, 7, N_JAN)
    stats["price_jan"] = _lag_stats(price, 7, N_JAN)

    wk = pd.to_datetime(pd.read_csv(DATA / "att24_load_kw.csv")["date"]).dt.day_of_week.to_numpy() >= 5
    day_tot = load.sum(axis=1) * DT
    jan = slice(0, N_JAN)
    stats["weekday_weekend_load_jan_ratio_pct"] = float(
        100.0 * (day_tot[jan][~wk[jan]].mean() / day_tot[jan][wk[jan]].mean() - 1.0)
    )

    # ---- 2. Net-load vs price anomaly coupling (remove lag-7 cycle) ----
    net = load - pv
    def _corr(d0: int, d1: int) -> float:
        a = (net[d0:d1] - net[d0 - 7:d1 - 7]).ravel()
        b = (price[d0:d1] - price[d0 - 7:d1 - 7]).ravel()
        return float(np.corrcoef(a, b)[0, 1])
    def _corr_daily(d0: int, d1: int) -> float:
        a = (net[d0:d1] - net[d0 - 7:d1 - 7]).mean(axis=1)
        b = (price[d0:d1] - price[d0 - 7:d1 - 7]).mean(axis=1)
        return float(np.corrcoef(a, b)[0, 1])
    stats["netload_price_corr_jan"] = _corr(7, N_JAN)
    stats["netload_price_corr_eval"] = _corr(N_JAN, 365)
    stats["netload_price_daily_corr_jan"] = _corr_daily(7, N_JAN)
    stats["netload_price_daily_corr_eval"] = _corr_daily(N_JAN, 365)

    # ---- 3. Attachment-3 multi-epoch error collapse ----
    fc = {h: _aligned_forecast(_att3_matrix(h), h) for h in (0, 6, 12, 18)}
    windows = {"am": (36, 72), "pm": (72, 108), "dusk": (108, 120)}
    periods = {"jan": slice(0, N_JAN), "eval": slice(N_JAN, 365)}
    col = {}
    for pname, ps in periods.items():
        for wname, (s0, s1) in windows.items():
            for h in (0, 6, 12, 18):
                if s0 < 6 * h:  # forecast issued after the window opens -> not applicable
                    continue
                err_pred = fc[h][ps, s0:s1]
                act = pv[ps, s0:s1]
                col[f"rmse_{pname}_{wname}_h{h}"] = _rmse(err_pred, act)
                col[f"mae_{pname}_{wname}_h{h}"] = float(np.nanmean(np.abs(err_pred - act)))
    stats["att3"] = col

    def red(a: float, b: float) -> float:
        return float(100.0 * (1.0 - b / a))
    stats["att3_reduction_pct"] = {
        "am_jan_0to6": red(col["rmse_jan_am_h0"], col["rmse_jan_am_h6"]),
        "am_eval_0to6": red(col["rmse_eval_am_h0"], col["rmse_eval_am_h6"]),
        "pm_jan_0to12": red(col["rmse_jan_pm_h0"], col["rmse_jan_pm_h12"]),
        "pm_eval_0to12": red(col["rmse_eval_pm_h0"], col["rmse_eval_pm_h12"]),
    }
    # summer dusk: 12:00 vs 18:00 forecast of slots 18:10-20:00, May-Aug
    summer = np.zeros(365, dtype=bool)
    dts = pd.to_datetime(pd.read_csv(DATA / "att24_load_kw.csv")["date"])
    summer = dts.dt.month.isin([5, 6, 7, 8]).to_numpy()
    s0, s1 = windows["dusk"]
    stats["dusk_summer_mae_h12"] = float(np.nanmean(np.abs(fc[12][summer, s0:s1] - pv[summer, s0:s1])))
    stats["dusk_summer_mae_h18"] = float(np.nanmean(np.abs(fc[18][summer, s0:s1] - pv[summer, s0:s1])))

    # ---- 4. Seasonal PV drift ----
    pv_day = pv.sum(axis=1) * DT
    stats["pv_jan_mean_kwh"] = float(pv_day[:N_JAN].mean())
    stats["pv_summer_mean_kwh"] = float(pv_day[summer].mean())
    stats["pv_summer_over_jan_pct"] = float(100.0 * (pv_day[summer].mean() / pv_day[:N_JAN].mean() - 1.0))

    # ---- 5. Price shape (duck curve) ----
    labels = pd.read_csv(DATA / "att24_price.csv").columns[1:].tolist()
    mean_ev = price[N_JAN:].mean(axis=0)
    mid = slice(66, 78)  # 11:00-13:00 neighbourhood
    i_valley = 66 + int(np.argmin(mean_ev[mid]))
    i_peak = int(np.argmax(mean_ev))
    stats["price_valley_label"] = labels[i_valley]
    stats["price_valley_mean"] = float(mean_ev[i_valley])
    stats["price_peak_label"] = labels[i_peak]
    stats["price_peak_mean"] = float(mean_ev[i_peak])
    stats["price_eval_min"] = float(price[N_JAN:].min())
    stats["price_eval_max"] = float(price[N_JAN:].max())
    stats["price_fixed_min"] = float(att1["price"].min())
    stats["price_fixed_max"] = float(att1["price"].max())
    stats["emg_price_max"] = float(5.0 * price.max())

    # ---- 6. Adaptivity of storage schedule: fixed TOU (P3) vs real-time price (P4-3) ----
    def _adapt(npz_path: str, price_mat: np.ndarray) -> Dict[str, float]:
        z = np.load(DATA / "trajectories" / npz_path)
        uc, ud = z["uc"], z["ud"]
        pm = price_mat
        slots = np.arange(144)
        def centroid(m: np.ndarray, lo: int, hi: int) -> np.ndarray:
            w = m[:, lo:hi]
            return (w * slots[lo:hi]).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-9) * 10.0 / 60.0
        c_mid = centroid(uc, 48, 96)
        d_eve = centroid(ud, 96, 144)
        pc = (uc * pm).sum(axis=1) / np.maximum(uc.sum(axis=1), 1e-9)
        pd_ = (ud * pm).sum(axis=1) / np.maximum(ud.sum(axis=1), 1e-9)
        spread = pd_ - pc
        valley_depth = pm[:, 66:78].min(axis=1)
        mid_charge = uc[:, 48:96].sum(axis=1)  # uc is already per-slot kWh
        peak_slot = 96 + np.argmax(pm[:, 96:144], axis=1)
        peak_h = (peak_slot + 1) * 10.0 / 60.0
        d_eve_h = d_eve
        return {
            "midday_charge_centroid_std_min": float(60.0 * np.std(c_mid)),
            "evening_discharge_centroid_std_min": float(60.0 * np.std(d_eve)),
            "mean_realised_spread": float(np.mean(spread)),
            "corr_valley_depth_midcharge": float(np.corrcoef(valley_depth, mid_charge)[0, 1]),
            "corr_peak_slot_discharge_centroid": float(np.corrcoef(peak_h, d_eve_h)[0, 1]),
            "mean_midday_charge_kwh": float(np.mean(mid_charge)),
        }
    # Both schedules are scored against the SAME realised real-time price (attachment 4)
    # so that the metric measures whether the schedule tracks day-specific price shape.
    stats["adapt_p3"] = _adapt("problem3_p3a.npz", price[N_JAN:])
    stats["adapt_p43"] = _adapt("problem4_p43a.npz", price[N_JAN:])

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- LaTeX macros ----
    L = []
    def mc(name: str, val: float, fmt: str) -> None:
        L.append("\\newcommand{\\%s}{%s}" % (name, format(val, fmt)))
    lj, pj, le, pe = stats["load_jan"], stats["price_jan"], stats["load_eval"], stats["price_eval"]
    mc("EdaLoadLagOneMae", lj["lag1_mae"], ".2f")
    mc("EdaLoadLagSevenMae", lj["lag7_mae"], ".2f")
    mc("EdaLoadLagSevenRmse", lj["lag7_rmse"], ".2f")
    mc("EdaLoadLagSevenMape", lj["lag7_mape_pct"], ".2f")
    mc("EdaLoadLagSevenRTwoJan", lj["lag7_r2"], ".4f")
    mc("EdaLoadLagSevenRTwoEval", le["lag7_r2"], ".4f")
    mc("EdaLoadLagOneRTwoJan", lj["lag1_r2"], ".4f")
    mc("EdaPriceLagSevenMae", pj["lag7_mae"], ".4f")
    mc("EdaPriceLagSevenRTwoJan", pj["lag7_r2"], ".4f")
    mc("EdaPriceLagSevenRTwoEval", pe["lag7_r2"], ".4f")
    mc("EdaWeekdayWeekendPct", stats["weekday_weekend_load_jan_ratio_pct"], ".1f")
    mc("EdaNetPriceCorrJan", stats["netload_price_corr_jan"], ".4f")
    mc("EdaNetPriceCorrEval", stats["netload_price_corr_eval"], ".4f")
    mc("EdaNetPriceDailyCorrJan", stats["netload_price_daily_corr_jan"], ".4f")
    mc("EdaNetPriceDailyCorrEval", stats["netload_price_daily_corr_eval"], ".4f")
    mc("EdaAttOneLoadKwh", float(att1["load_kwh"].sum()), ",.2f")
    mc("EdaAttOnePvKwh", float(att1["pv_forecast_kwh"].sum()), ",.2f")
    a = stats["att3"]
    r = stats["att3_reduction_pct"]
    mc("EdaAmRmseZeroJan", a["rmse_jan_am_h0"], ".2f")
    mc("EdaAmRmseSixJan", a["rmse_jan_am_h6"], ".2f")
    mc("EdaAmRedJan", r["am_jan_0to6"], ".1f")
    mc("EdaAmRedEval", r["am_eval_0to6"], ".1f")
    mc("EdaPmRmseZeroJan", a["rmse_jan_pm_h0"], ".2f")
    mc("EdaPmRmseSixJan", a["rmse_jan_pm_h6"], ".2f")
    mc("EdaPmRmseTwelveJan", a["rmse_jan_pm_h12"], ".2f")
    mc("EdaPmRedJan", r["pm_jan_0to12"], ".1f")
    mc("EdaPmRedEval", r["pm_eval_0to12"], ".1f")
    mc("EdaDuskMaeTwelve", stats["dusk_summer_mae_h12"], ".2f")
    mc("EdaDuskMaeEighteen", stats["dusk_summer_mae_h18"], ".2f")
    mc("EdaPvJanMean", stats["pv_jan_mean_kwh"], ",.0f")
    mc("EdaPvSummerMean", stats["pv_summer_mean_kwh"], ",.0f")
    mc("EdaPvSummerOverJanPct", stats["pv_summer_over_jan_pct"], ".1f")
    L.append("\\newcommand{\\EdaPriceValleyLabel}{%s}" % stats["price_valley_label"])
    L.append("\\newcommand{\\EdaPricePeakLabel}{%s}" % stats["price_peak_label"])
    mc("EdaPriceValleyMean", stats["price_valley_mean"], ".3f")
    mc("EdaPricePeakMean", stats["price_peak_mean"], ".3f")
    mc("EdaPriceEvalMin", stats["price_eval_min"], ".4f")
    mc("EdaPriceEvalMax", stats["price_eval_max"], ".4f")
    mc("EdaPriceFixedMin", stats["price_fixed_min"], ".4f")
    mc("EdaPriceFixedMax", stats["price_fixed_max"], ".4f")
    mc("EdaEmgPriceMax", stats["emg_price_max"], ".3f")
    for tag, key in (("ThreeFixed", "adapt_p3"), ("FourThree", "adapt_p43")):
        s = stats[key]
        mc(f"Eda{tag}MidStd", s["midday_charge_centroid_std_min"], ".1f")
        mc(f"Eda{tag}EveStd", s["evening_discharge_centroid_std_min"], ".1f")
        mc(f"Eda{tag}Spread", s["mean_realised_spread"], ".3f")
        mc(f"Eda{tag}Corr", s["corr_valley_depth_midcharge"], ".3f")
        mc(f"Eda{tag}PeakCorr", s["corr_peak_slot_discharge_centroid"], ".3f")
    mc("EdaEveStdGainPct", 100.0 * (stats["adapt_p43"]["evening_discharge_centroid_std_min"] / stats["adapt_p3"]["evening_discharge_centroid_std_min"] - 1.0), ".1f")
    # ---- Newsvendor critical fractiles (closed form; problem constants only) ----
    eta = 0.9
    under = 5.0 - 1.0                 # emergency (5c) minus planned (c), in units of c
    over = 1.0 - eta ** 2             # surplus recovered through storage at round-trip eta^2
    stats["alpha_p2"] = under / (under + over)
    stats["alpha_p3_day_ahead"] = 0.5 / (0.5 + 0.5)   # (1.5-1)c up-adjust vs 0.5c down-adjust refund loss
    stats["alpha_nostorage"] = under / (under + 1.0)
    L.append("\\newcommand{\\CritAlphaPTwo}{%.1f}" % (100.0 * stats["alpha_p2"]))
    L.append("\\newcommand{\\CritAlphaPTwoNoStorage}{%.1f}" % (100.0 * stats["alpha_nostorage"]))
    L.append("\\newcommand{\\CritAlphaPThreeDayAhead}{%.1f}" % (100.0 * stats["alpha_p3_day_ahead"]))
    OUT_TEX.write_text(
        "% Auto-generated by src/eda_stats.py -- DO NOT HAND-EDIT NUMBERS\n" + "\n".join(L) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
