"""Data preprocessing and exploratory data analysis for 2026 CUMCM Problem C.

Reads raw Excel files from ``附件/`` (strictly read-only), cleans anomalies,
verifies ``0:00+1`` boundary alignment, converts power (kW) to 10-min energy (kWh),
interpolates hourly PV forecasts from ``附件3.xlsx`` to 10-minute granularity,
splits the cold-start window (2025-01) and evaluation window (2025-02..2025-12),
extracts template metadata from ``附件/附件5/``, and writes ``results/eda_report.md``.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "附件"
TEMPLATE_DIR = RAW_DIR / "附件5"
OUT_DIR = ROOT / "data_processed"
RESULTS_DIR = ROOT / "results"

DT_HOURS = 1.0 / 6.0  # 10 minutes = 1/6 hour
TRAIN_START = "2025-01-01"
TRAIN_END = "2025-01-31"
EVAL_START = "2025-02-01"
EVAL_END = "2025-12-31"


def normalize_time_label(val: Any) -> str:
    """Normalize Excel time cell (datetime.time or str) to ``H:MM`` or ``0:00+1``."""
    if isinstance(val, dt.time):
        return f"{val.hour}:{val.minute:02d}"
    if isinstance(val, dt.datetime):
        return f"{val.hour}:{val.minute:02d}"
    s = str(val).strip()
    return s


def time_label_to_minutes(label: str) -> int:
    """Convert ``H:MM`` or ``0:00+1`` to minutes from 00:00 of the current day."""
    if label == "0:00+1":
        return 1440
    parts = label.split(":")
    return int(parts[0]) * 60 + int(parts[1])


def expected_144_labels() -> list[str]:
    """Return the canonical 144 time labels: 0:10, 0:20, ..., 23:50, 0:00+1."""
    labels = []
    for m in range(10, 1440, 10):
        labels.append(f"{m // 60}:{m % 60:02d}")
    labels.append("0:00+1")
    return labels


def clean_attachment1() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and clean ``附件1.xlsx``."""
    wb = openpyxl.load_workbook(RAW_DIR / "附件1.xlsx", read_only=True, data_only=True)
    ws = wb["Sheet1"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    header = rows[0]
    data = rows[1:]
    df = pd.DataFrame(data, columns=["time_raw", "price", "load_kw", "pv_forecast_kw"])
    df["time_label"] = df["time_raw"].apply(normalize_time_label)
    df["minute_of_day"] = df["time_label"].apply(time_label_to_minutes)

    expected = expected_144_labels()
    aligned = df["time_label"].tolist() == expected

    nan_counts = df[["price", "load_kw", "pv_forecast_kw"]].isna().sum().to_dict()
    neg_pv_mask = df["pv_forecast_kw"] < 0
    neg_pv_count = int(neg_pv_mask.sum())
    neg_load_count = int((df["load_kw"] < 0).sum())
    neg_price_count = int((df["price"] < 0).sum())

    if neg_pv_count > 0:
        df.loc[neg_pv_mask, "pv_forecast_kw"] = 0.0

    df["load_kwh"] = df["load_kw"] * DT_HOURS
    df["pv_forecast_kwh"] = df["pv_forecast_kw"] * DT_HOURS
    df = df[
        [
            "time_label",
            "minute_of_day",
            "price",
            "load_kw",
            "load_kwh",
            "pv_forecast_kw",
            "pv_forecast_kwh",
        ]
    ]

    stats = {
        "header": [str(x) for x in header],
        "n_rows": len(df),
        "aligned_to_canonical_144": aligned,
        "nan_counts": nan_counts,
        "neg_pv_count": neg_pv_count,
        "neg_load_count": neg_load_count,
        "neg_price_count": neg_price_count,
        "price_min": float(df["price"].min()),
        "price_max": float(df["price"].max()),
        "load_kw_min": float(df["load_kw"].min()),
        "load_kw_max": float(df["load_kw"].max()),
        "pv_kw_max": float(df["pv_forecast_kw"].max()),
        "daily_load_kwh": float(df["load_kwh"].sum()),
        "daily_pv_kwh": float(df["pv_forecast_kwh"].sum()),
    }
    return df, stats


def _load_matrix_sheet(path: Path, sheet_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a 365x144 date-by-time matrix sheet from ``附件2.xlsx`` or ``附件4.xlsx``."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    col_labels = [normalize_time_label(c) for c in rows[0][1:]]
    expected = expected_144_labels()
    aligned = col_labels == expected

    dates = []
    values = []
    for r in rows[1:]:
        d = r[0]
        if isinstance(d, dt.datetime):
            dates.append(d.strftime("%Y-%m-%d"))
        else:
            dates.append(pd.to_datetime(str(d)).strftime("%Y-%m-%d"))
        values.append(r[1:])

    df = pd.DataFrame(values, index=pd.Index(dates, name="date"), columns=col_labels)
    df = df.apply(pd.to_numeric, errors="coerce")

    nan_total = int(df.isna().sum().sum())
    neg_mask = df < 0
    neg_total = int(neg_mask.sum().sum())
    neg_min = float(df[neg_mask].min().min()) if neg_total > 0 else 0.0

    info = {
        "n_days": len(df),
        "n_cols": df.shape[1],
        "date_start": str(df.index[0]),
        "date_end": str(df.index[-1]),
        "aligned_to_canonical_144": aligned,
        "nan_total": nan_total,
        "neg_total": neg_total,
        "neg_min": neg_min,
    }
    return df, info


def clean_attachment2_and_4() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load and clean ``附件2.xlsx`` (load & actual PV) and ``附件4.xlsx`` (real-time price)."""
    load_df, load_info = _load_matrix_sheet(RAW_DIR / "附件2.xlsx", "小区负载")
    pv_df, pv_info = _load_matrix_sheet(RAW_DIR / "附件2.xlsx", "光伏发电实际功率")
    price_df, price_info = _load_matrix_sheet(RAW_DIR / "附件4.xlsx", "Sheet1")

    # Zero out nighttime negative PV drift if present
    if pv_info["neg_total"] > 0:
        pv_df = pv_df.clip(lower=0.0)

    # Check if any NaNs remain and interpolate linearly along time if needed
    for name, df in [("load", load_df), ("pv", pv_df), ("price", price_df)]:
        if df.isna().sum().sum() > 0:
            df.interpolate(method="linear", axis=1, limit_direction="both", inplace=True)

    load_kwh_df = load_df * DT_HOURS
    pv_kwh_df = pv_df * DT_HOURS

    dfs = {
        "load_kw": load_df,
        "load_kwh": load_kwh_df,
        "pv_kw": pv_df,
        "pv_kwh": pv_kwh_df,
        "price": price_df,
    }
    infos = {
        "load": load_info,
        "pv": pv_info,
        "price": price_info,
    }
    return dfs, infos


def interpolate_attachment3(pv_actual_kw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean ``附件3.xlsx`` and interpolate 24h hourly PV forecasts to 10-min grid.

    For each date and issue time (0:00, 6:00, 12:00, 18:00), hourly forecasts
    ``h=1..24`` correspond to ``issue_hour + h`` hours. The anchor at ``h=0`` is
    set to 0.0 for 0:00/18:00 (nighttime) and to the observed actual PV at
    ``issue_hour`` for 6:00/12:00 (strictly causal: observed at or before issue_hour).
    Piecewise linear interpolation with nighttime zeroing (both endpoints <= 0 -> 0)
    produces 144 10-minute steps ``t+10min .. t+24h``.
    """
    wb = openpyxl.load_workbook(RAW_DIR / "附件3.xlsx", read_only=True, data_only=True)
    ws = wb["Sheet1"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    records = []
    cur_date = None
    neg_count = 0
    nan_count = 0

    for r in rows[1:]:
        if r[0] is not None and str(r[0]).strip() != "":
            cur_date = pd.to_datetime(str(r[0]).strip()).strftime("%Y-%m-%d")
        issue_str = normalize_time_label(r[1])
        issue_hour = int(issue_str.split(":")[0])
        hourly_vals = []
        for v in r[2:26]:
            if v is None or pd.isna(v):
                nan_count += 1
                hourly_vals.append(0.0)
            else:
                fv = float(v)
                if fv < 0:
                    neg_count += 1
                    fv = 0.0
                hourly_vals.append(fv)

        # Anchor at h=0 (issue time)
        if issue_hour == 0:
            h0_val = 0.0
        elif issue_hour == 18:
            h0_val = float(pv_actual_kw.loc[cur_date, "18:00"]) if cur_date in pv_actual_kw.index else 0.0
        else:
            col_lbl = f"{issue_hour}:00"
            h0_val = float(pv_actual_kw.loc[cur_date, col_lbl]) if cur_date in pv_actual_kw.index else 0.0

        pts = [h0_val] + hourly_vals  # length 25: h=0..24
        steps_10min = []
        for h in range(24):
            v0 = pts[h]
            v1 = pts[h + 1]
            if v0 <= 0.0 and v1 <= 0.0:
                steps_10min.extend([0.0] * 6)
            else:
                for k in range(1, 7):
                    val = v0 + (v1 - v0) * (k / 6.0)
                    steps_10min.append(max(0.0, val))

        rec = {"date": cur_date, "issue_hour": issue_hour}
        for idx, val in enumerate(steps_10min, start=1):
            rec[f"step_{idx:03d}"] = val
        records.append(rec)

    fc_df = pd.DataFrame(records)
    info = {
        "n_rows": len(fc_df),
        "n_dates": fc_df["date"].nunique(),
        "issue_hours": sorted(fc_df["issue_hour"].unique().tolist()),
        "neg_raw_count": neg_count,
        "nan_raw_count": nan_count,
    }
    return fc_df, info


def compute_forecast_residuals(
    fc_df: pd.DataFrame, pv_actual_kw: pd.DataFrame
) -> dict[str, Any]:
    """Evaluate 10-minute PV forecast residuals (actual - forecast) without future leakage."""
    # Flatten actual PV into a continuous timestamp-indexed Series
    # Note: 0:10..0:00+1 on date D maps to D 00:10 .. D+1 00:00
    all_dates = pv_actual_kw.index.tolist()
    actual_series_dict: dict[pd.Timestamp, float] = {}
    for d in all_dates:
        base = pd.Timestamp(d)
        for col in pv_actual_kw.columns:
            mins = time_label_to_minutes(col)
            ts = base + pd.Timedelta(minutes=mins)
            actual_series_dict[ts] = float(pv_actual_kw.loc[d, col])
    actual_s = pd.Series(actual_series_dict).sort_index()

    step_cols = [f"step_{i:03d}" for i in range(1, 145)]
    summary: dict[str, Any] = {}

    for window_name, d_start, d_end in [
        ("train_jan", TRAIN_START, TRAIN_END),
        ("eval_feb_dec", EVAL_START, EVAL_END),
    ]:
        sub = fc_df[(fc_df["date"] >= d_start) & (fc_df["date"] <= d_end)]
        win_stats: dict[str, Any] = {}
        for ih in [0, 6, 12, 18]:
            sub_ih = sub[sub["issue_hour"] == ih]
            errs_all = []
            errs_daytime = []
            for _, row in sub_ih.iterrows():
                t0 = pd.Timestamp(row["date"]) + pd.Timedelta(hours=ih)
                ts_idx = [t0 + pd.Timedelta(minutes=10 * k) for k in range(1, 145)]
                act_vals = actual_s.reindex(ts_idx).to_numpy()
                fc_vals = row[step_cols].to_numpy(dtype=float)
                valid = ~np.isnan(act_vals)
                diff = act_vals[valid] - fc_vals[valid]
                errs_all.append(diff)
                day_mask = (act_vals[valid] > 1.0) | (fc_vals[valid] > 1.0)
                if day_mask.any():
                    errs_daytime.append(diff[day_mask])
            e_all = np.concatenate(errs_all)
            e_day = np.concatenate(errs_daytime) if errs_daytime else np.array([0.0])
            win_stats[f"issue_{ih:02d}h"] = {
                "n_points": int(len(e_all)),
                "mae_all_kw": float(np.mean(np.abs(e_all))),
                "rmse_all_kw": float(np.sqrt(np.mean(e_all**2))),
                "bias_all_kw": float(np.mean(e_all)),
                "mae_daytime_kw": float(np.mean(np.abs(e_day))),
                "rmse_daytime_kw": float(np.sqrt(np.mean(e_day**2))),
                "bias_daytime_kw": float(np.mean(e_day)),
                "q05_daytime_kw": float(np.quantile(e_day, 0.05)),
                "q50_daytime_kw": float(np.quantile(e_day, 0.50)),
                "q95_daytime_kw": float(np.quantile(e_day, 0.95)),
            }
        summary[window_name] = win_stats
    return summary


def compute_price_stats(
    price_df: pd.DataFrame, att1_df: pd.DataFrame
) -> dict[str, Any]:
    """Analyze intraday peak-valley characteristics of real-time price (附件4 vs 附件1)."""
    stats: dict[str, Any] = {
        "att1_fixed": {
            "mean": float(att1_df["price"].mean()),
            "min": float(att1_df["price"].min()),
            "max": float(att1_df["price"].max()),
            "peak_to_valley_spread": float(att1_df["price"].max() - att1_df["price"].min()),
        }
    }
    for window_name, d_start, d_end in [
        ("train_jan", TRAIN_START, TRAIN_END),
        ("eval_feb_dec", EVAL_START, EVAL_END),
    ]:
        sub = price_df.loc[(price_df.index >= d_start) & (price_df.index <= d_end)]
        hourly_means = {}
        for h in range(24):
            cols_h = [c for c in sub.columns if (time_label_to_minutes(c) - 10) // 60 == h]
            hourly_means[f"{h:02d}:00"] = float(sub[cols_h].values.mean())
        daily_spread = sub.max(axis=1) - sub.min(axis=1)
        stats[window_name] = {
            "n_days": int(len(sub)),
            "global_mean": float(sub.values.mean()),
            "global_std": float(sub.values.std()),
            "global_min": float(sub.values.min()),
            "global_max": float(sub.values.max()),
            "daily_spread_mean": float(daily_spread.mean()),
            "daily_spread_max": float(daily_spread.max()),
            "hourly_means": hourly_means,
        }
    return stats


def parse_templates_meta() -> dict[str, Any]:
    """Parse exact sheet names, header indices, and text formats of ``附件/附件5/*.xlsx``."""
    meta: dict[str, Any] = {}
    for path in sorted(TEMPLATE_DIR.glob("*.xlsx")):
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        file_meta: dict[str, Any] = {"sheetnames": wb.sheetnames, "sheets": {}}
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows_preview = []
            for i, r in enumerate(ws.iter_rows(values_only=True)):
                if i < 8:
                    rows_preview.append([str(x) if x is not None else None for x in r[:8]])
                else:
                    break
            header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
            first_col_samples = []
            for i, r in enumerate(ws.iter_rows(min_row=2, max_row=min(ws.max_row, 15), values_only=True)):
                first_col_samples.append(str(r[0]) if r[0] is not None else None)
            file_meta["sheets"][sname] = {
                "max_row": ws.max_row,
                "max_col": ws.max_column,
                "header_row_index_1based": 1,
                "header_cols_head": [str(x) if x is not None else None for x in header_row[:6]],
                "header_cols_tail": [str(x) if x is not None else None for x in header_row[-6:]],
                "first_col_samples": first_col_samples[:6],
                "rows_preview": rows_preview[:5],
            }
        wb.close()
        meta[path.name] = file_meta
    return meta


def write_eda_report(
    att1_stats: dict[str, Any],
    att2_4_infos: dict[str, Any],
    att3_info: dict[str, Any],
    res_stats: dict[str, Any],
    price_stats: dict[str, Any],
    templates_meta: dict[str, Any],
) -> None:
    """Write ``results/eda_report.md`` summarizing preprocessing and EDA."""
    lines = [
        "# 2026 CUMCM C 题数据预处理与探索性分析报告 (EDA Report)",
        "",
        "## 1. 数据清洗与边界核对",
        "",
        "### 1.1 附件 1（典型日基准数据）",
        f"- 行数：{att1_stats['n_rows']}（标准 144 个 10 分钟时段：`0:10` 至 `0:00+1`）",
        f"- 边界对齐：`aligned_to_canonical_144 = {att1_stats['aligned_to_canonical_144']}`",
        f"- 缺失值统计：{att1_stats['nan_counts']}",
        f"- 负值异常统计：光伏负值 {att1_stats['neg_pv_count']} 个，负载负值 {att1_stats['neg_load_count']} 个，电价负值 {att1_stats['neg_price_count']} 个",
        f"- 日总负载电量：{att1_stats['daily_load_kwh']:.2f} kWh；日总光伏预测电量：{att1_stats['daily_pv_kwh']:.2f} kWh",
        f"- 电价范围：{att1_stats['price_min']:.4f} ~ {att1_stats['price_max']:.4f} 元/kWh",
        "",
        "### 1.2 附件 2（2025 全年负载与实际光伏）与附件 4（实时波动电价）",
        f"- 小区负载：{att2_4_infos['load']['n_days']} 天 ({att2_4_infos['load']['date_start']} ~ {att2_4_infos['load']['date_end']})，144 列对齐={att2_4_infos['load']['aligned_to_canonical_144']}，缺失={att2_4_infos['load']['nan_total']}，负值={att2_4_infos['load']['neg_total']}",
        f"- 光伏实际功率：{att2_4_infos['pv']['n_days']} 天，144 列对齐={att2_4_infos['pv']['aligned_to_canonical_144']}，缺失={att2_4_infos['pv']['nan_total']}，负值={att2_4_infos['pv']['neg_total']}（最小值 {att2_4_infos['pv']['neg_min']:.4f} kW，已归零处理）",
        f"- 实时波动电价：{att2_4_infos['price']['n_days']} 天，144 列对齐={att2_4_infos['price']['aligned_to_canonical_144']}，缺失={att2_4_infos['price']['nan_total']}，负值={att2_4_infos['price']['neg_total']}",
        "",
        "### 1.3 附件 3（每日 4 次未来 24h 光伏整点预报插值）",
        f"- 原始记录数：{att3_info['n_rows']} 条（{att3_info['n_dates']} 天 × 预报时刻 {att3_info['issue_hours']}）",
        f"- 原始缺失值：{att3_info['nan_raw_count']}；原始负值：{att3_info['neg_raw_count']}（已归零）",
        "- 对齐策略：以预报时刻 $H_0$ 观测值（0:00 置零，6:00/12:00/18:00 取 $H_0$ 实际值，严格无未来泄露）为 $h=0$ 锚点，对 $h=0\\dots 24$ 采用夜间双端为零则置零的分段线性插值，生成未来 144 个 10 分钟步长序列。",
        "",
        "## 2. 窗口切分与严防未来信息泄露",
        f"- **历史训练与冷启动窗口**：`{TRAIN_START}` 至 `{TRAIN_END}`（共 31 天）",
        f"- **填报与评估窗口**：`{EVAL_START}` 至 `{EVAL_END}`（共 334 天）",
        "",
        "## 3. 附件 3 光伏预报残差分布（实际值 - 预报值，kW）",
        "",
        "| 窗口 | 预报时刻 | 全天 MAE (kW) | 全天 RMSE (kW) | 日间 MAE (kW) | 日间 RMSE (kW) | 日间偏差 Bias (kW) | 日间 5%/50%/95% 分位 (kW) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for w_name, w_label in [("train_jan", "1月(训练)"), ("eval_feb_dec", "2-12月(评估)")]:
        for ih in [0, 6, 12, 18]:
            s = res_stats[w_name][f"issue_{ih:02d}h"]
            lines.append(
                f"| {w_label} | {ih:02d}:00 | {s['mae_all_kw']:.2f} | {s['rmse_all_kw']:.2f} | "
                f"{s['mae_daytime_kw']:.2f} | {s['rmse_daytime_kw']:.2f} | {s['bias_daytime_kw']:.2f} | "
                f"{s['q05_daytime_kw']:.1f} / {s['q50_daytime_kw']:.1f} / {s['q95_daytime_kw']:.1f} |"
            )

    lines.extend([
        "",
        "## 4. 附件 4 实时波动电价日内峰谷特征（元/kWh）",
        f"- 附件 1 固定电价：均值 {price_stats['att1_fixed']['mean']:.4f}，区间 [{price_stats['att1_fixed']['min']:.4f}, {price_stats['att1_fixed']['max']:.4f}]，峰谷差 {price_stats['att1_fixed']['peak_to_valley_spread']:.4f}",
    ])
    for w_name, w_label in [("train_jan", "1月(训练)"), ("eval_feb_dec", "2-12月(评估)")]:
        ps = price_stats[w_name]
        hm = ps["hourly_means"]
        min_h = min(hm, key=hm.get)
        max_h = max(hm, key=hm.get)
        lines.append(
            f"- {w_label} ({ps['n_days']}天)：均值 {ps['global_mean']:.4f} ± {ps['global_std']:.4f}，"
            f"全期极值 [{ps['global_min']:.4f}, {ps['global_max']:.4f}]，"
            f"日内均峰谷差 {ps['daily_spread_mean']:.4f}（最大 {ps['daily_spread_max']:.4f}），"
            f"均价最低时段 `{min_h}` ({hm[min_h]:.4f})，最高时段 `{max_h}` ({hm[max_h]:.4f})"
        )

    lines.extend([
        "",
        "## 5. 附件 5 模板结构解析摘要（详见 `data_processed/templates_meta.json`）",
    ])
    for fname, fmeta in templates_meta.items():
        sheets_desc = ", ".join(
            f"`{sn}` ({sm['max_row']}x{sm['max_col']})" for sn, sm in fmeta["sheets"].items()
        )
        lines.append(f"- **{fname}**：{sheets_desc}")

    (RESULTS_DIR / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    att1_df, att1_stats = clean_attachment1()
    att1_df.to_csv(OUT_DIR / "att1_clean.csv", index=False, encoding="utf-8-sig")

    dfs24, infos24 = clean_attachment2_and_4()
    for name, df in dfs24.items():
        df.to_csv(OUT_DIR / f"att24_{name}.csv", encoding="utf-8-sig")

    fc_df, att3_info = interpolate_attachment3(dfs24["pv_kw"])
    fc_df.to_csv(OUT_DIR / "att3_pv_forecast_10min_kw.csv", index=False, encoding="utf-8-sig")

    res_stats = compute_forecast_residuals(fc_df, dfs24["pv_kw"])
    price_stats = compute_price_stats(dfs24["price"], att1_df)
    templates_meta = parse_templates_meta()

    (OUT_DIR / "templates_meta.json").write_text(
        json.dumps(templates_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    split_meta = {
        "train_window": [TRAIN_START, TRAIN_END],
        "eval_window": [EVAL_START, EVAL_END],
        "dt_hours": DT_HOURS,
        "att1_stats": att1_stats,
        "att2_4_infos": infos24,
        "att3_info": att3_info,
        "forecast_residuals": res_stats,
        "price_stats": price_stats,
    }
    (OUT_DIR / "eda_summary.json").write_text(
        json.dumps(split_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    write_eda_report(att1_stats, infos24, att3_info, res_stats, price_stats, templates_meta)
    print("Preprocessing complete. Outputs written to data_processed/ and results/eda_report.md.")


if __name__ == "__main__":
    main()
