"""Exploratory analysis and data-quality checks.

Writes figures to reports/figures/ and the numbers behind every claim in the
report to reports/eda_findings.json, so nothing in the write-up is hand-typed.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import OUTLIER_HIGH, OUTLIER_LOW, lane_reference_ratio
from .features import estimate_monthly_trend, log_rpm

INK, ACCENT, MUTED, ALERT = "#1F2D33", "#0B6E7F", "#9DAFB3", "#C2410C"


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E9EA", linewidth=0.8)


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


def run_eda(data: dict, out_dir: Path) -> dict:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tr_raw, va_raw, dec_raw = data["train_raw"], data["valid_raw"], data["december_raw"]
    tr = data["train"]
    f: dict = {}

    # --- Shape, coverage, missingness, duplicates ---------------------------
    f["n_train"], f["n_valid"] = len(tr_raw), len(va_raw)
    f["train_dates"] = [str(tr_raw.date.min().date()), str(tr_raw.date.max().date())]
    f["valid_dates"] = [str(va_raw.date.min().date()), str(va_raw.date.max().date())]
    f["missing_train"] = {k: int(v) for k, v in tr_raw.isna().sum().items() if v}
    f["missing_valid"] = {k: int(v) for k, v in va_raw.isna().sum().items() if v}
    f["december_columns"] = list(dec_raw.columns)
    feature_cols = [c for c in tr_raw.columns if c not in ("load_id", "posted_rate")]
    f["duplicate_load_ids"] = int(tr_raw.load_id.duplicated().sum())
    f["duplicate_rows_excluding_id"] = int(tr_raw.duplicated(feature_cols).sum())

    # --- Cities and coordinates --------------------------------------------
    train_cities = set(tr_raw.pickup) | set(tr_raw.delivery)
    valid_cities = set(va_raw.pickup) | set(va_raw.delivery)
    f["n_cities_train"], f["n_cities_valid"] = len(train_cities), len(valid_cities)
    f["unseen_cities_in_valid"] = sorted(valid_cities - train_cities)
    f["valid_rows_with_unseen_city"] = float(
        (~va_raw.pickup.isin(train_cities) | ~va_raw.delivery.isin(train_cities)).mean()
    )
    lanes_train = set(zip(tr_raw.pickup, tr_raw.delivery))
    f["valid_rows_lane_seen"] = float(np.mean([l in lanes_train for l in zip(va_raw.pickup, va_raw.delivery)]))
    both = pd.concat([tr_raw, va_raw])
    pairs = pd.concat(
        [
            both[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
            both[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1),
        ]
    ).drop_duplicates()
    f["cities_with_multiple_coords"] = int(pairs.c.duplicated().sum())
    coords = pairs.set_index("c")
    f["coord_examples"] = {
        c: [round(float(coords.loc[c, "lat"]), 2), round(float(coords.loc[c, "lon"]), 2)]
        for c in ["Los Angeles", "Phoenix", "Boston", "Providence", "Laredo"]
        if c in coords.index
    }
    hav = _haversine(tr_raw.pickup_lat, tr_raw.pickup_lon, tr_raw.delivery_lat, tr_raw.delivery_lon)
    ratio = tr_raw.distance / hav
    f["distance_over_haversine_median"] = float(ratio.median())
    f["distance_over_haversine_max"] = float(ratio.max())
    f["distance_min_value"] = float(tr_raw.distance.min())
    f["rows_at_distance_floor"] = int((tr_raw.distance == tr_raw.distance.min()).sum())
    lane_med_d = tr_raw.groupby(["pickup", "delivery"]).distance.transform("median")
    f["distance_within_lane_rel_std_%"] = float((tr_raw.distance / lane_med_d).std() * 100)

    # --- Weight -------------------------------------------------------------
    w = tr_raw.weight
    f["weight_negative"] = int((w < 0).sum())
    f["weight_at_cap_47500"] = int((w == 47500).sum())
    f["weight_negative_valid"] = int((va_raw.weight < 0).sum())

    # --- Target and label outliers -----------------------------------------
    rpm = tr_raw.posted_rate / tr_raw.distance
    rel = lane_reference_ratio(tr_raw)
    out = data["is_outlier"]
    f["posted_rate_min_max"] = [float(tr_raw.posted_rate.min()), float(tr_raw.posted_rate.max())]
    f["rpm_quantiles"] = {str(q): round(float(rpm.quantile(q)), 3) for q in (0.001, 0.01, 0.5, 0.99, 0.999)}
    f["share_within_20pct_of_lane_reference"] = float(((rel >= 0.8) & (rel <= 1.2)).mean())
    f["rows_without_lane_reference"] = int(rel.isna().sum())
    f["rows_in_gap_0.6_0.8_or_1.2_2.0"] = int((((rel > 0.6) & (rel < 0.8)) | ((rel > 1.2) & (rel < 2.0))).sum())
    f["label_outliers"] = int(out.sum())
    f["label_outliers_low"] = int((out & (rel < 1)).sum())
    f["label_outliers_high"] = int((out & (rel > 1)).sum())
    f["rpm_by_equipment"] = rpm.groupby(tr_raw.equipment).median().round(3).to_dict()
    f["corr_rate_distance"] = float(np.corrcoef(tr_raw.posted_rate, tr_raw.distance)[0, 1])

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    ax.hist(np.clip(rel.dropna(), 0, 6), bins=np.linspace(0, 6, 121), color=ACCENT, log=True)
    for x in (OUTLIER_LOW, OUTLIER_HIGH):
        ax.axvline(x, color=ALERT, linestyle="--", linewidth=1)
    _style(ax, "Rate-per-mile relative to its lane reference (log count)",
           "ratio to lane reference rate-per-mile", "loads (log scale)")
    ax.text(OUTLIER_HIGH + 0.1, ax.get_ylim()[1] * 0.3, f"{int(out.sum())} rows outside\n[{OUTLIER_LOW}, {OUTLIER_HIGH}] removed\nfrom training", color=ALERT, fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "label_outliers.png"); plt.close(fig)

    # --- quote_signal: the trap feature ------------------------------------
    clean = tr_raw[~out]
    month = clean.date.dt.month
    corr_by_month = clean.groupby(month).apply(
        lambda g: np.corrcoef(g.quote_signal, g.posted_rate / g.distance)[0, 1]
    )
    f["quote_signal_corr_with_rpm_by_month"] = {int(k): round(float(v), 3) for k, v in corr_by_month.items()}
    close = (clean.quote_signal / (clean.posted_rate / clean.distance) - 1).abs() < 0.02
    f["quote_signal_within_2pct_of_rpm_by_month"] = {int(k): round(float(v), 3) for k, v in close.groupby(month).mean().items()}
    # Validation has no labels: compare quote_signal with the lane-median rpm instead.
    lane_rpm = (clean.posted_rate / clean.distance).groupby([clean.pickup, clean.delivery, clean.equipment]).median()
    for name, frame in (("Nov", va_raw[va_raw.date.dt.month == 11]), ("Dec", va_raw[va_raw.date.dt.month == 12]),
                        ("Oct", tr_raw[tr_raw.date.dt.month == 10]), ("Sep", tr_raw[tr_raw.date.dt.month == 9])):
        key = pd.MultiIndex.from_frame(frame[["pickup", "delivery", "equipment"]])
        ref = pd.Series(lane_rpm.reindex(key).to_numpy(), index=frame.index)
        ok = ref.notna()
        f[f"quote_signal_corr_with_lane_rpm_{name}"] = round(float(np.corrcoef(frame.quote_signal[ok], ref[ok])[0, 1]), 3)

    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    labels = [pd.Timestamp(2025, m, 1).strftime("%b") for m in corr_by_month.index]
    vals = list(corr_by_month.values)
    labels += ["Nov*", "Dec*"]
    vals += [f["quote_signal_corr_with_lane_rpm_Nov"], f["quote_signal_corr_with_lane_rpm_Dec"]]
    colors = [ACCENT if v > 0.3 else ALERT if v < -0.3 else MUTED for v in vals]
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.04 if v >= 0 else -0.1), f"{v:+.2f}", ha="center", fontsize=7, color=INK)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_ylim(-1, 1)
    _style(ax, "quote_signal vs rate-per-mile: correlation flips sign by month", None, "Pearson r")
    ax.text(0, -0.98, "*Nov/Dec are unlabelled: correlation with the lane-median rate-per-mile instead.", fontsize=7.5, color=INK)
    fig.tight_layout(); fig.savefig(fig_dir / "quote_signal_by_month.png"); plt.close(fig)

    # --- market_index: daily, weekly cycle, level shift ---------------------
    dmi = data["daily_mi"]
    f["market_index_within_day_std"] = float(tr_raw.groupby("date").market_index.std().mean())
    f["market_index_between_day_std"] = float(dmi[: "2025-10-31"].std())
    f["market_index_mean_train"] = float(tr_raw.market_index.mean())
    f["market_index_mean_valid"] = float(va_raw.market_index.mean())
    weekly = dmi.groupby(dmi.index.dayofweek).mean() - dmi.mean()
    f["market_index_weekday_effect"] = {int(k): round(float(v), 3) for k, v in weekly.items()}
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    ax.plot(dmi.index, dmi.values, color=MUTED, linewidth=0.8, label="daily mean")
    ax.plot(dmi.index, dmi.rolling(28, center=True, min_periods=7).mean(), color=ACCENT, linewidth=2, label="28-day mean")
    ax.axvspan(pd.Timestamp("2025-11-01"), dmi.index.max(), color=ALERT, alpha=0.08, label="validation period")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax, "Daily market_index (train + validation features)", None, "market_index")
    fig.tight_layout(); fig.savefig(fig_dir / "market_index.png"); plt.close(fig)

    # --- Drift: within-lane monthly residual after market/weight/distance ---
    d = tr[~out & tr.weight.notna()]
    grp = d.pickup + ">" + d.delivery + "|" + d.equipment
    X = pd.DataFrame({"mi": d.market_index, "w": d.weight / 1e4, "ld": np.log(d.distance)}, index=d.index)
    y = log_rpm(d)
    Xd, yd = X - X.groupby(grp).transform("mean"), y - y.groupby(grp).transform("mean")
    beta, *_ = np.linalg.lstsq(Xd.to_numpy(), yd.to_numpy(), rcond=None)
    resid = yd - Xd.to_numpy() @ beta
    by_month = resid.groupby(d.date.dt.month).mean() * 100
    f["within_lane_coefficients"] = {
        "market_index (log-rpm per 1.0)": round(float(beta[0]), 4),
        "weight (log-rpm per 10,000 lb)": round(float(beta[1]), 4),
        "log_distance (within lane)": round(float(beta[2]), 4),
    }
    f["monthly_residual_%_no_trend"] = {int(k): round(float(v), 2) for k, v in by_month.items()}
    # Same estimator the model uses (within-lane OLS with t as a regressor).
    f["implied_trend_%_per_month"] = round(float(np.expm1(estimate_monthly_trend(d)) * 100), 2)
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    ax.bar([pd.Timestamp(2025, m, 1).strftime("%b") for m in by_month.index], by_month.values, color=ACCENT)
    ax.axhline(0, color=INK, linewidth=0.8)
    _style(ax, "Rates drift up through 2025 (same lane, same market index, same weight)", None, "mean residual, %")
    fig.tight_layout(); fig.savefig(fig_dir / "monthly_drift.png"); plt.close(fig)

    # --- Rate vs distance overview -----------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    sample = tr_raw.sample(6000, random_state=0)
    sample_out = out[sample.index]
    for eq, color in zip(["Dry Van", "Reefer", "Flatbed"], [ACCENT, "#7A5195", "#D4A017"]):
        s = sample[(sample.equipment == eq) & ~sample_out]
        ax.scatter(s.distance, s.posted_rate, s=3, alpha=0.35, color=color, label=eq)
    s = sample[sample_out]
    ax.scatter(s.distance, s.posted_rate, s=10, color=ALERT, marker="x", label="flagged outlier")
    ax.legend(frameon=False, fontsize=8, markerscale=3)
    _style(ax, "posted_rate vs distance (6,000-load sample)", "distance (miles)", "posted_rate ($)")
    fig.tight_layout(); fig.savefig(fig_dir / "rate_vs_distance.png"); plt.close(fig)

    (out_dir / "eda_findings.json").write_text(json.dumps(f, indent=2))
    return f
