"""Feature construction shared by every split.

Two ideas carry most of the signal:

1. **Lane encodings.** The price of a load is dominated by its lane
   (pickup -> delivery) and equipment. We encode each load with the mean
   log rate-per-mile seen in training for its lane x equipment, falling back
   to pickup x equipment, delivery x equipment and equipment alone. These
   are target encodings, so for training rows they are computed
   *out-of-fold* (a row never sees its own label).

2. **A linear time trend.** After controlling for lane, market_index,
   weight and distance, rates drift up ~0.6% per month through 2025. Trees
   cannot extrapolate a trend past the last training date, so the trend is
   estimated with a small within-lane linear regression, removed from the
   target before boosting, and added back at prediction time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
ENCODING_LEVELS = {
    "lane": ["pickup", "delivery", "equipment"],
    "origin": ["pickup", "equipment"],
    "dest": ["delivery", "equipment"],
    "equip": ["equipment"],
}


def months_since_start(df: pd.DataFrame) -> np.ndarray:
    return (df["date"] - T0).dt.days.to_numpy() / 30.44


def log_rpm(df: pd.DataFrame) -> pd.Series:
    return np.log(df["posted_rate"] / df["distance"])


def estimate_monthly_trend(df: pd.DataFrame) -> float:
    """Slope of log(rate per mile) per month, holding the lane fixed.

    Within-lane ("fixed effects") OLS: demean target and controls inside each
    lane x equipment group, then regress. Controls are market_index, weight
    and log distance so the trend is not just the market index in disguise.
    """
    d = df[df["weight"].notna()]
    group = d["pickup"] + ">" + d["delivery"] + "|" + d["equipment"]
    X = pd.DataFrame(
        {
            "market_index": d["market_index"],
            "weight": d["weight"] / 1e4,
            "log_distance": np.log(d["distance"]),
            "t": months_since_start(d),
        },
        index=d.index,
    )
    y = log_rpm(d)
    Xd = X - X.groupby(group).transform("mean")
    yd = y - y.groupby(group).transform("mean")
    beta, *_ = np.linalg.lstsq(Xd.to_numpy(), yd.to_numpy(), rcond=None)
    return float(beta[-1])


def _encode(fit: pd.DataFrame, target: pd.Series, rows: pd.DataFrame, cols: list[str]):
    stats = target.groupby([fit[c] for c in cols]).agg(["mean", "size"])
    joined = rows[cols].merge(stats, left_on=cols, right_index=True, how="left")
    return joined["mean"].to_numpy(), joined["size"].fillna(0).to_numpy()


def lane_encodings(
    fit: pd.DataFrame, target: pd.Series, rows: pd.DataFrame, out_of_fold: bool, n_folds: int = 5
) -> pd.DataFrame:
    """Hierarchical mean-target encodings (+ support counts) for `rows`."""
    enc = pd.DataFrame(index=rows.index)
    if out_of_fold:
        fold = np.arange(len(rows)) % n_folds  # rows are date-sorted, so folds interleave in time
    for name, cols in ENCODING_LEVELS.items():
        if out_of_fold:
            mean = np.full(len(rows), np.nan)
            size = np.zeros(len(rows))
            for k in range(n_folds):
                inside = fold != k
                m, s = _encode(fit[inside], target[inside], rows[~inside], cols)
                mean[~inside], size[~inside] = m, s
        else:
            mean, size = _encode(fit, target, rows, cols)
        enc[f"{name}_lrpm"] = mean
        enc[f"{name}_n"] = size
    return enc


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(
        {
            "distance": df["distance"].astype(float),
            "weight": df["weight"].astype(float),
            "weight_missing": df["weight_missing"],
            "market_index": df["market_index"].astype(float),
            "market_index_missing": df["market_index_missing"],
            "day_of_week": df["date"].dt.dayofweek,
            "pickup_lat": df["pickup_lat"],
            "pickup_lon": df["pickup_lon"],
            "delivery_lat": df["delivery_lat"],
            "delivery_lon": df["delivery_lon"],
        },
        index=df.index,
    )
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    return X
