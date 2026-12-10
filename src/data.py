"""Loading and cleaning of the freight data.

Every cleaning rule here was motivated by something found in the EDA
(see the README and report.docx). Rules that touch the *features* are applied
identically to training, hold-out, validation and December rows. The one
rule that touches the *target* (outlier removal) is only ever applied to
rows used for fitting, never to rows used for scoring.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Rate-per-mile relative to its lane reference (see label_outlier_mask)
# outside this band is treated as a mis-keyed label. In the EDA the bulk of
# loads sits between 0.8x and 1.2x, nothing at all lies in 0.6x-0.8x or
# 1.2x-2.0x, and ~1.4% of rows sit far outside (0.15x-0.6x or 2x-5.5x).
OUTLIER_LOW, OUTLIER_HIGH = 0.7, 1.3  # midpoints of the empty gaps

# quote_signal is deliberately NOT used: its correlation with the rate flips
# sign from month to month and is ~0 in Nov-Dec (see the README and report.docx).
DROPPED_COLUMNS = ["quote_signal"]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA_DIR / "validation.csv", parse_dates=["date"])
    december = pd.read_csv(DATA_DIR / "december_chart_inputs.csv", parse_dates=["date"])
    return train, valid, december


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per calendar day across all loads that carry one.

    market_index is a market-wide daily signal (within-day std ~0.025 against
    a between-day std of ~0.17, with a clear 7-day cycle), so the daily mean
    of the *feature* across all loads on a day is a good estimate for any
    load on that day. Only the feature is used, never the target, so this is
    not leakage; it is the same information a pricing desk would see that day.
    """
    stacked = pd.concat([f[["date", "market_index"]] for f in frames if "market_index" in f])
    return stacked.groupby("date")["market_index"].mean()


def city_lookup(*frames: pd.DataFrame) -> pd.DataFrame:
    """(lat, lon) per city. The EDA confirmed each city has exactly one pair."""
    parts = []
    for f in frames:
        for end in ("pickup", "delivery"):
            if f"{end}_lat" in f:
                cols = [end, f"{end}_lat", f"{end}_lon"]
                parts.append(f[cols].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).groupby("city")[["lat", "lon"]].first()


def clean_features(df: pd.DataFrame, daily_mi: pd.Series, cities: pd.DataFrame) -> pd.DataFrame:
    """Feature-side fixes, safe to apply to any split."""
    out = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df])

    # Weight: ~0.6% negative values whose magnitudes match the positive
    # distribution and whose rates are normal -> a sign error, so take abs().
    # ~0.6% missing -> left as NaN (LightGBM learns where to send missing
    # values) plus an explicit flag.
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()

    # Coordinates: the December chart rows have none, so fill from the city
    # lookup built from the other files.
    for end in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            col = f"{end}_{axis}"
            if col not in out:
                out[col] = out[end].map(cities[axis])

    # market_index: ~0.8% missing in train/validation and entirely absent for
    # the December chart rows. Fill with that day's market-wide mean.
    if "market_index" not in out:
        out["market_index"] = np.nan
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(out["date"].map(daily_mi))
    return out


def lane_reference_ratio(train: pd.DataFrame) -> pd.Series:
    """Each load's rate-per-mile divided by a robust reference for its lane.

    Reference = median for the same lane x equipment when that group has at
    least 3 loads. With only 1-2 loads the median is itself pulled by an
    outlier (a pair with one 3x label puts both rows at 0.5x / 1.5x), so we
    fall back to the lane median across equipment types, rescaled by the
    equipment's overall price level. Lanes with fewer than 3 loads in total
    get NaN (no reliable reference).
    """
    rpm = train["posted_rate"] / train["distance"]
    lane = train["pickup"] + ">" + train["delivery"]
    by_lane_eq = [lane, train["equipment"]]
    med = rpm.groupby(by_lane_eq).transform("median")
    cnt = rpm.groupby(by_lane_eq).transform("size")
    equip_factor = rpm.groupby(train["equipment"]).transform("median") / rpm.median()
    lane_med = (rpm / equip_factor).groupby(lane).transform("median") * equip_factor
    lane_cnt = rpm.groupby(lane).transform("size")
    reference = med.where(cnt >= 3, lane_med.where(lane_cnt >= 3))
    return rpm / reference


def label_outlier_mask(train: pd.DataFrame) -> pd.Series:
    """True for rows whose posted_rate looks mis-keyed (rows without a reference are kept)."""
    ratio = lane_reference_ratio(train)
    return (ratio < OUTLIER_LOW) | (ratio > OUTLIER_HIGH)


def load_clean() -> dict[str, pd.DataFrame | pd.Series]:
    """Everything the pipeline needs, cleaned consistently."""
    train, valid, december = load_raw()
    daily_mi = daily_market_index(train, valid)
    cities = city_lookup(train, valid)
    train_c = clean_features(train, daily_mi, cities)
    return {
        "train_raw": train,
        "valid_raw": valid,
        "december_raw": december,
        "train": train_c,
        "valid": clean_features(valid, daily_mi, cities),
        "december": clean_features(december, daily_mi, cities),
        "is_outlier": label_outlier_mask(train_c),
        "daily_mi": daily_mi,
    }
