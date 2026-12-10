"""Models with a common fit(df) / predict(df) interface.

All models are fitted on a dataframe containing `posted_rate` and predict a
dollar rate for each row of another dataframe.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import (
    base_features,
    estimate_monthly_trend,
    lane_encodings,
    log_rpm,
    months_since_start,
)


class LaneRateBaseline:
    """Median rate-per-mile for the lane x equipment, times distance.

    Falls back to pickup x equipment, then equipment, when a lane is unseen.
    This is roughly how a broker prices by hand, so it is the bar to beat.
    """

    name = "Baseline: lane x equipment median rate-per-mile"

    def fit(self, df: pd.DataFrame) -> "LaneRateBaseline":
        d = df.assign(rpm=df["posted_rate"] / df["distance"])
        self.lane = d.groupby(["pickup", "delivery", "equipment"])["rpm"].median()
        self.origin = d.groupby(["pickup", "equipment"])["rpm"].median()
        self.equip = d.groupby("equipment")["rpm"].median()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        lane = pd.MultiIndex.from_frame(df[["pickup", "delivery", "equipment"]])
        origin = pd.MultiIndex.from_frame(df[["pickup", "equipment"]])
        rpm = pd.Series(self.lane.reindex(lane).to_numpy(), index=df.index)
        rpm = rpm.fillna(pd.Series(self.origin.reindex(origin).to_numpy(), index=df.index))
        rpm = rpm.fillna(df["equipment"].map(self.equip))
        return (rpm * df["distance"]).to_numpy()


LGB_PARAMS = dict(
    objective="regression",
    learning_rate=0.05,
    n_estimators=400,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    random_state=42,
)


class TrendLGBM:
    """LightGBM on de-trended log(rate per mile), with lane encodings.

    target  = log(posted_rate / distance) - slope * months_since_jan
    predict = distance * exp(model(x) + slope * months_since_jan)

    Working in log rate-per-mile makes effects multiplicative (a 10% market
    move is 10% on every lane) and keeps long and short hauls on one scale.
    Set `use_trend=False` for the ablation without the time trend.
    """

    def __init__(self, use_trend: bool = True, extra_features: list[str] | None = None, **params):
        self.use_trend = use_trend
        self.extra_features = extra_features or []
        self.params = {**LGB_PARAMS, **params}
        self.name = "LightGBM + lane encodings" + (" + trend" if use_trend else " (no trend)")

    def _matrix(self, df: pd.DataFrame, enc: pd.DataFrame) -> pd.DataFrame:
        X = base_features(df).join(enc)
        for col in self.extra_features:
            X[col] = df[col]
        return X

    def fit(self, df: pd.DataFrame) -> "TrendLGBM":
        df = df.sort_values("date")
        self.slope_ = estimate_monthly_trend(df) if self.use_trend else 0.0
        self.target_ = log_rpm(df) - self.slope_ * months_since_start(df)
        self.fit_df_ = df
        enc = lane_encodings(df, self.target_, df, out_of_fold=True)
        X = self._matrix(df, enc)
        self.model_ = lgb.LGBMRegressor(**self.params).fit(X, self.target_)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        enc = lane_encodings(self.fit_df_, self.target_, df, out_of_fold=False)
        X = self._matrix(df, enc)
        log_rate = self.model_.predict(X) + self.slope_ * months_since_start(df)
        return np.exp(log_rate) * df["distance"].to_numpy()

    def feature_importance(self) -> pd.Series:
        gain = self.model_.booster_.feature_importance("gain")
        imp = pd.Series(gain, index=self.model_.feature_name_)
        return (imp / imp.sum()).sort_values(ascending=False)
