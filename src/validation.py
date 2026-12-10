"""Time-aware validation.

The validation set is Nov-Dec 2025, strictly after all labelled data
(Jan-Oct 2025). A random split would let the model see the future (and,
as the EDA shows, would hide that quote_signal flips sign month to month),
so we validate the way the model will be used: train on the past, score the
next month.

* Rolling-origin CV: for each month M in Jun..Oct, fit on everything before
  M and score M. Averages over five forward steps of different difficulty.
* Final hold-out: fit on Jan-Aug, score Sep-Oct, a two-month horizon like
  the real Nov-Dec gap.

Outlier labels (see data.label_outlier_mask) are removed from *training*
rows only. Scores are reported both on the clean test rows (the quantity a
model can actually be expected to predict) and on all rows including the
mis-keyed labels.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .metrics import regression_metrics

CV_MONTHS = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10"]
HOLDOUT_START = pd.Timestamp("2025-09-01")


def score(model_factory: Callable, train: pd.DataFrame, test: pd.DataFrame, is_outlier: pd.Series,
          drop_outliers_in_training: bool = True):
    fit_rows = train[~is_outlier[train.index]] if drop_outliers_in_training else train
    model = model_factory().fit(fit_rows)
    pred = pd.Series(model.predict(test), index=test.index)
    clean = test.index[~is_outlier[test.index]]
    res = regression_metrics(test.loc[clean, "posted_rate"], pred[clean])
    res["MAE_all_rows"] = regression_metrics(test["posted_rate"], pred)["MAE"]
    res["bias_%"] = float(np.mean(pred[clean] / test.loc[clean, "posted_rate"] - 1) * 100)
    return res, model, pred


def rolling_origin_cv(model_factory: Callable, df: pd.DataFrame, is_outlier: pd.Series, **kw) -> pd.DataFrame:
    rows = []
    for month in CV_MONTHS:
        start = pd.Timestamp(f"{month}-01")
        end = start + pd.offsets.MonthBegin(1)
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]
        res, _, _ = score(model_factory, train, test, is_outlier, **kw)
        rows.append({"test_month": month, "n_train": len(train), "n_test": len(test), **res})
    return pd.DataFrame(rows)


def holdout(model_factory: Callable, df: pd.DataFrame, is_outlier: pd.Series, **kw):
    """Returns (metrics, fitted model, predictions, train rows, test rows)."""
    train = df[df["date"] < HOLDOUT_START]
    test = df[df["date"] >= HOLDOUT_START]
    return score(model_factory, train, test, is_outlier, **kw) + (train, test)
