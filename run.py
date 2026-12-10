"""Single entry point for the freight-rate solution.

    python run.py            # everything: eda -> validate -> predict -> score -> report
    python run.py eda        # figures + reports/eda_findings.json
    python run.py validate   # rolling-origin CV, Sep-Oct hold-out, ablations
    python run.py predict    # fit on all labelled data, write the two submission files
    python run.py score      # run the provided score.py on the submission files
    python run.py report     # build report.docx from the saved results
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_clean
from src.models import LaneRateBaseline, TrendLGBM
from src.validation import holdout, rolling_origin_cv

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FINAL_MODEL = lambda: TrendLGBM()  # noqa: E731  the submitted model

CANDIDATES = {
    "baseline_lane_median": LaneRateBaseline,
    "lgbm_no_trend": lambda: TrendLGBM(use_trend=False),
    "lgbm_trend (final)": FINAL_MODEL,
}


def step_eda(data):
    from src.eda import run_eda

    findings = run_eda(data, REPORTS)
    print(f"EDA: {findings['label_outliers']} label outliers, "
          f"{findings['weight_negative']} negative weights, "
          f"unseen validation cities: {findings['unseen_cities_in_valid']}")


def step_validate(data):
    train, is_outlier = data["train"], data["is_outlier"]
    metric_cols = ["MAE", "RMSE", "MAPE_%", "MedAPE_%", "MAE_all_rows", "bias_%"]
    results = {"cv_by_month": {}, "cv_mean": {}, "holdout": {}, "ablations": {}}

    for name, factory in CANDIDATES.items():
        cv = rolling_origin_cv(factory, train, is_outlier)
        results["cv_by_month"][name] = cv.set_index("test_month")["MAE"].round(2).to_dict()
        results["cv_mean"][name] = cv[metric_cols].mean().round(3).to_dict()
        res, model, pred, fit_rows, test = holdout(factory, train, is_outlier)
        results["holdout"][name] = {k: round(v, 3) for k, v in res.items()}
        print(f"{name:24s} CV MAE {results['cv_mean'][name]['MAE']:7.2f} | hold-out {res}")
        if name == "lgbm_trend (final)":
            # How does the final model do on lanes it has never seen?
            seen = set(zip(fit_rows.pickup, fit_rows.delivery, fit_rows.equipment))
            clean = test[~is_outlier[test.index]]
            unseen = np.array([k not in seen for k in zip(clean.pickup, clean.delivery, clean.equipment)])
            err = (pred[clean.index] - clean.posted_rate).abs()
            ape = err / clean.posted_rate * 100
            results["holdout_by_lane_seen"] = {
                "seen": {"n": int((~unseen).sum()), "MAE": round(float(err[~unseen].mean()), 2), "MAPE_%": round(float(ape[~unseen].mean()), 2)},
                "unseen": {"n": int(unseen.sum()), "MAE": round(float(err[unseen].mean()), 2), "MAPE_%": round(float(ape[unseen].mean()), 2)},
            }
            results["holdout_by_month"] = {
                str(m): round(float(err[clean.date.dt.month == m].mean()), 2) for m in (9, 10)
            }

    # Ablations of the final model, each changing one decision.
    train_qs = train.assign(quote_signal=data["train_raw"]["quote_signal"])
    ablations = {
        "with quote_signal": (lambda: TrendLGBM(extra_features=["quote_signal"]), train_qs, {}),
        "no outlier removal in training": (FINAL_MODEL, train, {"drop_outliers_in_training": False}),
    }
    for name, (factory, df, kw) in ablations.items():
        cv = rolling_origin_cv(factory, df, is_outlier, **kw)
        results["ablations"][name] = {
            "cv_mean": cv[metric_cols].mean().round(3).to_dict(),
            "cv_by_month": cv.set_index("test_month")["MAE"].round(2).to_dict(),
        }
        print(f"ablation {name:32s} CV MAE {results['ablations'][name]['cv_mean']['MAE']:.2f}  by month {results['ablations'][name]['cv_by_month']}")

    # Random-split comparison: how optimistic would a shuffled K-fold have been?
    rng = np.random.default_rng(0)
    shuffled = train.iloc[rng.permutation(len(train))]
    cut = int(0.8 * len(shuffled))
    for name, factory, df in (("final", FINAL_MODEL, train), ("with quote_signal", lambda: TrendLGBM(extra_features=["quote_signal"]), train_qs)):
        tr_rows = df.loc[shuffled.index[:cut]]
        te_rows = df.loc[shuffled.index[cut:]]
        model = factory().fit(tr_rows[~is_outlier[tr_rows.index]])
        te_clean = te_rows[~is_outlier[te_rows.index]]
        mae = float(np.mean(np.abs(model.predict(te_clean) - te_clean.posted_rate)))
        results.setdefault("random_split_MAE", {})[name] = round(mae, 2)
    print("random 80/20 split MAE (optimistic, for comparison only):", results["random_split_MAE"])

    (REPORTS / "validation_results.json").write_text(json.dumps(results, indent=2))


def step_predict(data):
    train, is_outlier = data["train"], data["is_outlier"]
    model = FINAL_MODEL().fit(train[~is_outlier])

    valid = data["valid"]
    template = pd.read_csv(ROOT / "data" / "validation_predictions_template.csv")
    preds = pd.Series(model.predict(valid), index=valid["load_id"])
    template["predicted_rate"] = template["load_id"].map(preds).round(2)
    assert template["predicted_rate"].notna().all() and len(template) == 12_000
    template[["load_id", "predicted_rate"]].to_csv(ROOT / "validation_predictions.csv", index=False)

    dec_raw = data["december_raw"].copy()
    dec_raw["predicted_rate"] = np.round(model.predict(data["december"]), 2)
    dec_raw["date"] = dec_raw["date"].dt.strftime("%Y-%m-%d")
    dec_raw.to_csv(ROOT / "data" / "december_chart_inputs.csv", index=False)

    info = {
        "trend_slope_log_per_month": model.slope_,
        "trend_%_per_month": (np.exp(model.slope_) - 1) * 100,
        "n_training_rows": int((~is_outlier).sum()),
        "feature_importance_gain_share": model.feature_importance().round(4).to_dict(),
        "validation_prediction_summary": template["predicted_rate"].describe().round(2).to_dict(),
        "december": dec_raw[["date", "predicted_rate"]].assign(
            market_index_used=data["december"]["market_index"].round(4).to_numpy()
        ).to_dict("records"),
    }
    (REPORTS / "final_model.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"Wrote validation_predictions.csv and data/december_chart_inputs.csv "
          f"(trend {info['trend_%_per_month']:.2f}%/month; December range "
          f"${dec_raw.predicted_rate.min():.0f}-${dec_raw.predicted_rate.max():.0f})")


def step_score(_data=None):
    subprocess.run(
        [sys.executable, "score.py", "--predictions", "validation_predictions.csv",
         "--december-predictions", "data/december_chart_inputs.csv"],
        cwd=ROOT, check=True,
    )


def step_report(_data=None):
    from src.report import build_report

    build_report(ROOT)


STEPS = {"eda": step_eda, "validate": step_validate, "predict": step_predict,
         "score": step_score, "report": step_report}

if __name__ == "__main__":
    REPORTS.mkdir(exist_ok=True)
    wanted = sys.argv[1:] or list(STEPS)
    data = load_clean() if set(wanted) & {"eda", "validate", "predict"} else None
    for step in wanted:
        print(f"== {step} ==")
        STEPS[step](data)
