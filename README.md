# Freight Rate Prediction Challenge: solution

This predicts `posted_rate` for 12,000 loads in Nov–Dec 2025, using 48,000 labelled loads from Jan–Oct 2025.

**Final model:** LightGBM on de-trended `log(rate per mile)`, with out-of-fold lane encodings and an explicit linear time trend of 0.64% per month.

| Chronological hold-out (train Jan–Aug, test Sep–Oct) | MAE | RMSE | MAPE | Median APE |
|---|---|---|---|---|
| Baseline: lane × equipment median $/mile × distance | $86.6 | $129.0 | 3.70% | 3.06% |
| LightGBM + lane encodings (no trend) | $115.9 | $149.2 | 4.87% | 4.72% |
| **LightGBM + lane encodings + trend (final)** | **$48.6** | **$74.1** | **2.03%** | **1.64%** |

Rolling-origin CV (train on all months before M, test on M, for M = Jun…Oct): mean MAE **$52.3** for the final model vs **$103.7** for the baseline.
Hold-out metrics exclude the ~1.4% of test labels flagged as mis-keyed. `reports/validation_results.json` also has the all-rows numbers. The full write-up is in [report.docx](report.docx), and the original task instructions are in [ASSIGNMENT.md](ASSIGNMENT.md).

## How to run

Python 3.12 was used (3.10+ should work).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python run.py            # eda -> validate -> predict -> score -> report (about 3 minutes on a laptop)
```

**Data.** Spotter's assessment data is not redistributed in this repository. Before running, copy the files from the assessment pack into `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv` and `december_chart_inputs.csv`. The completed `data/december_chart_inputs.csv` (with `predicted_rate` filled in) is included as a submission output.

Each step can also be run on its own: `python run.py eda | validate | predict | score | report`.

Outputs:

| File | What it is |
|---|---|
| `validation_predictions.csv` | Submission: `load_id,predicted_rate` for all 12,000 validation loads |
| `data/december_chart_inputs.csv` | The 31 December rows with `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | Chart produced by the provided `score.py` |
| `report.docx` | Report: data quality, split/validation approach, results, December chart |
| `reports/eda_findings.json`, `reports/figures/` | Every EDA number and figure used in the report |
| `reports/validation_results.json` | CV by month, hold-out, ablations, random-split comparison |
| `reports/final_model.json` | Trend slope, feature importance, December values |

Results are deterministic (fixed seeds), so a re-run reproduces the same files.

## Code layout

```
run.py              single entry point (steps above)
src/data.py         loading, feature cleaning, label-outlier rule, daily market_index fill
src/features.py     lane encodings (out-of-fold), time-trend estimate, feature matrix
src/models.py       LaneRateBaseline and TrendLGBM (the final model)
src/validation.py   rolling-origin CV and the Sep–Oct hold-out
src/metrics.py      MAE / RMSE / MAPE / median APE
src/eda.py          EDA figures and findings
src/report.py       builds report.docx from the saved results
score.py            provided scorer (unchanged)
```

## Approach in brief

**Data-quality issues and fixes**

- **Mis-keyed labels:** 672 rows (1.4%) have a rate per mile of 0.15–0.6× or 2–5.5× their lane's normal level. Nothing lies between those groups and the 0.8–1.2× bulk. These rows are removed from training only; they are never dropped from scoring.
- **`quote_signal` is leaked target data, and unreliable:** in Jan–Mar, Jun and Sep it is almost an exact copy of rate per mile (r ≈ +0.99). In Apr, May, Jul and Oct it is a mirror image (r ≈ −0.99). In Aug and in Nov–Dec it is pure noise (r ≈ 0, even rank-wise). It is dropped. A random split would have recommended keeping it.
- **Negative weights** (292 train, 145 validation) are sign errors, so `abs()` is applied. 1,191 weights sit at a 47,500 lb cap. Missing weights stay as NaN, plus a flag.
- **Missing `market_index`** (374 train, 249 validation, and all of the December rows) is filled with that day's mean across all loads. This is a market-wide daily series, and the fill uses only feature values, never labels.
- **Coordinates are synthetic.** Each city has exactly one consistent pair, but the positions are shifted (for example, Los Angeles sits at 28.6°N) and some are clipped at −69.5° longitude. They serve only as location features; recorded distance is used for pricing.
- **Unseen cities and lanes:** 8 cities in validation never appear in training, and 12% of validation loads touch one of them. Hierarchical fall-back encodings handle these (lane → origin → destination → equipment), helped by coordinates.
- **Duplicates:** none were found.

**Validation:** validation.csv is strictly later than all labelled data, so every split trains on the past and tests on the future. Rolling-origin CV is used for model selection. Sep–Oct is a two-month-ahead hold-out, the same horizon as Nov–Dec. Leakage controls:

- outlier removal and the trend use training rows only;
- lane target encodings are computed out-of-fold;
- `quote_signal` is dropped.

**Model:**

- The target is `log(posted_rate / distance)`, so effects are multiplicative and comparable across short and long hauls.
- Trees cannot extrapolate time, so a within-lane linear regression estimates an upward drift of 0.64% per month after controlling for market_index, weight and distance. The drift is removed before boosting and added back at prediction time.
- LightGBM then models the rest: the lane encodings, distance, weight, market_index, equipment, coordinates and day of week.

**December chart:** Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb. The chart inputs have no market_index, so each day uses that day's market-wide mean from validation.csv. Predictions run from $837 to $859, with a weekly rhythm (the market_index cycle) and a gentle upward trend.
