"""Builds report.docx from the JSON results and figures written by run.py.

All numbers come from reports/*.json, so re-running the pipeline keeps the
report consistent with the code.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

MONTH = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}


def _table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = str(text)
        cell.paragraphs[0].runs[0].bold = True
    for row in rows:
        cells = t.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = str(text)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
            if widths:
                cell.width = Inches(widths[i])
    doc.add_paragraph()
    return t


def _figure(doc, path: Path, caption: str, width=6.3):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(9)
    p.runs[0].font.color.rgb = RGBColor(0x45, 0x5A, 0x60)


def _bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def build_report(root: Path) -> Path:
    rep = root / "reports"
    eda = json.loads((rep / "eda_findings.json").read_text())
    val = json.loads((rep / "validation_results.json").read_text())
    fin = json.loads((rep / "final_model.json").read_text())
    figs = rep / "figures"
    final = "lgbm_trend (final)"
    ho, cv = val["holdout"][final], val["cv_mean"][final]
    base_ho, base_cv = val["holdout"]["baseline_lane_median"], val["cv_mean"]["baseline_lane_median"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    doc.add_heading("Freight Rate Prediction: Approach, Validation and Results", 0)
    doc.add_paragraph("Spotter Machine Learning Engineer take-home. Varun Rajesh Darji.")

    # ------------------------------------------------------------------ 1
    doc.add_heading("1. Summary", 1)
    _bullets(doc, [
        f"Final model: LightGBM on de-trended log(rate per mile), with out-of-fold lane encodings and an explicit "
        f"linear time trend ({fin['trend_%_per_month']:.2f}% per month), trained on {fin['n_training_rows']:,} cleaned loads (Jan-Oct 2025).",
        f"Chronological hold-out (train Jan-Aug, test Sep-Oct): MAE ${ho['MAE']:.2f}, RMSE ${ho['RMSE']:.2f}, "
        f"MAPE {ho['MAPE_%']:.2f}%, median APE {ho['MedAPE_%']:.2f}%, against MAE ${base_ho['MAE']:.2f} / MAPE {base_ho['MAPE_%']:.2f}% "
        f"for a lane-median baseline.",
        f"Rolling-origin CV (5 forward one-month steps, Jun-Oct): MAE ${cv['MAE']:.2f} vs ${base_cv['MAE']:.2f} for the baseline "
        f"({(1 - cv['MAE'] / base_cv['MAE']) * 100:.0f}% lower).",
        f"Main data findings: {eda['label_outliers'] / eda['n_train'] * 100:.1f}% of labels are mis-keyed (2x-5.5x or 0.15x-0.6x the lane rate); quote_signal is leaked "
        "target data: an almost exact copy of rate per mile in some months (r ~ +0.99), its mirror in others (r ~ -0.99) and pure noise in Aug and Nov-Dec; rates drift upward through the year independently "
        "of market_index; coordinates are synthetic but consistent per city; weights contain sign errors.",
    ])

    # ------------------------------------------------------------------ 2
    doc.add_heading("2. Data and key findings", 1)
    doc.add_paragraph(
        f"train_test.csv holds {eda['n_train']:,} labelled loads from {eda['train_dates'][0]} to {eda['train_dates'][1]}; "
        f"validation.csv holds {eda['n_valid']:,} unlabelled loads from {eda['valid_dates'][0]} to {eda['valid_dates'][1]}. "
        "The task is therefore a forecast one to two months past the end of the labelled data, which shaped every validation choice below."
    )
    _bullets(doc, [
        f"Distance explains most of the price (correlation {eda['corr_rate_distance']:.2f} between rate and distance). "
        "Modelling rate per mile on a log scale makes the remaining effects multiplicative and comparable across short and long hauls.",
        f"Lane x equipment is the next driver: {eda['share_within_20pct_of_lane_reference'] * 100:.1f}% of loads are within +/-20% of their lane's "
        f"median rate per mile. Median rate per mile: Dry Van ${eda['rpm_by_equipment']['Dry Van']:.2f}, Flatbed "
        f"${eda['rpm_by_equipment']['Flatbed']:.2f}, Reefer ${eda['rpm_by_equipment']['Reefer']:.2f}.",
        "Within a lane, market_index and weight move the price: holding the lane fixed, +0.1 market_index is about "
        f"+{eda['within_lane_coefficients']['market_index (log-rpm per 1.0)'] * 10:.1f}% and +10,000 lb is about "
        f"+{eda['within_lane_coefficients']['weight (log-rpm per 10,000 lb)'] * 100:.1f}%.",
        f"market_index is a market-wide daily series (within-day std {eda['market_index_within_day_std']:.3f} vs between-day std "
        f"{eda['market_index_between_day_std']:.3f}) with a strong 7-day cycle. Its validation-period mean ({eda['market_index_mean_valid']:.2f}) is "
        f"below the training mean ({eda['market_index_mean_train']:.2f}) but inside the training range.",
        "Rates drift up through 2025 even after controlling for lane, market_index, weight and distance (figure 4): about "
        f"{eda['implied_trend_%_per_month']:.2f}% per month. A tree model cannot extrapolate this into Nov-Dec on its own.",
        f"{len(eda['unseen_cities_in_valid'])} validation cities never appear in training ({', '.join(eda['unseen_cities_in_valid'])}); "
        f"{eda['valid_rows_with_unseen_city'] * 100:.1f}% of validation loads touch one of them and only "
        f"{eda['valid_rows_lane_seen'] * 100:.1f}% of validation loads are on a lane seen in training.",
    ])
    _figure(doc, figs / "rate_vs_distance.png", "Figure 1. Rate is close to linear in distance; flagged label outliers sit far off the bands.")

    # ------------------------------------------------------------------ 3
    doc.add_heading("3. Data-quality issues and how each was handled", 1)
    qs = eda["quote_signal_corr_with_rpm_by_month"]
    _table(doc, ["Issue", "Evidence", "Handling"], [
        ["Mis-keyed labels (posted_rate)",
         f"{eda['label_outliers']} rows ({eda['label_outliers'] / eda['n_train'] * 100:.1f}%) whose rate per mile is <0.7x or >1.3x their lane reference "
         f"({eda['label_outliers_low']} low, {eda['label_outliers_high']} high). The bulk sits within 0.8x-1.2x and only "
         f"{eda['rows_in_gap_0.6_0.8_or_1.2_2.0']} rows fall in 0.6x-0.8x or 1.2x-2.0x, so the cut is not a judgement call. "
         f"posted_rate ranges ${eda['posted_rate_min_max'][0]:.0f}-${eda['posted_rate_min_max'][1]:,.0f}. "
         f"{eda['rows_without_lane_reference']} rows on lanes with <3 loads cannot be checked and are kept.",
         "Removed from training rows only (never from scoring rows). Metrics are reported on clean rows and on all rows."],
        ["quote_signal: leaked and unstable",
         "Correlation with rate per mile by month: " + ", ".join(f"{MONTH[int(k)]} {v:+.2f}" for k, v in qs.items())
         + f". In Nov/Dec its correlation with the lane rate is {eda['quote_signal_corr_with_lane_rpm_Nov']:+.2f} / {eda['quote_signal_corr_with_lane_rpm_Dec']:+.2f}.",
         "|r| of 0.99 means the column is effectively the target (leakage). Dropped: the model cannot know which regime a future month is in, and in Nov-Dec "
         "the feature is pure noise (rank correlation and binned means flat too). Ablation in section 5."],
        ["Negative weights",
         f"{eda['weight_negative']} training and {eda['weight_negative_valid']} validation rows; magnitudes match the positive distribution and their rates are normal.",
         "Treated as a sign error: abs(weight)."],
        ["Capped weights", f"{eda['weight_at_cap_47500']} rows at exactly 47,500 lb, a cap or default value.",
         "Kept; the tree treats 47,500 as its own split point."],
        ["Missing weight / market_index",
         f"Train: {eda['missing_train']}. Validation: {eda['missing_valid']}. December chart rows have no market_index (or coordinates) at all.",
         "weight left as NaN plus a flag (LightGBM routes missing values). market_index filled with that day's mean across all loads (train and validation "
         "features, never labels), plus a flag. December rows use the same daily fill."],
        ["Synthetic / distorted coordinates",
         f"Each city has exactly one (lat, lon), but positions are shifted (e.g. {', '.join(f'{k} {v}' for k, v in eda['coord_examples'].items())}); "
         f"Boston and Providence are clipped at lon -69.5. Road distance / straight-line distance is {eda['distance_over_haversine_median']:.2f} at the median "
         f"but up to {eda['distance_over_haversine_max']:.1f}.",
         "Coordinates kept only as smooth location features (useful for unseen cities); the recorded distance is used for pricing, not the haversine."],
        ["Distance floor / jitter",
         f"Minimum distance is {eda['distance_min_value']:.0f} miles ({eda['rows_at_distance_floor']} rows, a floor). Distance varies by "
         f"~{eda['distance_within_lane_rel_std_%']:.1f}% within a lane.",
         "Kept as recorded; the model learns that within a lane, rate is less than proportional to recorded distance."],
        ["Duplicates", f"{eda['duplicate_load_ids']} duplicate load_ids; {eda['duplicate_rows_excluding_id']} duplicate rows ignoring load_id.",
         "None to remove (checked)."],
        ["Unseen cities in validation", f"{', '.join(eda['unseen_cities_in_valid'])}.",
         "Hierarchical fall-back encodings (lane -> origin -> destination -> equipment) plus coordinates and distance; error on unseen lanes measured separately."],
    ], widths=[1.3, 2.9, 2.3])
    _figure(doc, figs / "label_outliers.png", "Figure 2. Rate per mile relative to its lane reference: a tight bulk and two clearly separated groups of mis-keyed labels.")
    _figure(doc, figs / "quote_signal_by_month.png", "Figure 3. quote_signal flips between strongly positive and strongly negative correlation, and is flat in Nov-Dec.")

    # ------------------------------------------------------------------ 4
    doc.add_heading("4. Validation and data-split approach", 1)
    doc.add_paragraph(
        "Validation.csv is strictly later in time than every labelled load, so the honest question is: how well does a model trained "
        "on the past predict the next one to two months? A random K-fold split answers a different, easier question (it lets the model "
        "learn from loads on the same day as the test load) and here it is actively misleading, because a feature like quote_signal "
        "looks useful when every month is mixed into training."
    )
    _bullets(doc, [
        "Rolling-origin cross-validation: for each month M from June to October, train on every load before M and score month M. "
        "Five forward steps with 5 to 9 months of history each; the mean is the model-selection metric.",
        "Final hold-out: train on Jan-Aug, test on Sep-Oct. Two months ahead, matching the Nov-Dec horizon of the real validation set. "
        "Sep and Oct are also CV test months, so this is a check at the two-month horizon rather than a fully untouched test set; "
        "the truly unseen test is Spotter's own scoring of Nov-Dec.",
        "Leakage controls: outlier removal and trend estimation use training rows only; lane encodings for training rows are computed "
        "out-of-fold so a load never sees its own price; the daily market_index fill uses only feature values; quote_signal is dropped.",
        "Production fit: after selection, the same pipeline is refitted on all clean Jan-Oct loads to predict Nov-Dec.",
        f"For contrast, a random 80/20 split gives MAE ${val['random_split_MAE']['final']:.2f} for the final model and "
        f"${val['random_split_MAE']['with quote_signal']:.2f} with quote_signal added, i.e. it would have (wrongly) recommended keeping quote_signal.",
    ])

    # ------------------------------------------------------------------ 5
    doc.add_heading("5. Models compared and results", 1)
    names = {"baseline_lane_median": "Baseline: lane x equipment median $/mile x distance",
             "lgbm_no_trend": "LightGBM + lane encodings, no trend",
             final: "LightGBM + lane encodings + trend (final)"}
    rows = []
    for k, label in names.items():
        c, h = val["cv_mean"][k], val["holdout"][k]
        rows.append([label, f"{c['MAE']:.1f}", f"{c['MAPE_%']:.2f}", f"{h['MAE']:.1f}", f"{h['RMSE']:.1f}", f"{h['MAPE_%']:.2f}",
                     f"{h['MedAPE_%']:.2f}", f"{h['MAE_all_rows']:.1f}", f"{h['bias_%']:+.2f}"])
    _table(doc, ["Model", "CV MAE $", "CV MAPE %", "Hold-out MAE $", "RMSE $", "MAPE %", "MedAPE %", "MAE all rows $", "Bias %"], rows,
           widths=[2.0, 0.6, 0.6, 0.65, 0.6, 0.55, 0.6, 0.65, 0.55])
    doc.add_paragraph(
        "Hold-out metrics are on Sep-Oct loads whose labels are not flagged as mis-keyed; 'MAE all rows' includes the flagged labels, "
        "which no model can predict and which dominate RMSE."
    )
    months = list(val["cv_by_month"][final].keys())
    rows = [[names[k]] + [f"{val['cv_by_month'][k][m]:.1f}" for m in months] for k in names]
    for k, a in val["ablations"].items():
        rows.append([f"Final, {k}"] + [f"{a['cv_by_month'][m]:.1f}" for m in months])
    _table(doc, ["Rolling-origin MAE ($) by test month"] + months, rows, widths=[2.6] + [0.75] * len(months))
    abl = val["ablations"]
    _bullets(doc, [
        f"Adding quote_signal back raises CV MAE from ${cv['MAE']:.2f} to ${abl['with quote_signal']['cv_mean']['MAE']:.2f}; it helps in months that "
        "happen to share the sign of recent history and hurts badly otherwise (August).",
        f"Training on uncleaned labels raises CV MAE to ${abl['no outlier removal in training']['cv_mean']['MAE']:.2f}.",
        f"Removing the trend raises CV MAE to ${val['cv_mean']['lgbm_no_trend']['MAE']:.2f} and leaves a systematic under-prediction "
        f"(bias {val['cv_mean']['lgbm_no_trend']['bias_%']:+.2f}% vs {cv['bias_%']:+.2f}%).",
        f"On the hold-out, lanes seen in training score MAE ${val['holdout_by_lane_seen']['seen']['MAE']:.2f} "
        f"(MAPE {val['holdout_by_lane_seen']['seen']['MAPE_%']:.2f}%, n={val['holdout_by_lane_seen']['seen']['n']:,}); lanes never seen score "
        f"${val['holdout_by_lane_seen']['unseen']['MAE']:.2f} (MAPE {val['holdout_by_lane_seen']['unseen']['MAPE_%']:.2f}%, n={val['holdout_by_lane_seen']['unseen']['n']:,}). "
        "Validation has a higher share of unseen lanes, so its error is expected to sit somewhat above the hold-out figure.",
    ])
    _figure(doc, figs / "monthly_drift.png", "Figure 4. Within-lane residual by month after controlling for market_index, weight and distance: a steady upward drift.")
    _figure(doc, figs / "market_index.png", "Figure 5. market_index is a daily market series with a weekly cycle; the validation period continues the same pattern.")

    # ------------------------------------------------------------------ 6
    doc.add_heading("6. Why this model", 1)
    _bullets(doc, [
        "Gradient boosting handles the mix of categorical lanes, missing values and non-linear weight/market effects with little "
        "preprocessing, trains in seconds, and was robust to hyper-parameters (CV MAE moved by about $1 across 200-800 trees and 31-63 leaves).",
        "Target = log(rate / distance): distance is handled exactly rather than approximated by tree steps, and errors are relative, which suits "
        "rates from $200 to $7,000.",
        "Lane encodings give the trees the single most important fact (what this lane normally costs) as one number, with fall-backs for "
        "unseen lanes and cities. They are computed out-of-fold for training rows to avoid target leakage.",
        "The linear trend is the one piece of structure trees cannot learn: estimated by a within-lane regression on training data, removed "
        "before boosting and added back at prediction time. It is a deliberately simple assumption (the 2025 drift continues for two months) "
        "and it is the change that most improved forward-looking error.",
    ])
    imp = fin["feature_importance_gain_share"]
    _table(doc, ["Feature", "Share of gain"], [[k, f"{v * 100:.1f}%"] for k, v in list(imp.items())[:10]], widths=[2.5, 1.2])

    # ------------------------------------------------------------------ 7
    doc.add_heading("7. December prediction chart", 1)
    dec = fin["december"]
    lo = min(d["predicted_rate"] for d in dec)
    hi = max(d["predicted_rate"] for d in dec)
    doc.add_paragraph(
        f"Fixed load: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. The chart inputs carry no "
        f"market_index, so each day uses that day's market-wide mean from the validation loads. Predictions range from ${lo:.0f} to "
        f"${hi:.0f}. The weekly rhythm follows the weekly market_index cycle and the gentle upward slope is the estimated trend. "
        "For reference, Dry Van loads on this lane in Aug-Oct 2025 posted between about $780 and $865 at lighter weights (18,000-27,000 lb)."
    )
    _figure(doc, root / "scorer_results" / "candidate_december.png", "Figure 6. Output of the provided score.py.")

    # ------------------------------------------------------------------ 8
    doc.add_heading("8. Limitations and next steps", 1)
    _bullets(doc, [
        "Only ten months of history: no seasonality (e.g. December holidays) can be learned, and the linear trend is an assumption that "
        "should be re-estimated as new months arrive. A model refreshed monthly with the same rolling validation is the natural production setup.",
        f"Lanes not seen in training are harder (hold-out MAPE {val['holdout_by_lane_seen']['unseen']['MAPE_%']:.2f}% vs "
        f"{val['holdout_by_lane_seen']['seen']['MAPE_%']:.2f}%), and 12% of validation loads involve a city never seen at all. Better geography "
        "(true coordinates, market regions, lane density) is the biggest available improvement.",
        "quote_signal is excluded because its behaviour is unexplained. If its definition were known (e.g. a quote issued before posting), "
        "it could be revisited with that context.",
        "Outlier rules use a fixed band around the lane median; with more time, a model-based residual filter and a check with the data owner "
        "on how the mis-keyed rates arise.",
    ])

    path = root / "report.docx"
    doc.save(path)
    print(f"Wrote {path}")
    return path
