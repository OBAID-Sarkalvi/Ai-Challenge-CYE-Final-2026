# CarePulse 30-Day Hospital Readmission Prediction — Capital Youth Expo 2026 (2nd Position)

> **Achievement:** Awarded **2nd Position** in the **Capital Youth Expo 2026 — Applied AI/ML Challenge (Competition 06 · Main Event)**  
> **Team:** `PIEAS-OBAID-AHMED` (Obaid-Ur-Rehman, PIEAS)

An end-to-end, leak-free supervised machine learning pipeline predicting **30-day unplanned hospital readmission** (`readmitted_30d`) across 9,600 Q1–Q3 inpatient discharge records and 2,400 Q4 winter-surge test discharges, evaluated on **Macro-Averaged F1-Score (70%)** and **Technical Methodology & Interpretability (30%)**.

---

## Key Highlights & Results

| Model / Strategy | OOF ROC-AUC | OOF Macro-F1 (Default 0.50) | OOF Macro-F1 (Tuned Thr) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Weighted Blend (0.20 LightGBM + 0.80 CatBoost)** | **0.9064** | — | **0.7933** *(smoothed thr 0.29)* | Final selected ensemble (peak 0.7939 @ 0.30) |
| CatBoost (`depth=5, lr=0.03`) | 0.9061 | 0.7636 | 0.7934 *(thr 0.29)* | Best single model |
| Tuned LightGBM (`num_leaves=23, reg_lambda=5.0`) | 0.9011 | 0.7559 | 0.7877 *(thr 0.33)* | Strong tree diversity |
| Simple Average (LGBM + CatBoost + LogReg) | 0.9004 | — | 0.7870 | Pulled down by linear model |
| Regularized Logistic Regression (`L2, C=0.5`) | 0.8549 | — | 0.7408 *(thr 0.38)* | Linear benchmark |
| Initial Baseline LightGBM (48 features) | 0.8964 | 0.7547 | 0.7783 *(thr 0.32)* | +0.0150 Macro-F1 gained overall |

* **Validation:** 2-seed × 5-fold Stratified Cross-Validation (`seeds 42 & 142`, 10 folds per model) with all fold-dependent statistics computed strictly inside training folds.
* **Q4 Winter-Surge Test Alignment:** Predicted positive readmission rate naturally shifted from **19.12% on OOF** (`1,836 / 9,600`) to **20.96% on Q4 test** (`503 / 2,400`), matching higher Q4 respiratory and sepsis acuity without manual threshold hacks.

---

## Methodology

1. **EDA & Distribution Shift Audit**
   * Confirmed **Informative Missingness (MNAR):** patients missing `followup_scheduled_days` (16.50% of train) had a **32.07%** readmission rate vs. **14.37%** when scheduled (+17.70 pp).
   * Detected **Q4 winter-surge shift** (Emergency admissions +5.20 pp, Respiratory +4.58 pp, Infectious_Sepsis +2.58 pp; adversarial validation OOF ROC-AUC = `0.5520`).
   * Discovered **U-shaped (non-monotonic) vital sign risk curves** across blood pressure, heart rate, temperature, and blood glucose.
2. **Clinical Feature Engineering & Noise Pruning (`48 -> 34` features)**
   * Engineered 23 clinical features inside a leak-free `make_features(df, ref)` function: semantic `-1` sentinels, distance-from-normal vital deviations (`sbp_dev`, `hr_dev`, `temp_dev`, `spo2_low`, `glucose_dev`), hemodynamic/utilization interactions (`shock_index`, `los_x_comorb`, `meds_per_day`, `med_changes_ratio`, `prior_total`, `charges_per_day`), and premature-discharge flags.
   * Used held-out permutation importance to prune 14 noisy/drifting/redundant features (including `portal_registration_mins`, `admission_weekday`, and `total_billed_charges_usd`), lifting CV Macro-F1 from `0.7783` to `0.7790`.
3. **Multi-Family Ensembling & Smoothed Thresholding**
   * Simplex grid search on OOF probabilities selected **0.20 Tuned LightGBM + 0.80 CatBoost**.
   * Applied ±0.02 rolling smoothing to the OOF Macro-F1 curve to select a stable threshold (`0.29`).
4. **Interpretability (SHAP + Blend Permutation Importance)**
   * Both TreeSHAP and 5-repeat held-out permutation importance converged on acute physiological instability (`temp_dev`, `shock_index`, `hr_dev`, `sbp_dev`, `blood_glucose_mg_dl`), transitional care gaps (`followup_scheduled_days`), and chronic utilization (`length_of_stay_days`, `comorbidity_count`, `days_since_last_discharge`, `prior_inpatient_visits_12m`).

![Combined SHAP Dependence for Top 3 Vital Signs](figures/shap_vitals_dependence.png)
![Blend Permutation Importance](figures/perm_importance_blend.png)

---

## Repository Structure

```text
.
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── figures/
│   ├── perm_importance_blend.png
│   ├── shap_bar.png
│   ├── shap_beeswarm.png
│   └── shap_vitals_dependence.png
├── solution.ipynb
├── OBAID_PIEAS_OBAID_AHMED_prediction.csv
├── OBAID_PIEAS_OBAID_AHMED_TECHNICAL REPORT.pdf
├── OBAID_PIEAS_OBAID_AHMED_AI_DISCLOSURE.pdf
├── problem_statement.pdf
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook solution.ipynb
```

Run **Kernel → Restart & Run All** to reproduce all cross-validation metrics, figures, and predictions deterministically (`SEED = 42`).
