# Auto Insurance Claims Study — Data Science & Analytics

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-orange.svg)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-red.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

An end-to-end **Data Science & Analytics** project analyzing **2,500 auto insurance claims** across 10 U.S. states (2024–2025). The project covers the full analytics lifecycle: **Data Cleaning → Exploratory Visualization → Statistical Analysis → Predictive Modeling (Fraud Detection & Claim Amount Prediction) → Interactive Dashboard Creation**.

> **Dataset Note:** Reproducible synthetic dataset modeled after standard public/Kaggle auto insurance claims schemas, generated via `src/generate_dataset.py` with realistic domain correlations and intentional raw data quality defects (missing values, `?` placeholders, duplicates, invalid numeric values, mixed date formats, casing inconsistencies, and total-claim mismatches).

---

## Executive Dashboard Preview

![Executive Dashboard Preview](outputs/screenshots/04_dashboard_preview.png)

- **Interactive Streamlit App:** `streamlit run dashboard/app.py` (includes sidebar filters, live fraud/cost estimator, and CSV export)
- **Offline Interactive HTML Dashboard:** Open [`dashboard/interactive_dashboard.html`](dashboard/interactive_dashboard.html) directly in any browser (zero server required)

---

## Key Highlights & Results

| Metric | Value |
|---|---|
| Raw Dataset | `2,545 rows × 32 columns` |
| Cleaned Dataset | `2,500 rows × 45 columns` (`0` nulls, `0` duplicates) |
| Total Claims Payout | `$98,452,339.96` (avg `$39,380.94` / median `$37,495.95`) |
| Fraud Rate | `35.64%` (`891` claims, `$43.56M` flagged payout) |
| Best Fraud Classifier | **Logistic Regression** — **ROC-AUC `0.741`** (5-fold CV `0.715 ± 0.025`) |
| Best Claim Amount Regressor | **Gradient Boosting** — **R² `0.951`**, MAE **`$4,021`**, RMSE **`$5,108`** (no leakage) |

### 1. Data Cleaning Summary
- Removed **45** exact duplicate records
- Replaced **928** `'?'` placeholder tokens and imputed **657** raw missing cells using domain-aware strategies (e.g., `collision_type = "Not Applicable"` for Vehicle Theft / Parked Car)
- Fixed **10** invalid ages (`<18` or `>90`), **8** negative annual premiums, and **22** mismatched `total_claim_amount` totals
- Standardized text casing/whitespace, unified mixed date formats (`YYYY-MM-DD` and `MM/DD/YYYY`), and corrected `"Suburu" → "Subaru"`
- Flagged **10** IQR outliers (fence: `$113,601.44`) and Winsorized **13** extreme typo claims at the 99.5th percentile (`$75,994.87`)
- Engineered **13** new analytical features (`vehicle_age`, `claim_to_premium_ratio`, `incident_year_month`, `is_weekend`, `is_late_night`, `age_group`, `tenure_group`, etc.)

![Data Cleaning Summary](outputs/charts/01_data_cleaning_summary.png)

### 2. Statistical Hypothesis Testing
| Test | Statistic | p-value | Finding |
|---|---|---|---|
| Welch's *t*-test (Claim Amount: Fraud vs. Legit) | `t = 15.68` | `4.06e-52` | Fraudulent claims avg **`$48,889`** vs. **`$34,116`** legitimate |
| Chi-Square (Fraud vs. Incident Severity) | `χ² = 282.09` | `7.49e-61` | Fraud strongly concentrates in Major Damage & Total Loss |
| Chi-Square (Fraud vs. Police Report) | `χ² = 47.49` | `4.87e-11` | Missing police reports significantly elevate fraud rate |
| One-Way ANOVA (Claim Amount vs. Severity) | `F = 2435.35` | `< 1e-300` | Claim cost differs sharply across severity tiers |

### 3. Predictive Modeling Benchmarks

#### Task A — Fraud Detection (Binary Classification: `fraud_flag`)
| Model | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.672 | 0.530 | 0.691 | 0.600 | **0.741** | 0.715 ± 0.025 |
| Gradient Boosting | 0.706 | 0.615 | 0.466 | 0.530 | 0.735 | 0.711 ± 0.031 |
| Random Forest | 0.670 | 0.526 | 0.725 | 0.610 | 0.730 | 0.720 ± 0.025 |
| Extra Trees | 0.690 | 0.553 | 0.668 | 0.606 | 0.722 | 0.716 ± 0.023 |

#### Task B — Claim Amount Prediction (Regression — Zero Data Leakage)
> Predictors explicitly exclude `injury_claim`, `property_claim`, `vehicle_claim`, `claim_to_premium_ratio`, `is_claim_outlier`, `fraud_flag`, and `fraud_reported`.

| Model | MAE (USD) | RMSE (USD) | Test R² | 5-Fold CV R² |
|---|---:|---:|---:|---:|
| **Gradient Boosting** | **`$4,021.46`** | **`$5,108.14`** | **0.9511** | 0.9409 ± 0.0098 |
| Ridge Regression | `$4,822.20` | `$6,064.45` | 0.9311 | 0.9189 ± 0.0079 |
| Random Forest | `$4,687.28` | `$6,298.42` | 0.9256 | 0.9167 ± 0.0127 |

![Confusion Matrix & ROC](outputs/charts/09_confusion_matrix_roc.png)

![Actual vs Predicted Claim Amount](outputs/charts/10_regression_actual_vs_predicted.png)

---

## Repository Structure

```text
auto-insurance-claims-study/
├── README.md                                  # Project overview & quickstart
├── requirements.txt                           # Python dependencies
├── .gitignore
├── data/
│   ├── raw/
│   │   └── auto_insurance_claims_raw.csv      # Raw dataset with realistic defects
│   └── cleaned/
│       └── auto_insurance_claims_cleaned.csv  # Cleaned, feature-engineered dataset
├── notebooks/
│   └── auto_insurance_claims_study.ipynb      # Executed Jupyter Notebook with outputs
├── src/
│   ├── generate_dataset.py                    # Reproducible dataset generator
│   ├── data_cleaning.py                       # Cleaning & feature engineering pipeline
│   ├── eda_and_visualization.py               # Statistical analysis & 7 EDA charts
│   ├── train_models.py                        # Fraud classification & claim regression
│   ├── build_html_dashboard.py                # Self-contained HTML/Plotly dashboard
│   ├── capture_screenshots.py                 # Output & dashboard screenshot renderer
│   └── build_notebook.py                      # Programmatic notebook builder/executor
├── models/
│   ├── fraud_classifier_best.joblib           # Serialized Logistic Regression pipeline
│   ├── claim_amount_regressor_best.joblib     # Serialized Gradient Boosting pipeline
│   └── model_metrics.json                     # Complete CV & test evaluation metrics
├── dashboard/
│   ├── app.py                                 # Interactive Streamlit dashboard
│   └── interactive_dashboard.html             # Standalone Plotly HTML dashboard
└── outputs/
    ├── charts/                                # 11 high-res PNG charts
    ├── screenshots/                           # 4 terminal & dashboard screenshots
    └── reports/
        ├── data_quality_report.json
        ├── statistical_analysis_summary.txt
        └── project_report.md                  # Full analytical report & recommendations
```

---

## Visual Gallery

| Claim Amount & Severity | Fraud Risk Signals |
|---|---|
| ![Claim Distribution](outputs/charts/02_claim_amount_distribution.png) | ![Fraud Rate Analysis](outputs/charts/04_fraud_rate_analysis.png) |

| Monthly Claims Trend | Correlation Heatmap |
|---|---|
| ![Monthly Trend](outputs/charts/06_monthly_claims_trend.png) | ![Correlation Heatmap](outputs/charts/07_correlation_heatmap.png) |

### Output Screenshots
| Data Cleaning Output | Model Training Output |
|---|---|
| ![Cleaning Output](outputs/screenshots/01_data_cleaning_output.png) | ![Model Output](outputs/screenshots/03_model_training_output.png) |

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce the entire end-to-end pipeline
python src/generate_dataset.py
python src/data_cleaning.py
python src/eda_and_visualization.py
python src/train_models.py
python src/build_html_dashboard.py
python src/capture_screenshots.py
python src/build_notebook.py

# 3. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```

---

## Documentation
- Detailed methodology, data dictionary, and business recommendations: [`outputs/reports/project_report.md`](outputs/reports/project_report.md)
- Machine-readable data audit report: [`outputs/reports/data_quality_report.json`](outputs/reports/data_quality_report.json)
- Statistical hypothesis tests summary: [`outputs/reports/statistical_analysis_summary.txt`](outputs/reports/statistical_analysis_summary.txt)
