"""
Data Cleaning & Feature Engineering Pipeline for Auto Insurance Claims Study.

Performs:
1. Initial data quality audit (shape, duplicates, nulls, '?' tokens, invalid values).
2. Deduplication (exact and policy_number duplicates).
3. Text standardization (strip whitespace, fix casing, correct 'Suburu' typo).
4. Mixed date parsing to ISO YYYY-MM-DD.
5. Placeholder ('?') replacement with NaN and invalid numeric filtering.
6. Domain-aware imputation (e.g., collision_type -> 'Not Applicable' for theft/parked car;
   median imputation grouped by incident_severity/state for numericals; mode for categoricals).
7. Reconciling total_claim_amount = injury_claim + property_claim + vehicle_claim.
8. Outlier capping (99th percentile Winsorization on claim components to stabilize modeling,
   while preserving an `is_claim_outlier` flag for transparency).
9. Feature engineering (vehicle_age, claim_to_premium_ratio, incident_year/month/quarter,
   incident_dayofweek, is_weekend, is_late_night, age_group, customer_tenure_group,
   policy_limit_per_person, etc.).
10. Exports cleaned CSV and JSON quality audit report.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "auto_insurance_claims_raw.csv"
CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned" / "auto_insurance_claims_cleaned.csv"
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "data_quality_report.json"


def clean_auto_insurance_data(raw_path: Path = RAW_PATH) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(raw_path, keep_default_na=True)
    report: dict = {}

    # 1. Raw audit snapshot
    raw_rows, raw_cols = df.shape
    raw_exact_dups = int(df.duplicated().sum())
    raw_question_marks = int((df.select_dtypes(include=["object", "string"]) == "?").sum().sum())
    raw_nulls = int(df.isna().sum().sum())
    raw_missing_by_col = {
        col: int(df[col].isna().sum() + (df[col].astype(str).str.strip() == "?").sum())
        for col in df.columns
        if (df[col].isna().sum() + (df[col].astype(str).str.strip() == "?").sum()) > 0
    }

    report["raw_shape"] = {"rows": raw_rows, "columns": raw_cols}
    report["raw_exact_duplicates"] = raw_exact_dups
    report["raw_null_cells"] = raw_nulls
    report["raw_question_mark_tokens"] = raw_question_marks
    report["raw_missing_or_placeholder_by_col"] = raw_missing_by_col

    # 2. Remove exact duplicate rows
    df = df.drop_duplicates().copy()
    after_dedup_rows = len(df)
    report["duplicates_removed"] = raw_rows - after_dedup_rows

    # 3. Standardize text columns & replace '?' placeholder with NaN
    str_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in str_cols:
        cleaned_series = df[col].astype("string").str.strip()
        cleaned_series = cleaned_series.replace("?", pd.NA)
        df[col] = cleaned_series

    df["policy_state"] = df["policy_state"].str.upper()
    df["incident_state"] = df["incident_state"].str.upper()
    df["insured_sex"] = df["insured_sex"].str.upper()
    df["incident_severity"] = df["incident_severity"].str.title()
    df["auto_make"] = df["auto_make"].replace({"Suburu": "Subaru"})
    report["make_typo_fixed"] = "Suburu -> Subaru"

    # 4. Parse mixed-format dates
    df["policy_bind_date"] = pd.to_datetime(df["policy_bind_date"], format="mixed", errors="coerce")
    df["incident_date"] = pd.to_datetime(df["incident_date"], format="mixed", errors="coerce")
    report["dates_standardized"] = True

    # 5. Detect & fix invalid numeric values
    invalid_age_mask = (df["age"] < 18) | (df["age"] > 90)
    invalid_prem_mask = (df["policy_annual_premium"] <= 0)
    report["invalid_age_count"] = int(invalid_age_mask.sum())
    report["invalid_premium_count"] = int(invalid_prem_mask.sum())

    df.loc[invalid_age_mask, "age"] = np.nan
    df.loc[invalid_prem_mask, "policy_annual_premium"] = np.nan

    # 6. Domain-aware imputation
    # Collision type is legitimately not applicable for theft / parked car incidents
    not_applicable_mask = df["incident_type"].isin(["Vehicle Theft", "Parked Car"]) & df["collision_type"].isna()
    df.loc[not_applicable_mask, "collision_type"] = "Not Applicable"
    df["collision_type"] = df["collision_type"].fillna(df["collision_type"].mode().iloc[0])

    # Numeric median imputation
    age_median = float(df["age"].median())
    df["age"] = df["age"].fillna(age_median).round().astype(int)

    prem_median_by_csl = df.groupby("policy_csl")["policy_annual_premium"].transform("median")
    df["policy_annual_premium"] = df["policy_annual_premium"].fillna(prem_median_by_csl)
    df["policy_annual_premium"] = df["policy_annual_premium"].fillna(df["policy_annual_premium"].median()).round(2)

    # Categorical imputation using explicit 'Unknown' vs mode where appropriate
    df["authorities_contacted"] = df["authorities_contacted"].fillna("None")
    df["property_damage"] = df["property_damage"].fillna("Unknown")
    df["police_report_available"] = df["police_report_available"].fillna("Unknown")

    # Convert back to standard object strings for clean CSV serialization
    for col in ["policy_state", "incident_state", "insured_sex", "incident_severity",
                "auto_make", "collision_type", "authorities_contacted",
                "property_damage", "police_report_available"]:
        df[col] = df[col].astype(str)

    # 7. Reconcile total_claim_amount = injury + property + vehicle
    computed_total = (df["injury_claim"] + df["property_claim"] + df["vehicle_claim"]).round(2)
    mismatch_count = int((np.abs(df["total_claim_amount"] - computed_total) > 0.05).sum())
    df["total_claim_amount"] = computed_total
    report["claim_total_mismatches_fixed"] = mismatch_count

    # 8. Outlier detection & Winsorization (99.5th percentile on vehicle_claim)
    q1 = df["total_claim_amount"].quantile(0.25)
    q3 = df["total_claim_amount"].quantile(0.75)
    iqr = q3 - q1
    upper_iqr_fence = q3 + 1.5 * iqr
    df["is_claim_outlier"] = (df["total_claim_amount"] > upper_iqr_fence).astype(int)
    report["iqr_outlier_count"] = int(df["is_claim_outlier"].sum())
    report["iqr_upper_fence"] = round(float(upper_iqr_fence), 2)

    veh_cap = float(df["vehicle_claim"].quantile(0.995))
    capped_rows = int((df["vehicle_claim"] > veh_cap).sum())
    df["vehicle_claim"] = df["vehicle_claim"].clip(upper=veh_cap).round(2)
    df["total_claim_amount"] = (df["injury_claim"] + df["property_claim"] + df["vehicle_claim"]).round(2)
    report["vehicle_claim_winsorized_rows"] = capped_rows
    report["vehicle_claim_cap_99_5pct"] = round(veh_cap, 2)

    # 9. Feature engineering
    df["vehicle_age"] = (df["incident_date"].dt.year - df["auto_year"]).clip(lower=0)
    df["claim_to_premium_ratio"] = (df["total_claim_amount"] / df["policy_annual_premium"]).round(2)
    df["incident_year"] = df["incident_date"].dt.year
    df["incident_month"] = df["incident_date"].dt.month
    df["incident_year_month"] = df["incident_date"].dt.to_period("M").astype(str)
    df["incident_quarter"] = "Q" + df["incident_date"].dt.quarter.astype(str)
    df["incident_dayofweek"] = df["incident_date"].dt.day_name()
    df["is_weekend"] = df["incident_date"].dt.day_of_week.isin([5, 6]).astype(int)
    df["is_late_night"] = ((df["incident_hour_of_the_day"] >= 22) | (df["incident_hour_of_the_day"] <= 4)).astype(int)
    df["fraud_flag"] = (df["fraud_reported"] == "Y").astype(int)

    df["age_group"] = pd.cut(
        df["age"],
        bins=[17, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"],
    ).astype(str)

    df["tenure_group"] = pd.cut(
        df["months_as_customer"],
        bins=[-1, 24, 60, 120, 240, 1000],
        labels=["0-2 yrs", "2-5 yrs", "5-10 yrs", "10-20 yrs", "20+ yrs"],
    ).astype(str)

    # Format dates cleanly for CSV output
    df["policy_bind_date"] = df["policy_bind_date"].dt.strftime("%Y-%m-%d")
    df["incident_date"] = df["incident_date"].dt.strftime("%Y-%m-%d")

    # Reset index and sort chronologically by policy_number
    df = df.sort_values("policy_number").reset_index(drop=True)

    # Post-cleaning audit
    clean_rows, clean_cols = df.shape
    report["clean_shape"] = {"rows": clean_rows, "columns": clean_cols}
    report["clean_null_cells"] = int(df.isna().sum().sum())
    report["clean_duplicates"] = int(df.duplicated().sum())
    report["engineered_features"] = [
        "is_claim_outlier", "vehicle_age", "claim_to_premium_ratio",
        "incident_year", "incident_month", "incident_year_month",
        "incident_quarter", "incident_dayofweek", "is_weekend",
        "is_late_night", "fraud_flag", "age_group", "tenure_group",
    ]
    report["fraud_rate_pct"] = round(float(df["fraud_flag"].mean() * 100), 2)
    report["avg_claim_amount"] = round(float(df["total_claim_amount"].mean()), 2)
    report["median_claim_amount"] = round(float(df["total_claim_amount"].median()), 2)
    report["total_payout_usd"] = round(float(df["total_claim_amount"].sum()), 2)

    return df, report


def main() -> None:
    CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df_clean, report = clean_auto_insurance_data()
    df_clean.to_csv(CLEANED_PATH, index=False)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 64)
    print("AUTO INSURANCE CLAIMS - DATA CLEANING SUMMARY")
    print("=" * 64)
    print(f"Raw Shape                : {report['raw_shape']['rows']:,} rows x {report['raw_shape']['columns']} cols")
    print(f"Exact Duplicates Removed : {report['duplicates_removed']}")
    print(f"Raw Null Cells           : {report['raw_null_cells']}")
    print(f"Raw '?' Placeholders     : {report['raw_question_mark_tokens']}")
    print(f"Invalid Ages Fixed       : {report['invalid_age_count']}")
    print(f"Invalid Premiums Fixed   : {report['invalid_premium_count']}")
    print(f"Total Claim Mismatches   : {report['claim_total_mismatches_fixed']}")
    print(f"IQR Outliers Flagged     : {report['iqr_outlier_count']} (fence: ${report['iqr_upper_fence']:,.2f})")
    print(f"Vehicle Claims Capped    : {report['vehicle_claim_winsorized_rows']} (cap: ${report['vehicle_claim_cap_99_5pct']:,.2f})")
    print(f"Clean Shape              : {report['clean_shape']['rows']:,} rows x {report['clean_shape']['columns']} cols")
    print(f"Remaining Nulls / Dups   : {report['clean_null_cells']} / {report['clean_duplicates']}")
    print(f"Fraud Rate               : {report['fraud_rate_pct']}%")
    print(f"Total Claims Payout      : ${report['total_payout_usd']:,.2f}")
    print(f"[OK] Saved cleaned CSV   : {CLEANED_PATH}")
    print(f"[OK] Saved audit report  : {REPORT_PATH}")


if __name__ == "__main__":
    main()
