"""
Reproducible Synthetic Auto Insurance Claims Dataset Generator.

Generates a realistic raw dataset of 2,500 auto insurance claims modeled after
common public/Kaggle auto insurance claims schemas, with realistic domain
correlations and intentional raw data quality issues (missing values, '?' tokens,
duplicate records, inconsistent whitespace/casing, mixed date formats, and
extreme/invalid values) so the data cleaning stage is thorough and realistic.
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_BASE_ROWS = 2500
N_DUPLICATES = 45

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_OUTPUT = PROJECT_ROOT / "data" / "raw" / "auto_insurance_claims_raw.csv"


def generate_raw_dataset(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = N_BASE_ROWS

    states = ["OH", "IL", "IN", "NY", "VA", "NC", "SC", "WV", "PA", "MI"]
    state_probs = [0.18, 0.14, 0.13, 0.12, 0.10, 0.08, 0.08, 0.07, 0.05, 0.05]

    education_levels = ["High School", "Associate", "College", "Masters", "JD", "MD", "PhD"]
    edu_probs = [0.18, 0.15, 0.22, 0.16, 0.12, 0.10, 0.07]

    occupations = [
        "tech-support", "craft-repair", "sales", "exec-managerial",
        "prof-specialty", "adm-clerical", "machine-op-inspct",
        "transport-moving", "protective-serv", "other-service",
    ]

    incident_types = [
        "Single Vehicle Collision",
        "Multi-vehicle Collision",
        "Vehicle Theft",
        "Parked Car",
    ]
    incident_probs = [0.38, 0.40, 0.11, 0.11]

    severity_levels = ["Minor Damage", "Total Loss", "Major Damage", "Trivial Damage"]
    severity_probs = [0.35, 0.26, 0.28, 0.11]

    auto_catalog = {
        "Toyota": ["Camry", "Corolla", "RAV4", "Highlander"],
        "Honda": ["Civic", "Accord", "CR-V"],
        "Ford": ["F-150", "Escape", "Fusion", "Explorer"],
        "Chevrolet": ["Malibu", "Silverado", "Equinox"],
        "BMW": ["3 Series", "5 Series", "X5"],
        "Mercedes": ["C300", "E350", "GLE"],
        "Nissan": ["Altima", "Rogue", "Sentra"],
        "Suburu": ["Outback", "Forester", "Impreza"],  # intentionally noisy make fixed in cleaning
        "Audi": ["A4", "Q5", "A6"],
        "Jeep": ["Wrangler", "Grand Cherokee"],
    }
    luxury_makes = {"BMW", "Mercedes", "Audi"}
    makes = list(auto_catalog.keys())
    make_probs = [0.16, 0.14, 0.14, 0.12, 0.08, 0.07, 0.10, 0.07, 0.06, 0.06]

    policy_number = np.arange(100001, 100001 + n)
    months_as_customer = np.clip(rng.gamma(shape=3.0, scale=65.0, size=n).astype(int), 1, 480)
    age = np.clip((months_as_customer / 12.0 + rng.normal(24, 7.5, size=n)).round().astype(int), 18, 72)

    policy_state = rng.choice(states, size=n, p=state_probs)
    policy_csl = rng.choice(["100/300", "250/500", "500/1000"], size=n, p=[0.35, 0.40, 0.25])
    policy_deductible = rng.choice([500, 1000, 2000], size=n, p=[0.42, 0.40, 0.18])

    insured_sex = rng.choice(["MALE", "FEMALE"], size=n, p=[0.48, 0.52])
    insured_education_level = rng.choice(education_levels, size=n, p=edu_probs)
    insured_occupation = rng.choice(occupations, size=n)
    insured_relationship = rng.choice(
        ["husband", "wife", "own-child", "unmarried", "not-in-family", "other-relative"],
        size=n,
        p=[0.19, 0.18, 0.17, 0.15, 0.20, 0.11],
    )

    auto_make = rng.choice(makes, size=n, p=make_probs)
    auto_model = np.array([rng.choice(auto_catalog[m]) for m in auto_make])
    auto_year = rng.integers(2005, 2026, size=n)
    vehicle_age = 2026 - auto_year

    # Annual premium influenced by age, luxury make, CSL, and deductible
    csl_mult = np.where(policy_csl == "500/1000", 1.18, np.where(policy_csl == "250/500", 1.05, 0.94))
    ded_discount = np.where(policy_deductible == 2000, 0.87, np.where(policy_deductible == 1000, 0.95, 1.03))
    lux_mult = np.where(np.isin(auto_make, list(luxury_makes)), 1.32, 1.0)
    age_risk = np.where(age < 25, 1.28, np.where(age > 60, 1.08, 1.0))
    policy_annual_premium = np.round(
        np.clip(rng.normal(1120, 165, size=n) * csl_mult * ded_discount * lux_mult * age_risk, 450, 2950),
        2,
    )

    # Dates: incident dates across 2024-2025 (24 months for clear time-series trend)
    base_incident_date = pd.Timestamp("2024-01-01")
    incident_day_offsets = rng.integers(0, 730, size=n)
    incident_dates = pd.to_datetime(base_incident_date) + pd.to_timedelta(incident_day_offsets, unit="D")
    # Seasonal bump in winter months (Nov, Dec, Jan, Feb)
    bind_offsets = (months_as_customer * 30) + rng.integers(0, 25, size=n)
    policy_bind_dates = incident_dates - pd.to_timedelta(bind_offsets, unit="D")

    incident_type = rng.choice(incident_types, size=n, p=incident_probs)

    collision_type = []
    num_vehicles = []
    authorities = []
    incident_severity = []

    for itype, month in zip(incident_type, incident_dates.month):
        if itype in ("Vehicle Theft", "Parked Car"):
            collision_type.append("?")  # Realistic missing-like token
            num_vehicles.append(1)
            sev_p = [0.42, 0.14, 0.18, 0.26] if itype == "Parked Car" else [0.10, 0.62, 0.25, 0.03]
            incident_severity.append(rng.choice(severity_levels, p=sev_p))
            authorities.append(rng.choice(["Police", "None", "Other"], p=[0.65, 0.25, 0.10]))
        elif itype == "Single Vehicle Collision":
            collision_type.append(rng.choice(["Front Collision", "Rear Collision", "Side Collision"], p=[0.42, 0.23, 0.35]))
            num_vehicles.append(1)
            sev_p = [0.34, 0.28, 0.30, 0.08]
            incident_severity.append(rng.choice(severity_levels, p=sev_p))
            authorities.append(rng.choice(["Police", "Fire", "Ambulance", "None"], p=[0.50, 0.22, 0.18, 0.10]))
        else:
            collision_type.append(rng.choice(["Front Collision", "Rear Collision", "Side Collision"], p=[0.32, 0.38, 0.30]))
            num_vehicles.append(int(rng.choice([2, 3, 4], p=[0.68, 0.23, 0.09])))
            # Winter slightly increases major/total loss probability
            sev_p = [0.27, 0.30, 0.36, 0.07] if month in (11, 12, 1, 2) else [0.36, 0.24, 0.31, 0.09]
            incident_severity.append(rng.choice(severity_levels, p=sev_p))
            authorities.append(rng.choice(["Police", "Ambulance", "Fire", "Other"], p=[0.48, 0.28, 0.16, 0.08]))

    collision_type = np.array(collision_type)
    num_vehicles = np.array(num_vehicles)
    authorities = np.array(authorities)
    incident_severity = np.array(incident_severity)
    incident_state = rng.choice(states, size=n, p=state_probs)
    incident_hour = rng.integers(0, 24, size=n)

    bodily_injuries = np.where(
        incident_type == "Parked Car",
        0,
        np.where(
            incident_severity == "Total Loss",
            rng.choice([0, 1, 2], size=n, p=[0.30, 0.42, 0.28]),
            np.where(
                incident_severity == "Major Damage",
                rng.choice([0, 1, 2], size=n, p=[0.42, 0.40, 0.18]),
                rng.choice([0, 1, 2], size=n, p=[0.72, 0.22, 0.06]),
            ),
        ),
    )

    property_damage = rng.choice(["YES", "NO"], size=n, p=[0.46, 0.54])
    witnesses = rng.choice([0, 1, 2, 3], size=n, p=[0.28, 0.30, 0.25, 0.17])
    police_report = np.where(
        authorities == "Police",
        rng.choice(["YES", "NO"], size=n, p=[0.78, 0.22]),
        rng.choice(["YES", "NO"], size=n, p=[0.28, 0.72]),
    )

    # Realistic claim amount drivers (so regression learns genuine signal without leakage)
    sev_base = np.select(
        [
            incident_severity == "Trivial Damage",
            incident_severity == "Minor Damage",
            incident_severity == "Major Damage",
            incident_severity == "Total Loss",
        ],
        [3200, 11500, 34500, 56000],
        default=15000,
    ).astype(float)

    type_add = np.select(
        [
            incident_type == "Multi-vehicle Collision",
            incident_type == "Single Vehicle Collision",
            incident_type == "Vehicle Theft",
            incident_type == "Parked Car",
        ],
        [9500, 4200, 6800, -1800],
        default=0,
    ).astype(float)

    make_value_factor = np.where(np.isin(auto_make, list(luxury_makes)), 1.38, 1.0)
    age_depreciation = np.clip(1.08 - 0.022 * vehicle_age, 0.62, 1.08)
    vehicle_mult = 1.0 + 0.14 * (num_vehicles - 1)
    injury_add = bodily_injuries * rng.normal(7800, 1200, size=n)
    prop_add = np.where(property_damage == "YES", rng.normal(4200, 900, size=n), 0.0)
    winter_add = np.where(np.isin(incident_dates.month, [11, 12, 1, 2]), 2600.0, 0.0)
    noise = rng.normal(0, 4600, size=n)

    vehicle_claim_est = np.clip(
        (sev_base + type_add) * make_value_factor * age_depreciation * vehicle_mult * 0.66 + winter_add * 0.6 + noise * 0.55,
        800,
        95000,
    )
    injury_claim_est = np.clip(
        np.where(incident_type == "Parked Car", 0, (sev_base * 0.17 + injury_add) * vehicle_mult * 0.85 + noise * 0.25),
        0,
        45000,
    )
    property_claim_est = np.clip(
        (sev_base * 0.15 + prop_add + winter_add * 0.4) * vehicle_mult * 0.90 + noise * 0.20,
        200,
        40000,
    )

    vehicle_claim = np.round(vehicle_claim_est, 2)
    injury_claim = np.round(injury_claim_est, 2)
    property_claim = np.round(property_claim_est, 2)
    total_claim_amount = np.round(vehicle_claim + injury_claim + property_claim, 2)

    # Fraud probability driven by realistic red flags (non-trivial signal for ML)
    late_night = ((incident_hour >= 22) | (incident_hour <= 4)).astype(float)
    no_witness = (witnesses == 0).astype(float)
    no_police = (police_report == "NO").astype(float)
    high_severity = np.isin(incident_severity, ["Major Damage", "Total Loss"]).astype(float)
    new_policy = (months_as_customer < 36).astype(float)
    high_claim_ratio = (total_claim_amount / policy_annual_premium > 48).astype(float)
    single_or_theft = np.isin(incident_type, ["Single Vehicle Collision", "Vehicle Theft"]).astype(float)
    weekend = np.isin(incident_dates.day_of_week, [5, 6]).astype(float)

    logit = (
        -3.15
        + 1.35 * high_severity
        + 0.95 * no_police
        + 0.80 * no_witness
        + 0.85 * new_policy
        + 0.72 * late_night
        + 0.88 * high_claim_ratio
        + 0.45 * single_or_theft
        + 0.30 * weekend
        + 0.45 * (authorities == "None").astype(float)
        + 0.32 * (property_damage == "YES").astype(float)
        - 0.40 * (insured_education_level == "PhD").astype(float)
        + rng.normal(0, 0.55, size=n)
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-logit))
    fraud_reported = np.where(rng.random(size=n) < fraud_prob, "Y", "N")

    # Assemble DataFrame
    df = pd.DataFrame({
        "policy_number": policy_number,
        "months_as_customer": months_as_customer,
        "age": age.astype(float),
        "policy_bind_date": policy_bind_dates.strftime("%Y-%m-%d"),
        "policy_state": policy_state,
        "policy_csl": policy_csl,
        "policy_deductible": policy_deductible,
        "policy_annual_premium": policy_annual_premium,
        "insured_sex": insured_sex,
        "insured_education_level": insured_education_level,
        "insured_occupation": insured_occupation,
        "insured_relationship": insured_relationship,
        "incident_date": incident_dates.strftime("%Y-%m-%d"),
        "incident_type": incident_type,
        "collision_type": collision_type,
        "incident_severity": incident_severity,
        "authorities_contacted": authorities,
        "incident_state": incident_state,
        "incident_hour_of_the_day": incident_hour,
        "number_of_vehicles_involved": num_vehicles,
        "property_damage": property_damage,
        "bodily_injuries": bodily_injuries,
        "witnesses": witnesses,
        "police_report_available": police_report,
        "total_claim_amount": total_claim_amount,
        "injury_claim": injury_claim,
        "property_claim": property_claim,
        "vehicle_claim": vehicle_claim,
        "auto_make": auto_make,
        "auto_model": auto_model,
        "auto_year": auto_year,
        "fraud_reported": fraud_reported,
    })

    # ------------------------------------------------------------------
    # Inject realistic raw data quality issues for the cleaning pipeline
    # ------------------------------------------------------------------
    # 1. Missing values and '?' placeholder strings
    prop_missing_idx = rng.choice(n, size=290, replace=False)
    df.loc[prop_missing_idx[:170], "property_damage"] = "?"
    df.loc[prop_missing_idx[170:], "property_damage"] = np.nan

    police_missing_idx = rng.choice(n, size=310, replace=False)
    df.loc[police_missing_idx[:190], "police_report_available"] = "?"
    df.loc[police_missing_idx[190:], "police_report_available"] = np.nan

    auth_missing_idx = rng.choice(n, size=85, replace=False)
    df.loc[auth_missing_idx, "authorities_contacted"] = np.nan

    age_missing_idx = rng.choice(n, size=48, replace=False)
    df.loc[age_missing_idx, "age"] = np.nan

    prem_missing_idx = rng.choice(n, size=40, replace=False)
    df.loc[prem_missing_idx, "policy_annual_premium"] = np.nan

    # 2. Invalid / impossible values
    invalid_age_idx = rng.choice(np.setdiff1d(np.arange(n), age_missing_idx), size=10, replace=False)
    df.loc[invalid_age_idx[:5], "age"] = -25
    df.loc[invalid_age_idx[5:], "age"] = 135

    invalid_prem_idx = rng.choice(np.setdiff1d(np.arange(n), prem_missing_idx), size=8, replace=False)
    df.loc[invalid_prem_idx, "policy_annual_premium"] = -450.00

    # 3. Extreme outlier claims (data entry typos)
    outlier_idx = rng.choice(n, size=10, replace=False)
    df.loc[outlier_idx, "vehicle_claim"] = np.round(df.loc[outlier_idx, "vehicle_claim"] * 3.5, 2)
    df.loc[outlier_idx, "total_claim_amount"] = np.round(
        df.loc[outlier_idx, "vehicle_claim"]
        + df.loc[outlier_idx, "injury_claim"]
        + df.loc[outlier_idx, "property_claim"],
        2,
    )

    # 4. Inconsistent text casing and leading/trailing spaces
    dirty_text_idx = rng.choice(n, size=110, replace=False)
    df.loc[dirty_text_idx[:40], "policy_state"] = df.loc[dirty_text_idx[:40], "policy_state"].str.lower()
    df.loc[dirty_text_idx[40:75], "insured_sex"] = "  " + df.loc[dirty_text_idx[40:75], "insured_sex"].str.title() + " "
    df.loc[dirty_text_idx[75:], "incident_severity"] = " " + df.loc[dirty_text_idx[75:], "incident_severity"] + "  "

    # 5. Mixed date formats in incident_date
    slash_date_idx = rng.choice(n, size=95, replace=False)
    parsed = pd.to_datetime(df.loc[slash_date_idx, "incident_date"])
    df.loc[slash_date_idx, "incident_date"] = parsed.dt.strftime("%m/%d/%Y")

    # 6. Mismatched total_claim_amount totals (rounding/entry errors)
    mismatch_idx = rng.choice(n, size=22, replace=False)
    df.loc[mismatch_idx, "total_claim_amount"] = np.round(
        df.loc[mismatch_idx, "total_claim_amount"] + rng.choice([-1250.5, 2400.0], size=22), 2
    )

    # 7. Exact duplicate rows
    dup_rows = df.sample(n=N_DUPLICATES, random_state=seed)
    df_dirty = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle deterministically
    df_dirty = df_dirty.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df_dirty


def main() -> None:
    RAW_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df_raw = generate_raw_dataset()
    df_raw.to_csv(RAW_OUTPUT, index=False)
    print(f"[OK] Generated raw dataset: {RAW_OUTPUT}")
    print(f"     Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
    print(f"     Duplicate rows: {df_raw.duplicated().sum()}")
    print(f"     Fraud reported value counts:\n{df_raw['fraud_reported'].value_counts(dropna=False).to_string()}")


if __name__ == "__main__":
    main()
