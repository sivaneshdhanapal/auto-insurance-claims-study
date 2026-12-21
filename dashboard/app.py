"""
Interactive Streamlit Dashboard for Auto Insurance Claims Study.

Run locally with:
    streamlit run dashboard/app.py
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "cleaned" / "auto_insurance_claims_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

st.set_page_config(
    page_title="Auto Insurance Claims Study",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive styling
st.markdown(
    """
    <style>
        .main-title { font-size: 2rem; font-weight: 700; color: #1E3A5F; margin-bottom: 0.15rem; }
        .sub-title { font-size: 0.98rem; color: #475569; margin-bottom: 1.2rem; }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 12px 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    clf = joblib.load(MODELS_DIR / "fraud_classifier_best.joblib")
    reg = joblib.load(MODELS_DIR / "claim_amount_regressor_best.joblib")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return clf, reg, metrics


df = load_data()
clf_model, reg_model, model_metrics = load_models()

# ------------------------------------------------------------------
# Sidebar Filters
# ------------------------------------------------------------------
st.sidebar.header("🔎 Filter Claims Data")
selected_years = st.sidebar.multiselect(
    "Incident Year",
    options=sorted(df["incident_year"].unique().tolist()),
    default=sorted(df["incident_year"].unique().tolist()),
)
selected_states = st.sidebar.multiselect(
    "Policy State",
    options=sorted(df["policy_state"].unique().tolist()),
    default=sorted(df["policy_state"].unique().tolist()),
)
selected_severities = st.sidebar.multiselect(
    "Incident Severity",
    options=["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"],
    default=["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"],
)
selected_types = st.sidebar.multiselect(
    "Incident Type",
    options=sorted(df["incident_type"].unique().tolist()),
    default=sorted(df["incident_type"].unique().tolist()),
)
fraud_filter = st.sidebar.radio("Fraud Status", ["All", "Fraud Only (Y)", "Legitimate Only (N)"])

filtered = df[
    df["incident_year"].isin(selected_years)
    & df["policy_state"].isin(selected_states)
    & df["incident_severity"].isin(selected_severities)
    & df["incident_type"].isin(selected_types)
].copy()

if fraud_filter == "Fraud Only (Y)":
    filtered = filtered[filtered["fraud_reported"] == "Y"]
elif fraud_filter == "Legitimate Only (N)":
    filtered = filtered[filtered["fraud_reported"] == "N"]

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown('<div class="main-title">🚗 Auto Insurance Claims Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Interactive exploratory analysis, fraud risk monitoring, model benchmarks, and live claim prediction.</div>',
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No claims match the selected filters. Adjust the sidebar selections.")
    st.stop()

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Claims", f"{len(filtered):,}")
k2.metric("Total Payout", f"${filtered['total_claim_amount'].sum() / 1e6:,.2f}M")
k3.metric("Avg Claim Amount", f"${filtered['total_claim_amount'].mean():,.0f}")
k4.metric("Fraud Rate", f"{filtered['fraud_flag'].mean() * 100:.1f}%")
k5.metric("Avg Annual Premium", f"${filtered['policy_annual_premium'].mean():,.0f}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview & Trends",
    "🚨 Fraud Risk Analysis",
    "🤖 Model Performance & Live Predictor",
    "🗂 Data Explorer",
])

# ------------------------------------------------------------------
# TAB 1: Overview & Trends
# ------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        monthly = (
            filtered.groupby("incident_year_month", as_index=False)
            .agg(total_payout=("total_claim_amount", "sum"), claims=("policy_number", "count"))
            .sort_values("incident_year_month")
        )
        fig = px.line(
            monthly, x="incident_year_month", y="total_payout", markers=True,
            title="Monthly Total Claims Payout (USD)",
            labels={"incident_year_month": "Month", "total_payout": "Total Payout ($)"},
            color_discrete_sequence=["#1E3A5F"],
        )
        fig.update_layout(height=360, xaxis_tickangle=-40)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        sev_order = ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
        comp = (
            filtered.groupby("incident_severity", as_index=False)[["vehicle_claim", "injury_claim", "property_claim"]]
            .mean()
        )
        comp_long = comp.melt(id_vars="incident_severity", var_name="Component", value_name="Avg Amount")
        fig2 = px.bar(
            comp_long, x="incident_severity", y="Avg Amount", color="Component",
            category_orders={"incident_severity": sev_order},
            title="Average Claim Cost Breakdown by Severity",
            labels={"incident_severity": "Severity", "Avg Amount": "Avg Claim ($)"},
            color_discrete_sequence=["#1E3A5F", "#C73E1D", "#F18F01"],
        )
        fig2.update_layout(height=360)
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st_agg = (
            filtered.groupby("policy_state", as_index=False)
            .agg(total_payout=("total_claim_amount", "sum"), claims=("policy_number", "count"), fraud_rate=("fraud_flag", "mean"))
            .sort_values("total_payout", ascending=False)
        )
        st_agg["fraud_pct"] = (st_agg["fraud_rate"] * 100).round(1)
        fig3 = px.bar(
            st_agg, x="policy_state", y="total_payout", color="fraud_pct",
            title="Total Payout & Fraud Rate by State",
            labels={"policy_state": "State", "total_payout": "Total Payout ($)", "fraud_pct": "Fraud %"},
            color_continuous_scale="RdYlBu_r",
        )
        fig3.update_layout(height=360)
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        fig4 = px.box(
            filtered, x="incident_type", y="total_claim_amount", color="incident_type",
            title="Claim Amount Distribution by Incident Type",
            labels={"incident_type": "Incident Type", "total_claim_amount": "Total Claim ($)"},
            color_discrete_sequence=["#1E3A5F", "#2E86AB", "#F18F01", "#2A9D8F"],
        )
        fig4.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

# ------------------------------------------------------------------
# TAB 2: Fraud Risk Analysis
# ------------------------------------------------------------------
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        hr = (
            filtered.groupby("incident_hour_of_the_day", as_index=False)["fraud_flag"]
            .mean()
            .assign(fraud_pct=lambda d: d["fraud_flag"] * 100)
        )
        fig = px.area(
            hr, x="incident_hour_of_the_day", y="fraud_pct",
            title="Fraud Rate (%) by Incident Hour of Day",
            labels={"incident_hour_of_the_day": "Hour (0-23)", "fraud_pct": "Fraud Rate (%)"},
            color_discrete_sequence=["#C73E1D"],
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        heat = (
            filtered.groupby(["incident_severity", "police_report_available"], as_index=False)["fraud_flag"]
            .mean()
            .assign(fraud_pct=lambda d: (d["fraud_flag"] * 100).round(1))
        )
        heat_piv = heat.pivot(index="incident_severity", columns="police_report_available", values="fraud_pct")
        fig2 = px.imshow(
            heat_piv, text_auto=True, aspect="auto",
            color_continuous_scale="Reds",
            title="Fraud Rate (%) Heatmap: Severity vs. Police Report",
            labels=dict(color="Fraud %"),
        )
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        make_df = (
            filtered.groupby("auto_make", as_index=False)
            .agg(avg_claim=("total_claim_amount", "mean"), fraud_rate=("fraud_flag", "mean"))
            .sort_values("avg_claim", ascending=True)
        )
        fig3 = px.bar(
            make_df, x="avg_claim", y="auto_make", orientation="h",
            title="Average Claim Amount by Vehicle Make",
            labels={"avg_claim": "Avg Claim ($)", "auto_make": "Make"},
            color="fraud_rate", color_continuous_scale="Tealrose",
        )
        fig3.update_layout(height=370)
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        fig4 = px.scatter(
            filtered.sample(min(len(filtered), 600), random_state=42),
            x="policy_annual_premium", y="total_claim_amount",
            color="fraud_reported", opacity=0.65,
            title="Claim Amount vs. Annual Premium (Sample)",
            labels={"policy_annual_premium": "Annual Premium ($)", "total_claim_amount": "Total Claim ($)"},
            color_discrete_map={"N": "#2E86AB", "Y": "#C73E1D"},
        )
        fig4.update_layout(height=370)
        st.plotly_chart(fig4, use_container_width=True)

# ------------------------------------------------------------------
# TAB 3: Model Performance & Live Predictor
# ------------------------------------------------------------------
with tab3:
    clf_info = model_metrics["classification_fraud_detection"]
    reg_info = model_metrics["regression_claim_amount"]

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Fraud Detection Models (Best: {clf_info['best_model']})")
        st.dataframe(pd.DataFrame(clf_info["models"]).T.style.format("{:.4f}"), use_container_width=True)
    with col_b:
        st.subheader(f"Claim Amount Regressors (Best: {reg_info['best_model']})")
        st.caption(reg_info["anti_leakage_note"])
        st.dataframe(pd.DataFrame(reg_info["models"]).T.style.format("{:,.4f}"), use_container_width=True)

    st.divider()
    st.subheader("🧪 Interactive Claim Cost & Fraud Risk Estimator")
    with st.form("predict_form"):
        p1, p2, p3, p4 = st.columns(4)
        age = p1.number_input("Insured Age", 18, 85, 34)
        tenure = p2.number_input("Months as Customer", 1, 480, 28)
        premium = p3.number_input("Annual Premium ($)", 400.0, 3500.0, 1180.0, step=20.0)
        deductible = p4.selectbox("Policy Deductible ($)", [500, 1000, 2000], index=1)

        p5, p6, p7, p8 = st.columns(4)
        inc_type = p5.selectbox("Incident Type", sorted(df["incident_type"].unique()))
        severity = p6.selectbox("Incident Severity", ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"], index=2)
        make = p7.selectbox("Auto Make", sorted(df["auto_make"].unique()))
        auto_year = p8.number_input("Auto Year", 2000, 2026, 2020)

        p9, p10, p11, p12 = st.columns(4)
        police = p9.selectbox("Police Report Available", ["YES", "NO", "Unknown"], index=1)
        prop_dmg = p10.selectbox("Property Damage", ["YES", "NO", "Unknown"], index=0)
        witnesses = p11.selectbox("Witnesses", [0, 1, 2, 3], index=0)
        hour = p12.slider("Incident Hour (0-23)", 0, 23, 23)

        p13, p14, p15, p16 = st.columns(4)
        n_veh = p13.selectbox("Vehicles Involved", [1, 2, 3, 4], index=0)
        injuries = p14.selectbox("Bodily Injuries", [0, 1, 2], index=1)
        state = p15.selectbox("Policy State", sorted(df["policy_state"].unique()))
        csl = p16.selectbox("Policy CSL", ["100/300", "250/500", "500/1000"], index=1)

        submitted = st.form_submit_button("Predict Claim Amount & Fraud Risk", type="primary")

    if submitted:
        veh_age = max(0, 2025 - int(auto_year))
        is_late_night = int(hour >= 22 or hour <= 4)
        base_row = {
            "months_as_customer": tenure,
            "age": age,
            "policy_deductible": deductible,
            "policy_annual_premium": premium,
            "incident_hour_of_the_day": hour,
            "number_of_vehicles_involved": n_veh,
            "bodily_injuries": injuries,
            "witnesses": witnesses,
            "vehicle_age": veh_age,
            "incident_month": 11,
            "is_weekend": 1,
            "policy_state": state,
            "policy_csl": csl,
            "insured_sex": "MALE",
            "insured_education_level": "College",
            "insured_occupation": "tech-support",
            "incident_type": inc_type,
            "collision_type": "Not Applicable" if inc_type in ("Vehicle Theft", "Parked Car") else "Front Collision",
            "incident_severity": severity,
            "authorities_contacted": "None" if police == "NO" else "Police",
            "property_damage": prop_dmg,
            "police_report_available": police,
            "auto_make": make,
        }
        pred_claim = float(reg_model.predict(pd.DataFrame([base_row]))[0])
        pred_claim = max(500.0, pred_claim)

        clf_row = dict(base_row)
        clf_row.update({
            "total_claim_amount": pred_claim,
            "vehicle_claim": pred_claim * 0.65,
            "injury_claim": pred_claim * 0.20,
            "property_claim": pred_claim * 0.15,
            "claim_to_premium_ratio": pred_claim / max(premium, 1.0),
            "is_late_night": is_late_night,
        })
        fraud_prob = float(clf_model.predict_proba(pd.DataFrame([clf_row]))[0, 1])

        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated Total Claim", f"${pred_claim:,.2f}")
        r2.metric("Estimated Fraud Probability", f"{fraud_prob * 100:.1f}%")
        risk_label = "HIGH RISK (Flag for SIU)" if fraud_prob >= 0.55 else ("MEDIUM RISK (Manual Review)" if fraud_prob >= 0.30 else "LOW RISK (Fast-Track)")
        r3.metric("Recommended Action", risk_label)

# ------------------------------------------------------------------
# TAB 4: Data Explorer
# ------------------------------------------------------------------
with tab4:
    st.subheader(f"Filtered Cleaned Dataset ({len(filtered):,} rows)")
    st.dataframe(filtered.head(200), use_container_width=True, height=400)
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download Filtered Claims CSV",
        data=csv_bytes,
        file_name="auto_insurance_claims_filtered.csv",
        mime="text/csv",
    )
