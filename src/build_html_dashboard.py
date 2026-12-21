"""
Builds a self-contained, offline-ready Interactive HTML/Plotly Dashboard
(dashboard/interactive_dashboard.html) so reviewers can explore the dashboard
in any browser without running a Python server.
"""

from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "cleaned" / "auto_insurance_claims_cleaned.csv"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"
OUT_HTML = PROJECT_ROOT / "dashboard" / "interactive_dashboard.html"


def build_html_dashboard() -> None:
    df = pd.read_csv(DATA_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    total_claims = len(df)
    total_payout = df["total_claim_amount"].sum()
    avg_claim = df["total_claim_amount"].mean()
    fraud_rate = df["fraud_flag"].mean() * 100
    fraud_payout = df.loc[df["fraud_flag"] == 1, "total_claim_amount"].sum()
    avg_premium = df["policy_annual_premium"].mean()

    clf_best = metrics["classification_fraud_detection"]["best_model"]
    clf_auc = metrics["classification_fraud_detection"]["models"][clf_best]["roc_auc"]
    reg_best = metrics["regression_claim_amount"]["best_model"]
    reg_r2 = metrics["regression_claim_amount"]["models"][reg_best]["r2"]
    reg_mae = metrics["regression_claim_amount"]["models"][reg_best]["mae"]

    # 1. Monthly trend
    monthly = (
        df.groupby("incident_year_month", as_index=False)
        .agg(total_payout=("total_claim_amount", "sum"), claims=("policy_number", "count"), fraud_rate=("fraud_flag", "mean"))
        .sort_values("incident_year_month")
    )
    monthly["fraud_pct"] = (monthly["fraud_rate"] * 100).round(1)
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Bar(
        x=monthly["incident_year_month"], y=monthly["claims"],
        name="Claim Count", marker_color="#2E86AB", opacity=0.72, yaxis="y",
    ))
    fig_trend.add_trace(go.Scatter(
        x=monthly["incident_year_month"], y=monthly["total_payout"] / 1e6,
        name="Payout ($M)", mode="lines+markers", line=dict(color="#1E3A5F", width=2.8), yaxis="y2",
    ))
    fig_trend.update_layout(
        title="Monthly Claims Volume & Payout (2024–2025)",
        yaxis=dict(title="Claim Count"),
        yaxis2=dict(title="Payout ($M)", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=45, r=45, t=55, b=55),
        height=340,
        template="plotly_white",
    )

    # 2. Cost breakdown by severity
    sev_order = ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
    comp = df.groupby("incident_severity", as_index=False)[["vehicle_claim", "injury_claim", "property_claim"]].mean()
    comp_long = comp.melt(id_vars="incident_severity", var_name="Component", value_name="Avg USD")
    comp_long["Component"] = comp_long["Component"].replace({
        "vehicle_claim": "Vehicle Claim", "injury_claim": "Injury Claim", "property_claim": "Property Claim"
    })
    fig_sev = px.bar(
        comp_long, x="incident_severity", y="Avg USD", color="Component",
        category_orders={"incident_severity": sev_order},
        title="Avg Claim Cost Breakdown by Severity",
        color_discrete_sequence=["#1E3A5F", "#C73E1D", "#F18F01"],
        template="plotly_white",
    )
    fig_sev.update_layout(height=340, margin=dict(l=45, r=20, t=55, b=45), legend=dict(orientation="h", y=1.02, x=0))

    # 3. Fraud rate heatmap (Severity x Police Report)
    heat = (
        df.groupby(["incident_severity", "police_report_available"], as_index=False)["fraud_flag"]
        .mean()
        .assign(fraud_pct=lambda d: (d["fraud_flag"] * 100).round(1))
    )
    heat_piv = heat.pivot(index="incident_severity", columns="police_report_available", values="fraud_pct").reindex(sev_order)
    fig_heat = px.imshow(
        heat_piv, text_auto=True, aspect="auto", color_continuous_scale="Reds",
        title="Fraud Rate (%) — Severity vs. Police Report",
        labels=dict(x="Police Report", y="Severity", color="Fraud %"),
        template="plotly_white",
    )
    fig_heat.update_layout(height=340, margin=dict(l=110, r=25, t=55, b=45))

    # 4. State payout + fraud
    st_agg = (
        df.groupby("policy_state", as_index=False)
        .agg(total_payout=("total_claim_amount", "sum"), claims=("policy_number", "count"), fraud_rate=("fraud_flag", "mean"))
        .sort_values("total_payout", ascending=False)
    )
    st_agg["fraud_pct"] = (st_agg["fraud_rate"] * 100).round(1)
    fig_state = px.bar(
        st_agg, x="policy_state", y="total_payout", color="fraud_pct",
        title="Total Payout & Fraud Rate by State",
        labels={"policy_state": "State", "total_payout": "Total Payout ($)", "fraud_pct": "Fraud %"},
        color_continuous_scale="RdYlBu_r",
        template="plotly_white",
    )
    fig_state.update_layout(height=340, margin=dict(l=55, r=25, t=55, b=45))

    # 5. Hourly fraud curve
    hr = df.groupby("incident_hour_of_the_day", as_index=False)["fraud_flag"].mean()
    hr["fraud_pct"] = (hr["fraud_flag"] * 100).round(1)
    fig_hour = px.area(
        hr, x="incident_hour_of_the_day", y="fraud_pct",
        title="Fraud Rate (%) by Incident Hour of Day",
        labels={"incident_hour_of_the_day": "Hour (0–23)", "fraud_pct": "Fraud Rate (%)"},
        color_discrete_sequence=["#C73E1D"],
        template="plotly_white",
    )
    fig_hour.update_layout(height=330, margin=dict(l=45, r=20, t=55, b=45))

    # 6. Model comparison bar
    clf_df = pd.DataFrame(metrics["classification_fraud_detection"]["models"]).T.reset_index().rename(columns={"index": "Model"})
    clf_long = clf_df.melt(id_vars="Model", value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"], var_name="Metric", value_name="Score")
    fig_model = px.bar(
        clf_long, x="Model", y="Score", color="Metric", barmode="group",
        title="Fraud Detection Model Benchmarks (Held-Out Test Set)",
        color_discrete_sequence=["#1E3A5F", "#2E86AB", "#F18F01", "#2A9D8F", "#C73E1D"],
        template="plotly_white",
    )
    fig_model.update_layout(height=330, yaxis_range=[0, 1.0], margin=dict(l=45, r=20, t=55, b=45), legend=dict(orientation="h", y=1.02, x=0))

    # Convert figures to HTML divs (plotly.js included once via CDN + inline fallback note)
    def div_of(fig, include_js=False):
        return pio.to_html(fig, full_html=False, include_plotlyjs="inline" if include_js else False, config={"displayModeBar": False})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Auto Insurance Claims Study — Executive Dashboard</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #F1F5F9;
    color: #0F172A;
  }}
  header {{
    background: linear-gradient(120deg, #1E3A5F 0%, #2E86AB 100%);
    color: #FFFFFF;
    padding: 20px 32px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.14);
  }}
  header h1 {{ margin: 0; font-size: 1.65rem; letter-spacing: -0.01em; }}
  header p {{ margin: 6px 0 0; opacity: 0.9; font-size: 0.94rem; }}
  .container {{ max-width: 1440px; margin: 22px auto; padding: 0 24px 36px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin-bottom: 18px;
  }}
  .kpi-card {{
    background: #FFFFFF;
    border-radius: 12px;
    padding: 16px 18px;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #2E86AB;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
  }}
  .kpi-card.danger {{ border-top-color: #C73E1D; }}
  .kpi-card.success {{ border-top-color: #2A9D8F; }}
  .kpi-card.accent {{ border-top-color: #F18F01; }}
  .kpi-label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 600; }}
  .kpi-value {{ font-size: 1.55rem; font-weight: 700; color: #0F172A; margin-top: 6px; }}
  .kpi-sub {{ font-size: 0.78rem; color: #64748B; margin-top: 4px; }}
  .chart-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 16px;
    margin-bottom: 16px;
  }}
  .chart-card {{
    background: #FFFFFF;
    border-radius: 12px;
    padding: 10px 14px 6px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
  }}
  .footer-note {{
    text-align: center;
    font-size: 0.82rem;
    color: #64748B;
    margin-top: 18px;
  }}
  @media (max-width: 1000px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
  <header>
    <h1>Auto Insurance Claims Study — Executive Analytics Dashboard</h1>
    <p>Portfolio Performance, Fraud Risk Signals &amp; Predictive Modeling Summary &nbsp;|&nbsp; 2024–2025 Cleaned Dataset ({total_claims:,} Claims)</p>
  </header>
  <div class="container">
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Claims</div>
        <div class="kpi-value">{total_claims:,}</div>
        <div class="kpi-sub">10 U.S. states covered</div>
      </div>
      <div class="kpi-card accent">
        <div class="kpi-label">Total Payout</div>
        <div class="kpi-value">${total_payout / 1e6:,.2f}M</div>
        <div class="kpi-sub">Avg ${avg_claim:,.0f} / claim</div>
      </div>
      <div class="kpi-card danger">
        <div class="kpi-label">Fraud Exposure</div>
        <div class="kpi-value">{fraud_rate:.1f}%</div>
        <div class="kpi-sub">${fraud_payout / 1e6:,.2f}M flagged payout</div>
      </div>
      <div class="kpi-card success">
        <div class="kpi-label">Best Fraud Model</div>
        <div class="kpi-value">{clf_auc:.3f} AUC</div>
        <div class="kpi-sub">{clf_best}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Best Claim Regressor</div>
        <div class="kpi-value">{reg_r2:.3f} R²</div>
        <div class="kpi-sub">{reg_best} (MAE ${reg_mae:,.0f})</div>
      </div>
    </div>

    <div class="chart-grid">
      <div class="chart-card">{div_of(fig_trend, include_js=True)}</div>
      <div class="chart-card">{div_of(fig_sev)}</div>
    </div>
    <div class="chart-grid">
      <div class="chart-card">{div_of(fig_heat)}</div>
      <div class="chart-card">{div_of(fig_state)}</div>
    </div>
    <div class="chart-grid">
      <div class="chart-card">{div_of(fig_hour)}</div>
      <div class="chart-card">{div_of(fig_model)}</div>
    </div>

    <div class="footer-note">
      Auto Insurance Claims Study &bull; Average Annual Premium: ${avg_premium:,.2f} &bull; Built with Python, scikit-learn, Plotly &amp; Streamlit
    </div>
  </div>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[OK] Saved self-contained HTML dashboard: {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_html_dashboard()
