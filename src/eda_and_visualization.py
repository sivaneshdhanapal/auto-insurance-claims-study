"""
Exploratory Data Analysis & Visualization Pipeline.

Performs statistical testing and generates publication-grade charts saved to
outputs/charts/ along with a text summary in outputs/reports/.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned" / "auto_insurance_claims_cleaned.csv"
QUALITY_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "data_quality_report.json"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "reports" / "statistical_analysis_summary.txt"

# Clean executive theme
PALETTE = {
    "primary": "#1E3A5F",
    "secondary": "#2E86AB",
    "accent": "#F18F01",
    "danger": "#C73E1D",
    "success": "#2A9D8F",
    "neutral": "#6C757D",
    "light_bg": "#F8FAFC",
}

sns.set_theme(style="whitegrid", font_scale=1.02)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": PALETTE["light_bg"],
    "axes.edgecolor": "#CBD5E1",
    "axes.titleweight": "bold",
    "axes.titlesize": 12.5,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.75,
})


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = CHARTS_DIR / filename
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [chart] {out.name}")


def plot_01_data_cleaning_summary(report: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Missing / placeholder counts before cleaning
    miss = report["raw_missing_or_placeholder_by_col"]
    cols = list(miss.keys())
    counts = list(miss.values())
    order = np.argsort(counts)
    cols = [cols[i] for i in order]
    counts = [counts[i] for i in order]

    bars = axes[0].barh(cols, counts, color=PALETTE["secondary"], edgecolor="white")
    axes[0].set_title("Missing & '?' Placeholder Cells (Raw Data)")
    axes[0].set_xlabel("Affected Records")
    for bar, val in zip(bars, counts):
        axes[0].text(val + 6, bar.get_y() + bar.get_height() / 2, f"{val}", va="center", fontsize=9.5, fontweight="bold")

    # Right: Summary of issues resolved
    labels = [
        "Duplicates\nRemoved",
        "Invalid Ages\nFixed",
        "Invalid\nPremiums",
        "Claim Total\nMismatches",
        "IQR Outliers\nFlagged",
        "Claims\nWinsorized",
    ]
    vals = [
        report["duplicates_removed"],
        report["invalid_age_count"],
        report["invalid_premium_count"],
        report["claim_total_mismatches_fixed"],
        report["iqr_outlier_count"],
        report["vehicle_claim_winsorized_rows"],
    ]
    colors = [PALETTE["danger"], PALETTE["accent"], PALETTE["accent"], PALETTE["secondary"], PALETTE["primary"], PALETTE["success"]]
    bars2 = axes[1].bar(labels, vals, color=colors, edgecolor="white")
    axes[1].set_title("Data Quality Issues Audited & Resolved")
    axes[1].set_ylabel("Count")
    axes[1].tick_params(axis="x", labelsize=8.8)
    for bar, val in zip(bars2, vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        f"Data Cleaning Audit  |  Raw: {report['raw_shape']['rows']:,} x {report['raw_shape']['columns']}  ->  "
        f"Cleaned: {report['clean_shape']['rows']:,} x {report['clean_shape']['columns']}  (0 Nulls, 0 Duplicates)",
        fontsize=13.5, fontweight="bold", y=1.03, color=PALETTE["primary"],
    )
    plt.tight_layout()
    save_fig(fig, "01_data_cleaning_summary.png")


def plot_02_claim_amount_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Distribution split by fraud
    for label, color, name in [("N", PALETTE["secondary"], "Legitimate (N)"), ("Y", PALETTE["danger"], "Fraud Reported (Y)")]:
        sub = df[df["fraud_reported"] == label]["total_claim_amount"]
        sns.histplot(sub, kde=True, bins=32, ax=axes[0], color=color, alpha=0.45, label=f"{name} (n={len(sub):,})", stat="density")
    axes[0].axvline(df["total_claim_amount"].mean(), color=PALETTE["primary"], linestyle="--", linewidth=1.8, label=f"Mean: ${df['total_claim_amount'].mean():,.0f}")
    axes[0].axvline(df["total_claim_amount"].median(), color=PALETTE["accent"], linestyle=":", linewidth=2.0, label=f"Median: ${df['total_claim_amount'].median():,.0f}")
    axes[0].set_title("Total Claim Amount Distribution by Fraud Status")
    axes[0].set_xlabel("Total Claim Amount (USD)")
    axes[0].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend(fontsize=8.8)

    # Right: Average claim component breakdown by severity
    sev_order = ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
    comp = df.groupby("incident_severity")[["vehicle_claim", "injury_claim", "property_claim"]].mean().reindex(sev_order)
    comp.plot(
        kind="bar", stacked=True, ax=axes[1],
        color=[PALETTE["primary"], PALETTE["danger"], PALETTE["accent"]],
        edgecolor="white", width=0.65,
    )
    axes[1].set_title("Average Claim Breakdown by Incident Severity")
    axes[1].set_xlabel("Incident Severity")
    axes[1].set_ylabel("Average Claim Amount (USD)")
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(["Vehicle Claim", "Injury Claim", "Property Claim"], fontsize=9)
    for i, total in enumerate(comp.sum(axis=1)):
        axes[1].text(i, total + 1200, f"${total:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Claim Amount Distributions & Severity Cost Composition", fontsize=13.5, fontweight="bold", y=1.03, color=PALETTE["primary"])
    plt.tight_layout()
    save_fig(fig, "02_claim_amount_distribution.png")


def plot_03_claims_by_incident_and_severity(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # Left: Total payout and count by incident type
    type_stats = (
        df.groupby("incident_type")
        .agg(claims=("policy_number", "count"), total_payout=("total_claim_amount", "sum"), avg_claim=("total_claim_amount", "mean"))
        .sort_values("total_payout", ascending=True)
    )
    bars = axes[0].barh(type_stats.index, type_stats["total_payout"] / 1e6, color=PALETTE["primary"], edgecolor="white")
    axes[0].set_title("Total Claims Payout by Incident Type")
    axes[0].set_xlabel("Total Payout ($ Millions)")
    for bar, (_, row) in zip(bars, type_stats.iterrows()):
        axes[0].text(
            bar.get_width() + 0.35, bar.get_y() + bar.get_height() / 2,
            f"${row['total_payout']/1e6:.1f}M  ({int(row['claims']):,} claims)",
            va="center", fontsize=8.8, fontweight="bold",
        )
    axes[0].set_xlim(0, type_stats["total_payout"].max() / 1e6 * 1.38)

    # Right: Boxplot of claim amount by incident type
    order = type_stats.index[::-1].tolist()
    sns.boxplot(
        data=df, y="incident_type", x="total_claim_amount", order=order,
        hue="incident_type", palette="Blues_r", legend=False, ax=axes[1],
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35},
    )
    axes[1].set_title("Claim Amount Spread by Incident Type")
    axes[1].set_xlabel("Total Claim Amount (USD)")
    axes[1].set_ylabel("")
    axes[1].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

    fig.suptitle("Claims Volume, Payout & Spread Across Incident Categories", fontsize=13.5, fontweight="bold", y=1.03, color=PALETTE["primary"])
    plt.tight_layout()
    save_fig(fig, "03_claims_by_incident_and_severity.png")


def plot_04_fraud_rate_analysis(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    overall_rate = df["fraud_flag"].mean() * 100

    # 1. Fraud rate by Incident Severity
    sev_order = ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
    sev_fraud = df.groupby("incident_severity")["fraud_flag"].mean().reindex(sev_order) * 100
    bars = axes[0, 0].bar(sev_fraud.index, sev_fraud.values, color=[PALETTE["success"], PALETTE["secondary"], PALETTE["accent"], PALETTE["danger"]], edgecolor="white")
    axes[0, 0].axhline(overall_rate, color=PALETTE["primary"], linestyle="--", label=f"Overall: {overall_rate:.1f}%")
    axes[0, 0].set_title("Fraud Rate by Incident Severity")
    axes[0, 0].set_ylabel("Fraud Rate (%)")
    axes[0, 0].tick_params(axis="x", rotation=12)
    axes[0, 0].legend(fontsize=8.5)
    for b, v in zip(bars, sev_fraud.values):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)

    # 2. Fraud rate by Police Report Availability
    pol_fraud = df.groupby("police_report_available")["fraud_flag"].mean().sort_values(ascending=False) * 100
    bars = axes[0, 1].bar(pol_fraud.index, pol_fraud.values, color=[PALETTE["danger"], PALETTE["accent"], PALETTE["success"]], edgecolor="white")
    axes[0, 1].axhline(overall_rate, color=PALETTE["primary"], linestyle="--", label=f"Overall: {overall_rate:.1f}%")
    axes[0, 1].set_title("Fraud Rate by Police Report Availability")
    axes[0, 1].set_ylabel("Fraud Rate (%)")
    axes[0, 1].legend(fontsize=8.5)
    for b, v in zip(bars, pol_fraud.values):
        axes[0, 1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)

    # 3. Fraud rate by Witnesses Count
    wit_fraud = df.groupby("witnesses")["fraud_flag"].mean() * 100
    bars = axes[1, 0].bar(wit_fraud.index.astype(str), wit_fraud.values, color=PALETTE["secondary"], edgecolor="white")
    axes[1, 0].axhline(overall_rate, color=PALETTE["primary"], linestyle="--", label=f"Overall: {overall_rate:.1f}%")
    axes[1, 0].set_title("Fraud Rate by Number of Witnesses")
    axes[1, 0].set_xlabel("Witnesses Present")
    axes[1, 0].set_ylabel("Fraud Rate (%)")
    axes[1, 0].legend(fontsize=8.5)
    for b, v in zip(bars, wit_fraud.values):
        axes[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)

    # 4. Fraud rate by Hour of Day
    hr_fraud = df.groupby("incident_hour_of_the_day")["fraud_flag"].mean() * 100
    axes[1, 1].plot(hr_fraud.index, hr_fraud.values, marker="o", linewidth=2.2, color=PALETTE["danger"])
    axes[1, 1].axvspan(22, 23.5, color=PALETTE["danger"], alpha=0.10, label="Late-Night Window (22:00-04:59)")
    axes[1, 1].axvspan(-0.5, 4.5, color=PALETTE["danger"], alpha=0.10)
    axes[1, 1].axhline(overall_rate, color=PALETTE["primary"], linestyle="--", label=f"Overall: {overall_rate:.1f}%")
    axes[1, 1].set_title("Fraud Rate by Incident Hour of Day")
    axes[1, 1].set_xlabel("Hour of Day (0-23)")
    axes[1, 1].set_ylabel("Fraud Rate (%)")
    axes[1, 1].set_xticks(range(0, 24, 2))
    axes[1, 1].legend(fontsize=8.3)

    fig.suptitle("Key Fraud Risk Signals Across Severity, Evidence & Time of Day", fontsize=14, fontweight="bold", y=1.01, color=PALETTE["primary"])
    plt.tight_layout()
    save_fig(fig, "04_fraud_rate_analysis.png")


def plot_05_demographics_and_vehicle_age(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.1))

    # 1. Avg claim by Auto Make
    make_stats = df.groupby("auto_make")["total_claim_amount"].mean().sort_values(ascending=True)
    colors = [PALETTE["danger"] if m in {"BMW", "Mercedes", "Audi"} else PALETTE["secondary"] for m in make_stats.index]
    axes[0].barh(make_stats.index, make_stats.values, color=colors, edgecolor="white")
    axes[0].set_title("Avg Claim by Auto Make\n(Red = Luxury Brand)")
    axes[0].set_xlabel("Average Claim (USD)")
    axes[0].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

    # 2. Age Group vs Avg Claim & Fraud Rate
    age_order = ["18-25", "26-35", "36-45", "46-55", "56+"]
    age_agg = df.groupby("age_group").agg(avg_claim=("total_claim_amount", "mean"), fraud_rate=("fraud_flag", "mean")).reindex(age_order)
    axes[1].bar(age_agg.index, age_agg["avg_claim"], color=PALETTE["primary"], alpha=0.88, edgecolor="white", label="Avg Claim ($)")
    axes[1].set_title("Avg Claim & Fraud Rate by Age Group")
    axes[1].set_xlabel("Insured Age Group")
    axes[1].set_ylabel("Average Claim (USD)", color=PALETTE["primary"])
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax2 = axes[1].twinx()
    ax2.plot(age_agg.index, age_agg["fraud_rate"] * 100, color=PALETTE["accent"], marker="D", linewidth=2.3, label="Fraud Rate (%)")
    ax2.set_ylabel("Fraud Rate (%)", color=PALETTE["accent"])
    ax2.grid(False)

    # 3. Customer Tenure vs Fraud Rate
    tenure_order = ["0-2 yrs", "2-5 yrs", "5-10 yrs", "10-20 yrs", "20+ yrs"]
    ten_fraud = df.groupby("tenure_group")["fraud_flag"].mean().reindex(tenure_order) * 100
    bars = axes[2].bar(ten_fraud.index, ten_fraud.values, color=PALETTE["success"], edgecolor="white")
    axes[2].set_title("Fraud Rate by Customer Tenure")
    axes[2].set_xlabel("Customer Tenure")
    axes[2].set_ylabel("Fraud Rate (%)")
    axes[2].tick_params(axis="x", rotation=15)
    for b, v in zip(bars, ten_fraud.values):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)

    fig.suptitle("Portfolio Segmentation: Vehicle Brand, Insured Age & Customer Tenure", fontsize=13.5, fontweight="bold", y=1.03, color=PALETTE["primary"])
    plt.tight_layout()
    save_fig(fig, "05_demographics_and_vehicle_age.png")


def plot_06_monthly_claims_trend(df: pd.DataFrame) -> None:
    monthly = (
        df.groupby("incident_year_month")
        .agg(
            claim_count=("policy_number", "count"),
            total_payout=("total_claim_amount", "sum"),
            fraud_rate=("fraud_flag", "mean"),
        )
        .sort_index()
    )
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=True)

    x = np.arange(len(monthly))
    axes[0].bar(x, monthly["claim_count"], color=PALETTE["secondary"], alpha=0.82, label="Monthly Claim Count")
    axes[0].set_ylabel("Claim Count", color=PALETTE["secondary"])
    axes[0].set_title("Monthly Claims Volume & Total Payout (2024 - 2025)")
    ax0r = axes[0].twinx()
    ax0r.plot(x, monthly["total_payout"] / 1e6, color=PALETTE["primary"], marker="o", linewidth=2.2, label="Total Payout ($M)")
    ax0r.set_ylabel("Total Payout ($M)", color=PALETTE["primary"])
    ax0r.grid(False)
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax0r.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    axes[1].plot(x, monthly["fraud_rate"] * 100, color=PALETTE["danger"], marker="s", linewidth=2.2, label="Monthly Fraud Rate (%)")
    avg_fr = df["fraud_flag"].mean() * 100
    axes[1].axhline(avg_fr, color=PALETTE["neutral"], linestyle="--", linewidth=1.4, label=f"24-Month Avg: {avg_fr:.1f}%")
    axes[1].fill_between(x, monthly["fraud_rate"] * 100, avg_fr, where=(monthly["fraud_rate"] * 100 >= avg_fr), color=PALETTE["danger"], alpha=0.14)
    axes[1].set_title("Monthly Fraud Rate Trend (%)")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(monthly.index, rotation=45, ha="right", fontsize=8.8)
    axes[1].legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    save_fig(fig, "06_monthly_claims_trend.png")


def plot_07_correlation_heatmap(df: pd.DataFrame) -> None:
    num_cols = [
        "months_as_customer", "age", "policy_deductible", "policy_annual_premium",
        "incident_hour_of_the_day", "number_of_vehicles_involved", "bodily_injuries",
        "witnesses", "vehicle_age", "total_claim_amount", "injury_claim",
        "property_claim", "vehicle_claim", "claim_to_premium_ratio", "fraud_flag",
    ]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(11.5, 9))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, square=True, linewidths=0.5, cbar_kws={"shrink": 0.78},
        annot_kws={"size": 7.8}, ax=ax,
    )
    ax.set_title("Correlation Matrix of Numeric Features & Fraud Flag", fontsize=13.5, fontweight="bold", pad=12, color=PALETTE["primary"])
    plt.xticks(rotation=35, ha="right", fontsize=8.8)
    plt.yticks(fontsize=8.8)
    plt.tight_layout()
    save_fig(fig, "07_correlation_heatmap.png")


def run_statistical_tests(df: pd.DataFrame) -> str:
    lines = []
    lines.append("=" * 68)
    lines.append("AUTO INSURANCE CLAIMS - STATISTICAL ANALYSIS SUMMARY")
    lines.append("=" * 68)
    lines.append(f"Total Clean Claims Analyzed : {len(df):,}")
    lines.append(f"Date Range                  : {df['incident_date'].min()} to {df['incident_date'].max()}")
    lines.append(f"States Covered              : {df['policy_state'].nunique()} ({', '.join(sorted(df['policy_state'].unique()))})")
    lines.append(f"Total Claims Payout         : ${df['total_claim_amount'].sum():,.2f}")
    lines.append(f"Average Claim Amount        : ${df['total_claim_amount'].mean():,.2f}")
    lines.append(f"Median Claim Amount         : ${df['total_claim_amount'].median():,.2f}")
    lines.append(f"Std Dev Claim Amount        : ${df['total_claim_amount'].std():,.2f}")
    lines.append(f"Average Annual Premium      : ${df['policy_annual_premium'].mean():,.2f}")
    lines.append(f"Fraud Cases Reported        : {int(df['fraud_flag'].sum()):,} ({df['fraud_flag'].mean()*100:.2f}%)")
    lines.append(f"Estimated Fraud Payout      : ${df.loc[df['fraud_flag']==1, 'total_claim_amount'].sum():,.2f}")
    lines.append("")

    # T-test: Claim amount for Fraud vs Non-Fraud
    fraud_amt = df.loc[df["fraud_flag"] == 1, "total_claim_amount"]
    legit_amt = df.loc[df["fraud_flag"] == 0, "total_claim_amount"]
    t_stat, t_p = stats.ttest_ind(fraud_amt, legit_amt, equal_var=False)
    lines.append("1. Welch's t-test: Total Claim Amount (Fraud vs. Legitimate)")
    lines.append(f"   Fraud Mean     : ${fraud_amt.mean():,.2f}  |  Legitimate Mean: ${legit_amt.mean():,.2f}")
    lines.append(f"   t-statistic    : {t_stat:.4f}  |  p-value: {t_p:.3e}  ({'Significant' if t_p < 0.05 else 'Not Significant'})")
    lines.append("")

    # Chi-square: Fraud vs Incident Severity
    ct_sev = pd.crosstab(df["incident_severity"], df["fraud_reported"])
    chi2_sev, p_sev, dof_sev, _ = stats.chi2_contingency(ct_sev)
    lines.append("2. Chi-Square Test: Fraud Reported vs. Incident Severity")
    lines.append(f"   chi2 = {chi2_sev:.4f}, dof = {dof_sev}, p-value = {p_sev:.3e} ({'Significant' if p_sev < 0.05 else 'Not Significant'})")
    lines.append("")

    # Chi-square: Fraud vs Police Report Available
    ct_pol = pd.crosstab(df["police_report_available"], df["fraud_reported"])
    chi2_pol, p_pol, dof_pol, _ = stats.chi2_contingency(ct_pol)
    lines.append("3. Chi-Square Test: Fraud Reported vs. Police Report Available")
    lines.append(f"   chi2 = {chi2_pol:.4f}, dof = {dof_pol}, p-value = {p_pol:.3e} ({'Significant' if p_pol < 0.05 else 'Not Significant'})")
    lines.append("")

    # ANOVA: Total Claim Amount across Incident Severity
    groups = [g["total_claim_amount"].values for _, g in df.groupby("incident_severity")]
    f_stat, p_anova = stats.f_oneway(*groups)
    lines.append("4. One-Way ANOVA: Total Claim Amount across Incident Severity")
    lines.append(f"   F-statistic = {f_stat:.4f}, p-value = {p_anova:.3e} ({'Significant' if p_anova < 0.05 else 'Not Significant'})")
    lines.append("")

    # Top 5 states by payout
    lines.append("5. Top 5 States by Total Claims Payout")
    st_tbl = df.groupby("policy_state").agg(
        claims=("policy_number", "count"),
        total_payout=("total_claim_amount", "sum"),
        avg_claim=("total_claim_amount", "mean"),
        fraud_rate=("fraud_flag", "mean"),
    ).sort_values("total_payout", ascending=False).head(5)
    for st, row in st_tbl.iterrows():
        lines.append(f"   {st}: {int(row['claims']):3d} claims | Total ${row['total_payout']:12,.2f} | Avg ${row['avg_claim']:9,.2f} | Fraud {row['fraud_rate']*100:5.1f}%")
    lines.append("")

    # Luxury vs non-luxury
    lux = df["auto_make"].isin(["BMW", "Mercedes", "Audi"])
    lines.append("6. Luxury vs. Non-Luxury Vehicle Claims")
    lines.append(f"   Luxury Avg Claim     : ${df.loc[lux, 'total_claim_amount'].mean():,.2f} (n={int(lux.sum())})")
    lines.append(f"   Non-Luxury Avg Claim : ${df.loc[~lux, 'total_claim_amount'].mean():,.2f} (n={int((~lux).sum())})")
    return "\n".join(lines)


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEANED_PATH)
    report = json.loads(QUALITY_REPORT_PATH.read_text(encoding="utf-8"))

    print("Generating EDA charts...")
    plot_01_data_cleaning_summary(report)
    plot_02_claim_amount_distribution(df)
    plot_03_claims_by_incident_and_severity(df)
    plot_04_fraud_rate_analysis(df)
    plot_05_demographics_and_vehicle_age(df)
    plot_06_monthly_claims_trend(df)
    plot_07_correlation_heatmap(df)

    summary_text = run_statistical_tests(df)
    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text)
    print(f"\n[OK] Saved statistical summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
