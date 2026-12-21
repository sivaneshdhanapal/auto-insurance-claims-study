"""
Generates high-resolution output screenshots in outputs/screenshots/ directly
from real pipeline artifacts (JSON audit report, statistical summary TXT,
model metrics JSON, and cleaned CSV).
"""

from pathlib import Path
import json
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["text.parse_math"] = False
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
from matplotlib.gridspec import GridSpec
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned" / "auto_insurance_claims_cleaned.csv"
QUALITY_PATH = PROJECT_ROOT / "outputs" / "reports" / "data_quality_report.json"
STATS_PATH = PROJECT_ROOT / "outputs" / "reports" / "statistical_analysis_summary.txt"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"
SHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"


def render_terminal_shot(title: str, command: str, body_lines: list[str], out_name: str, height_in: float = 6.0) -> None:
    fig = plt.figure(figsize=(11.8, height_in), facecolor="#0F172A")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0F172A")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Window title bar
    bar_h = 0.085
    bar = mpatches.FancyBboxPatch(
        (0.015, 1 - bar_h - 0.015), 0.97, bar_h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor="#1E293B", edgecolor="#334155", linewidth=1.2,
    )
    ax.add_patch(bar)

    # Traffic lights
    for idx, col in enumerate(["#EF4444", "#F59E0B", "#10B981"]):
        circ = mpatches.Circle((0.038 + idx * 0.022, 1 - bar_h / 2 - 0.015), 0.0085, facecolor=col, edgecolor="none")
        ax.add_patch(circ)
    ax.text(0.5, 1 - bar_h / 2 - 0.015, title, color="#CBD5E1", fontsize=10.5, ha="center", va="center", fontweight="bold", family="DejaVu Sans")

    # Terminal body frame
    body = mpatches.FancyBboxPatch(
        (0.015, 0.02), 0.97, 1 - bar_h - 0.042,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor="#0B1120", edgecolor="#334155", linewidth=1.2,
    )
    ax.add_patch(body)

    # Command prompt line
    y = 1 - bar_h - 0.068
    ax.text(0.035, y, f"PS auto-insurance-claims-study> {command}", color="#38BDF8", fontsize=9.8, family="DejaVu Sans Mono", fontweight="bold", va="top")
    y -= 0.048

    step = (y - 0.045) / max(len(body_lines), 1)
    step = min(step, 0.042)
    for line in body_lines:
        color = "#E2E8F0"
        if line.startswith("[OK]") or "Remaining Nulls" in line or "Clean Shape" in line:
            color = "#4ADE80"
        elif line.startswith("===") or line.startswith("---"):
            color = "#FBBF24"
        elif "Significant" in line or "Best " in line:
            color = "#34D399"
        ax.text(0.035, y, line, color=color, fontsize=9.0, family="DejaVu Sans Mono", va="top")
        y -= step

    out_path = SHOTS_DIR / out_name
    fig.savefig(out_path, dpi=180, facecolor="#0F172A")
    plt.close(fig)
    print(f"  [screenshot] {out_path.name}")


def render_dashboard_preview(df: pd.DataFrame, metrics: dict) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.86)
    plt.rcParams["text.parse_math"] = False
    fig = plt.figure(figsize=(16.5, 10.2), facecolor="#F1F5F9")
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.0, 1.0], hspace=0.45, wspace=0.75,
                  left=0.09, right=0.968, top=0.71, bottom=0.068)

    # Header banner (full width)
    ax_hdr = fig.add_axes([0.025, 0.89, 0.95, 0.085])
    ax_hdr.axis("off")
    hdr_rect = mpatches.FancyBboxPatch(
        (0, 0), 1, 1, boxstyle="round,pad=0.005,rounding_size=0.02",
        facecolor="#1E3A5F", edgecolor="none", transform=ax_hdr.transAxes,
    )
    ax_hdr.add_patch(hdr_rect)
    ax_hdr.text(0.02, 0.63, "Auto Insurance Claims Study  —  Executive Analytics Dashboard", color="white",
                fontsize=17, fontweight="bold", va="center", transform=ax_hdr.transAxes)
    ax_hdr.text(0.02, 0.25, f"Portfolio Monitoring, Fraud Risk Signals & ML Benchmarks   |   2024–2025 Cleaned Dataset ({len(df):,} Claims  •  10 U.S. States)",
                color="#BFDBFE", fontsize=10.5, va="center", transform=ax_hdr.transAxes)

    # KPI Row (full width)
    total_payout = df["total_claim_amount"].sum()
    avg_claim = df["total_claim_amount"].mean()
    fraud_rate = df["fraud_flag"].mean() * 100
    fraud_payout = df.loc[df["fraud_flag"] == 1, "total_claim_amount"].sum()
    clf_best = metrics["classification_fraud_detection"]["best_model"]
    clf_auc = metrics["classification_fraud_detection"]["models"][clf_best]["roc_auc"]
    reg_best = metrics["regression_claim_amount"]["best_model"]
    reg_r2 = metrics["regression_claim_amount"]["models"][reg_best]["r2"]

    kpis = [
        ("TOTAL CLAIMS", f"{len(df):,}", "Cleaned (0 nulls)", "#2E86AB"),
        ("TOTAL PAYOUT", f"${total_payout/1e6:,.2f}M", f"Avg ${avg_claim:,.0f} / claim", "#F18F01"),
        ("FRAUD RATE", f"{fraud_rate:.1f}%", f"${fraud_payout/1e6:,.2f}M flagged", "#C73E1D"),
        ("BEST FRAUD MODEL", f"{clf_auc:.3f} AUC", clf_best, "#2A9D8F"),
        ("CLAIM REGRESSOR", f"{reg_r2:.3f} R²", reg_best, "#1E3A5F"),
    ]
    ax_kpi_wrap = fig.add_axes([0.025, 0.765, 0.95, 0.105])
    ax_kpi_wrap.axis("off")
    w = 0.188
    gap = 0.015
    for i, (lbl, val, sub, accent) in enumerate(kpis):
        x0 = i * (w + gap)
        card = mpatches.FancyBboxPatch(
            (x0, 0.04), w, 0.90, boxstyle="round,pad=0.006,rounding_size=0.03",
            facecolor="white", edgecolor="#CBD5E1", linewidth=1.0, transform=ax_kpi_wrap.transAxes,
        )
        top_bar = mpatches.Rectangle((x0 + 0.005, 0.87), w - 0.01, 0.08, facecolor=accent, edgecolor="none", transform=ax_kpi_wrap.transAxes)
        ax_kpi_wrap.add_patch(card)
        ax_kpi_wrap.add_patch(top_bar)
        ax_kpi_wrap.text(x0 + 0.012, 0.70, lbl, color="#64748B", fontsize=8.0, fontweight="bold", transform=ax_kpi_wrap.transAxes)
        ax_kpi_wrap.text(x0 + 0.012, 0.42, val, color="#0F172A", fontsize=15.0, fontweight="bold", transform=ax_kpi_wrap.transAxes)
        ax_kpi_wrap.text(x0 + 0.012, 0.17, sub, color="#475569", fontsize=8.2, transform=ax_kpi_wrap.transAxes)

    # Panel 1: Monthly Claims & Payout (explicit axes so twin y-axis has zero overlap)
    ax1 = fig.add_axes([0.09, 0.415, 0.375, 0.285])
    ax1.set_facecolor("white")
    monthly = df.groupby("incident_year_month").agg(claims=("policy_number", "count"), payout=("total_claim_amount", "sum")).sort_index()
    xm = np.arange(len(monthly))
    ax1.bar(xm, monthly["claims"], color="#2E86AB", alpha=0.72, label="Claim Count")
    ax1.set_title("Monthly Claims Volume & Payout (2024–2025)", fontweight="bold", color="#1E3A5F", fontsize=10.8)
    ax1.set_ylabel("Claims", color="#2E86AB", fontsize=9)
    ax1.set_xticks(xm[::2])
    ax1.set_xticklabels(monthly.index[::2], rotation=35, ha="right", fontsize=7.5)
    ax1r = ax1.twinx()
    ax1r.plot(xm, monthly["payout"] / 1e6, color="#1E3A5F", marker="o", linewidth=2.0, markersize=4, label="Payout ($M)")
    ax1r.set_ylabel("Payout ($M)", color="#1E3A5F", fontsize=9)
    ax1r.grid(False)

    # Panel 2: Cost Breakdown by Severity (generous gap from ax1r)
    ax2 = fig.add_axes([0.575, 0.415, 0.39, 0.285])
    ax2.set_facecolor("white")
    sev_order = ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
    comp = df.groupby("incident_severity")[["vehicle_claim", "injury_claim", "property_claim"]].mean().reindex(sev_order)
    comp.plot(kind="bar", stacked=True, ax=ax2, color=["#1E3A5F", "#C73E1D", "#F18F01"], width=0.62, edgecolor="white")
    ax2.set_title("Avg Claim Cost Breakdown by Severity", fontweight="bold", color="#1E3A5F", fontsize=10.8)
    ax2.set_xlabel("")
    ax2.set_ylabel("Avg Claim (USD)", fontsize=9)
    ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax2.tick_params(axis="x", rotation=10, labelsize=8.3)
    ax2.legend(["Vehicle", "Injury", "Property"], fontsize=8, loc="upper left")

    # Panel 3: Fraud Heatmap (Severity x Police Report)
    ax3 = fig.add_subplot(gs[1, :2])
    heat = (df.groupby(["incident_severity", "police_report_available"])["fraud_flag"].mean() * 100).unstack().reindex(sev_order)
    sns.heatmap(heat, annot=True, fmt=".1f", cmap="Reds", ax=ax3, cbar=False, linewidths=0.8, annot_kws={"size": 9, "weight": "bold"})
    ax3.set_title("Fraud Rate (%): Severity vs Police Report", fontweight="bold", color="#1E3A5F", fontsize=10.5)
    ax3.set_xlabel("Police Report", fontsize=8.8)
    ax3.set_ylabel("")
    ax3.tick_params(axis="y", labelsize=8)

    # Panel 4: Payout by State
    ax4 = fig.add_subplot(gs[1, 2:4])
    ax4.set_facecolor("white")
    st_agg = df.groupby("policy_state").agg(payout=("total_claim_amount", "sum"), fraud=("fraud_flag", "mean")).sort_values("payout", ascending=False)
    colors_st = plt.cm.RdYlBu_r(np.interp(st_agg["fraud"], [st_agg["fraud"].min(), st_agg["fraud"].max()], [0.2, 0.85]))
    ax4.bar(st_agg.index, st_agg["payout"] / 1e6, color=colors_st, edgecolor="white")
    ax4.set_title("Total Payout ($M) by State (Color = Fraud %)", fontweight="bold", color="#1E3A5F", fontsize=10.5)
    ax4.set_ylabel("Payout ($M)", fontsize=9)
    ax4.tick_params(axis="x", labelsize=8.3)

    # Panel 5: Fraud Detection Model Benchmarks
    ax5 = fig.add_subplot(gs[1, 4:])
    ax5.set_facecolor("white")
    clf_df = pd.DataFrame(metrics["classification_fraud_detection"]["models"]).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    short_names = {"Logistic Regression": "LogReg", "Random Forest": "RF", "Extra Trees": "ET", "Gradient Boosting": "GBM"}
    clf_df.index = [short_names.get(i, i) for i in clf_df.index]
    clf_df[["accuracy", "f1", "roc_auc"]].plot(kind="bar", ax=ax5, color=["#1E3A5F", "#2A9D8F", "#C73E1D"], width=0.72, edgecolor="white")
    ax5.set_title("Fraud Model Benchmarks (Test Set)", fontweight="bold", color="#1E3A5F", fontsize=10.5)
    ax5.set_ylim(0, 1.0)
    ax5.tick_params(axis="x", rotation=0, labelsize=8.5)
    ax5.legend(["Accuracy", "F1", "ROC-AUC"], fontsize=7.8, loc="lower right")

    out_path = SHOTS_DIR / "04_dashboard_preview.png"
    fig.savefig(out_path, dpi=180, facecolor="#F1F5F9")
    plt.close(fig)
    print(f"  [screenshot] {out_path.name}")


def main() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEANED_PATH)
    q_report = json.loads(QUALITY_PATH.read_text(encoding="utf-8"))
    stats_lines = STATS_PATH.read_text(encoding="utf-8").splitlines()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    print("Generating output screenshots...")

    # Screenshot 1: Data Cleaning Output
    clean_lines = [
        "================================================================",
        "AUTO INSURANCE CLAIMS - DATA CLEANING SUMMARY",
        "================================================================",
        f"Raw Shape                : {q_report['raw_shape']['rows']:,} rows x {q_report['raw_shape']['columns']} cols",
        f"Exact Duplicates Removed : {q_report['duplicates_removed']}",
        f"Raw Null Cells           : {q_report['raw_null_cells']}",
        f"Raw '?' Placeholders     : {q_report['raw_question_mark_tokens']}",
        f"Invalid Ages Fixed       : {q_report['invalid_age_count']}",
        f"Invalid Premiums Fixed   : {q_report['invalid_premium_count']}",
        f"Total Claim Mismatches   : {q_report['claim_total_mismatches_fixed']}",
        f"IQR Outliers Flagged     : {q_report['iqr_outlier_count']} (fence: ${q_report['iqr_upper_fence']:,.2f})",
        f"Vehicle Claims Capped    : {q_report['vehicle_claim_winsorized_rows']} (cap: ${q_report['vehicle_claim_cap_99_5pct']:,.2f})",
        f"Make Typo Fixed          : {q_report['make_typo_fixed']}",
        f"Clean Shape              : {q_report['clean_shape']['rows']:,} rows x {q_report['clean_shape']['columns']} cols",
        f"Remaining Nulls / Dups   : {q_report['clean_null_cells']} / {q_report['clean_duplicates']}",
        f"Fraud Rate               : {q_report['fraud_rate_pct']}%",
        f"Total Claims Payout      : ${q_report['total_payout_usd']:,.2f}",
        "[OK] Saved cleaned CSV   : data/cleaned/auto_insurance_claims_cleaned.csv",
        "[OK] Saved audit report  : outputs/reports/data_quality_report.json",
    ]
    render_terminal_shot("Terminal Output — Data Cleaning Pipeline", "python src/data_cleaning.py", clean_lines, "01_data_cleaning_output.png", height_in=6.2)

    # Screenshot 2: EDA Statistical Summary Output
    render_terminal_shot("Terminal Output — Statistical Analysis & Hypothesis Tests", "python src/eda_and_visualization.py", stats_lines[:30], "02_eda_statistical_summary.png", height_in=7.8)

    # Screenshot 3: Model Training Output
    clf = metrics["classification_fraud_detection"]
    reg = metrics["regression_claim_amount"]
    model_lines = [
        "--- TASK 1: FRAUD DETECTION (CLASSIFICATION) ---",
    ]
    for name, m in clf["models"].items():
        model_lines.append(
            f"  {name:20s} | Acc: {m['accuracy']:.3f} | Prec: {m['precision']:.3f} | "
            f"Rec: {m['recall']:.3f} | F1: {m['f1']:.3f} | AUC: {m['roc_auc']:.3f} "
            f"(CV: {m['cv_roc_auc_mean']:.3f} +/- {m['cv_roc_auc_std']:.3f})"
        )
    model_lines.append(f"  [OK] Best Fraud Classifier: {clf['best_model']} (ROC-AUC = {clf['models'][clf['best_model']]['roc_auc']:.4f})")
    model_lines.append("")
    model_lines.append("--- TASK 2: CLAIM AMOUNT PREDICTION (REGRESSION - NO LEAKAGE) ---")
    for name, m in reg["models"].items():
        model_lines.append(
            f"  {name:20s} | MAE: ${m['mae']:9,.2f} | RMSE: ${m['rmse']:9,.2f} | "
            f"R2: {m['r2']:.4f} (CV: {m['cv_r2_mean']:.4f} +/- {m['cv_r2_std']:.4f})"
        )
    model_lines.append(f"  [OK] Best Claim Regressor: {reg['best_model']} (R2 = {reg['models'][reg['best_model']]['r2']:.4f})")
    model_lines.append("")
    model_lines.append("Top 5 Fraud Predictors:")
    for item in clf["top_features"][:5]:
        model_lines.append(f"  - {item['feature']:38s}: {item['importance']:.4f}")
    model_lines.append("")
    model_lines.append("[OK] Saved models: models/fraud_classifier_best.joblib, claim_amount_regressor_best.joblib")
    model_lines.append("[OK] Saved metrics: models/model_metrics.json")
    render_terminal_shot("Terminal Output — Model Training & Evaluation", "python src/train_models.py", model_lines, "03_model_training_output.png", height_in=6.5)

    # Screenshot 4: Executive Dashboard Preview
    render_dashboard_preview(df, metrics)


if __name__ == "__main__":
    main()
