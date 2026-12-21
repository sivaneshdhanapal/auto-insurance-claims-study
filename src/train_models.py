"""
Predictive Modeling Pipeline for Auto Insurance Claims Study.

Trains, cross-validates, evaluates, and compares models for two core business tasks:
1. Fraud Detection (Binary Classification: `fraud_flag`)
   - Logistic Regression (balanced)
   - Random Forest Classifier (balanced)
   - Gradient Boosting Classifier
   - Extra Trees Classifier (balanced)

2. Claim Amount Prediction (Regression: `total_claim_amount`)
   - Strict anti-leakage: excludes `injury_claim`, `property_claim`, `vehicle_claim`,
     `claim_to_premium_ratio`, `is_claim_outlier`, `fraud_flag`, `fraud_reported`.
   - Ridge Regression
   - Random Forest Regressor
   - Gradient Boosting Regressor

Exports best pipelines (.joblib), complete metrics (model_metrics.json),
and model diagnostic charts to outputs/charts/.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned" / "auto_insurance_claims_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

PALETTE = {
    "primary": "#1E3A5F",
    "secondary": "#2E86AB",
    "accent": "#F18F01",
    "danger": "#C73E1D",
    "success": "#2A9D8F",
    "light_bg": "#F8FAFC",
}

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": PALETTE["light_bg"],
    "axes.edgecolor": "#CBD5E1",
    "axes.titleweight": "bold",
    "text.parse_math": False,
})


def make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ])


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = CHARTS_DIR / filename
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [chart] {out.name}")


def run_classification(df: pd.DataFrame) -> dict:
    print("\n--- TASK 1: FRAUD DETECTION (CLASSIFICATION) ---")
    num_features = [
        "months_as_customer", "age", "policy_deductible", "policy_annual_premium",
        "incident_hour_of_the_day", "number_of_vehicles_involved", "bodily_injuries",
        "witnesses", "total_claim_amount", "injury_claim", "property_claim",
        "vehicle_claim", "vehicle_age", "claim_to_premium_ratio",
        "incident_month", "is_weekend", "is_late_night",
    ]
    cat_features = [
        "policy_state", "policy_csl", "insured_sex", "insured_education_level",
        "insured_occupation", "incident_type", "collision_type", "incident_severity",
        "authorities_contacted", "property_damage", "police_report_available",
        "auto_make",
    ]

    X = df[num_features + cat_features]
    y = df["fraud_flag"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=260, max_depth=12, min_samples_leaf=4, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=260, max_depth=14, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.06, max_depth=3, random_state=SEED
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    fitted_pipes = {}
    roc_curves = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", make_preprocessor(num_features, cat_features)),
            ("model", estimator),
        ])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        }
        results[name] = metrics
        fitted_pipes[name] = (pipe, y_pred, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = (fpr, tpr, metrics["roc_auc"])
        print(
            f"  {name:20s} | Acc: {metrics['accuracy']:.3f} | Prec: {metrics['precision']:.3f} | "
            f"Rec: {metrics['recall']:.3f} | F1: {metrics['f1']:.3f} | AUC: {metrics['roc_auc']:.3f} "
            f"(CV: {metrics['cv_roc_auc_mean']:.3f} +/- {metrics['cv_roc_auc_std']:.3f})"
        )

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe, best_pred, _ = fitted_pipes[best_name]
    joblib.dump(best_pipe, MODELS_DIR / "fraud_classifier_best.joblib")
    print(f"  [OK] Best Fraud Classifier: {best_name} (ROC-AUC = {results[best_name]['roc_auc']:.4f})")

    # Chart 08: Model Comparison
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    metrics_df = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    metrics_df.plot(
        kind="bar", ax=ax,
        color=[PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"], PALETTE["success"], PALETTE["danger"]],
        edgecolor="white", width=0.76,
    )
    ax.set_title("Fraud Detection Classification Models - Test Set Performance", fontsize=13, color=PALETTE["primary"])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=10)
    ax.legend(["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.6, padding=2)
    plt.tight_layout()
    save_fig(fig, "08_classification_model_comparison.png")

    # Chart 09: Confusion Matrix + ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    cm = confusion_matrix(y_test, best_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legitimate (0)", "Fraud (1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].grid(False)
    axes[0].set_title(f"Confusion Matrix - Best Model ({best_name})", color=PALETTE["primary"])

    roc_colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"], PALETTE["danger"]]
    for (mname, (fpr, tpr, auc_val)), color in zip(roc_curves.items(), roc_colors):
        lw = 2.6 if mname == best_name else 1.7
        axes[1].plot(fpr, tpr, lw=lw, color=color, label=f"{mname} (AUC = {auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7, label="Random Baseline (AUC = 0.500)")
    axes[1].set_title("ROC Curves - Fraud Detection Models", color=PALETTE["primary"])
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.8)
    plt.tight_layout()
    save_fig(fig, "09_confusion_matrix_roc.png")

    # Feature importance from best tree model (prefer best_name if it has feature_importances_)
    imp_model_name = best_name if hasattr(best_pipe.named_steps["model"], "feature_importances_") else "Gradient Boosting"
    imp_pipe = fitted_pipes[imp_model_name][0]
    feat_names = imp_pipe.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [f.replace("num__", "").replace("cat__", "") for f in feat_names]
    importances = imp_pipe.named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[-15:]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh([clean_names[i] for i in top_idx], importances[top_idx], color=PALETTE["secondary"], edgecolor="white")
    ax.set_title(f"Top 15 Feature Importances for Fraud Detection ({imp_model_name})", color=PALETTE["primary"])
    ax.set_xlabel("Relative Importance Score")
    plt.tight_layout()
    save_fig(fig, "11_feature_importance.png")

    top_features = [
        {"feature": clean_names[i], "importance": round(float(importances[i]), 4)}
        for i in top_idx[::-1]
    ]

    return {
        "best_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": results,
        "best_confusion_matrix": cm.tolist(),
        "top_features": top_features[:10],
    }


def run_regression(df: pd.DataFrame) -> dict:
    print("\n--- TASK 2: CLAIM AMOUNT PREDICTION (REGRESSION - NO LEAKAGE) ---")
    # Strict anti-leakage: exclude injury_claim, property_claim, vehicle_claim,
    # claim_to_premium_ratio, is_claim_outlier, fraud_flag, fraud_reported
    num_features = [
        "months_as_customer", "age", "policy_deductible", "policy_annual_premium",
        "incident_hour_of_the_day", "number_of_vehicles_involved", "bodily_injuries",
        "witnesses", "vehicle_age", "incident_month", "is_weekend",
    ]
    cat_features = [
        "policy_state", "policy_csl", "insured_sex", "insured_education_level",
        "incident_type", "collision_type", "incident_severity", "authorities_contacted",
        "property_damage", "police_report_available", "auto_make",
    ]

    X = df[num_features + cat_features]
    y = df["total_claim_amount"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

    candidates = {
        "Ridge Regression": Ridge(alpha=5.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=220, max_depth=14, min_samples_leaf=3, random_state=SEED, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=220, learning_rate=0.06, max_depth=3, random_state=SEED
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    fitted_pipes = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", make_preprocessor(num_features, cat_features)),
            ("model", estimator),
        ])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        metrics = {
            "mae": round(float(mean_absolute_error(y_test, y_pred)), 2),
            "rmse": round(float(root_mean_squared_error(y_test, y_pred)), 2),
            "r2": round(float(r2_score(y_test, y_pred)), 4),
            "cv_r2_mean": round(float(cv_r2.mean()), 4),
            "cv_r2_std": round(float(cv_r2.std()), 4),
        }
        results[name] = metrics
        fitted_pipes[name] = (pipe, y_pred)
        print(
            f"  {name:20s} | MAE: ${metrics['mae']:9,.2f} | RMSE: ${metrics['rmse']:9,.2f} | "
            f"R2: {metrics['r2']:.4f} (CV: {metrics['cv_r2_mean']:.4f} +/- {metrics['cv_r2_std']:.4f})"
        )

    best_name = max(results, key=lambda k: results[k]["r2"])
    best_pipe, best_pred = fitted_pipes[best_name]
    joblib.dump(best_pipe, MODELS_DIR / "claim_amount_regressor_best.joblib")
    print(f"  [OK] Best Claim Regressor: {best_name} (R2 = {results[best_name]['r2']:.4f})")

    # Chart 10: Actual vs Predicted + Residuals
    residuals = y_test.values - best_pred
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    axes[0].scatter(y_test, best_pred, alpha=0.45, s=26, color=PALETTE["secondary"], edgecolor="white", linewidth=0.3)
    lim_max = max(float(y_test.max()), float(best_pred.max())) * 1.04
    axes[0].plot([0, lim_max], [0, lim_max], color=PALETTE["danger"], linestyle="--", linewidth=2.0, label="Perfect Prediction")
    axes[0].set_title(f"Actual vs. Predicted Claim Amount ({best_name})\nR² = {results[best_name]['r2']:.4f}  |  RMSE = ${results[best_name]['rmse']:,.0f}", color=PALETTE["primary"])
    axes[0].set_xlabel("Actual Total Claim Amount (USD)")
    axes[0].set_ylabel("Predicted Total Claim Amount (USD)")
    axes[0].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[0].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend(loc="upper left")

    sns.histplot(residuals, kde=True, bins=35, ax=axes[1], color=PALETTE["primary"], alpha=0.55)
    axes[1].axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=2.0, label="Zero Error")
    axes[1].set_title(f"Residual Error Distribution\nMAE = ${results[best_name]['mae']:,.0f}  |  Mean Error = {residuals.mean():+,.0f} USD", color=PALETTE["primary"])
    axes[1].set_xlabel("Residual (Actual - Predicted) USD")
    axes[1].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[1].legend()

    plt.tight_layout()
    save_fig(fig, "10_regression_actual_vs_predicted.png")

    return {
        "best_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "anti_leakage_note": (
            "Excluded injury_claim, property_claim, vehicle_claim, claim_to_premium_ratio, "
            "is_claim_outlier, fraud_flag, and fraud_reported from predictors."
        ),
        "models": results,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEANED_PATH)
    clf_metrics = run_classification(df)
    reg_metrics = run_regression(df)

    all_metrics = {
        "classification_fraud_detection": clf_metrics,
        "regression_claim_amount": reg_metrics,
    }
    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved model metrics JSON: {METRICS_PATH}")


if __name__ == "__main__":
    main()
