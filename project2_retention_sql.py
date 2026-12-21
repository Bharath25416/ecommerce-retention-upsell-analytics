"""
project2_retention_sql.py
Loads data/transactions.csv into SQLite, executes SQL segmentation queries
from sql/retention_queries.sql, trains a baseline Logistic Regression churn/upsell
model, prints actual computed test Accuracy & ROC-AUC, and saves:
  - outputs/retention_summary.csv
  - outputs/retention_chart.png

Note: All data and model metrics are from Synthetic / Sample Prototype data.
"""

from pathlib import Path
import sqlite3
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "transactions.csv"
SQL_PATH = BASE_DIR / "sql" / "retention_queries.sql"
OUT_DIR = BASE_DIR / "outputs"
PROTOTYPE_TAG = "Synthetic / Sample Prototype"
SEED = 42


def run_sql_segmentation(df: pd.DataFrame, sql_path: Path) -> pd.DataFrame:
    """Load transactions into SQLite and execute queries from sql_path."""
    sql_text = sql_path.read_text(encoding="utf-8")
    statements = [s.strip() for s in sql_text.split(";") if s.strip()]

    results = []
    with sqlite3.connect(":memory:") as conn:
        df.to_sql("transactions", conn, index=False, if_exists="replace")
        for stmt in statements:
            res = pd.read_sql_query(stmt, conn)
            results.append(res)

    combined = pd.concat(results, ignore_index=True)
    combined.insert(0, "prototype_status", PROTOTYPE_TAG)
    return combined


def train_baseline_model(df: pd.DataFrame) -> dict:
    """Train a reproducible Logistic Regression baseline for churn prediction."""
    feat_df = df.copy()
    feat_df["spend_per_order"] = feat_df["spend"] / feat_df["orders"].clip(lower=1)

    features = ["orders", "spend", "tenure_months", "spend_per_order"]
    X = feat_df[features]
    y = feat_df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_prob))
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    # Identify active upsell candidates (non-churned with low predicted churn risk)
    feat_df["churn_risk_prob"] = model.predict_proba(X)[:, 1]
    feat_df["retention_score"] = 1.0 - feat_df["churn_risk_prob"]
    upsell_candidates = feat_df[
        (feat_df["churned"] == 0)
        & (feat_df["retention_score"] >= 0.75)
        & (feat_df["orders"] >= 5)
    ]

    return {
        "accuracy": acc,
        "roc_auc": auc,
        "fpr": fpr,
        "tpr": tpr,
        "test_size": len(y_test),
        "overall_churn_rate": float(y.mean()),
        "upsell_candidate_count": int(len(upsell_candidates)),
        "upsell_avg_spend": float(upsell_candidates["spend"].mean()) if len(upsell_candidates) else 0.0,
    }


def render_chart(seg_df: pd.DataFrame, model_res: dict, out_path: Path) -> None:
    """Render 2-panel retention segmentation & ROC curve chart."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Panel 1: Churn Rate by Tenure Band
    ax1 = axes[0]
    tenure_df = seg_df[seg_df["segment_type"] == "tenure_band"].sort_values("segment_name")
    bars = ax1.bar(tenure_df["segment_name"], tenure_df["churn_rate_pct"], color="#EA580C")
    ax1.set_title("Churn Rate by Tenure Band (SQLite)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Churn Rate (%)")
    ax1.set_ylim(0, max(tenure_df["churn_rate_pct"]) * 1.22)
    ax1.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, tenure_df["churn_rate_pct"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.8,
            f"{val:.1f}%",
            ha="center",
            fontsize=9,
        )

    # Panel 2: Baseline Churn Model ROC Curve
    ax2 = axes[1]
    ax2.plot(
        model_res["fpr"],
        model_res["tpr"],
        color="#2563EB",
        linewidth=2.2,
        label=f"Logistic Regression (AUC = {model_res['roc_auc']:.3f})",
    )
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Random Baseline")
    ax2.set_title(
        f"Churn Model ROC Curve (Test Acc = {model_res['accuracy']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right", fontsize=9)

    fig.suptitle(
        f"Customer Retention SQL Segmentation & Churn Baseline [{PROTOTYPE_TAG}]",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    seg_df = run_sql_segmentation(df, SQL_PATH)
    model_res = train_baseline_model(df)

    # Append model evaluation summary row to CSV
    model_row = pd.DataFrame(
        [
            {
                "prototype_status": PROTOTYPE_TAG,
                "segment_type": "baseline_model_metrics",
                "segment_name": (
                    f"LogReg (test_n={model_res['test_size']}, "
                    f"acc={model_res['accuracy']:.4f}, roc_auc={model_res['roc_auc']:.4f})"
                ),
                "customer_count": model_res["upsell_candidate_count"],
                "churned_count": None,
                "churn_rate_pct": round(model_res["overall_churn_rate"] * 100, 2),
                "avg_orders": None,
                "avg_spend_usd": round(model_res["upsell_avg_spend"], 2),
                "total_spend_usd": None,
            }
        ]
    )
    out_df = pd.concat([seg_df, model_row], ignore_index=True)

    csv_path = OUT_DIR / "retention_summary.csv"
    png_path = OUT_DIR / "retention_chart.png"
    out_df.to_csv(csv_path, index=False)
    render_chart(seg_df, model_res, png_path)

    print(f"=== Project 2: Retention SQL & Churn Baseline ({PROTOTYPE_TAG}) ===")
    print(f"Loaded {len(df):,} customer records into SQLite")
    print(f"Overall Churn Rate: {model_res['overall_churn_rate'] * 100:.2f}%")
    print(f"Baseline Churn Model Test Accuracy: {model_res['accuracy']:.4f}")
    print(f"Baseline Churn Model Test ROC-AUC:  {model_res['roc_auc']:.4f}")
    print(f"Identified High-Retention Upsell Candidates: {model_res['upsell_candidate_count']:,}")
    print(f"Saved -> {csv_path}")
    print(f"Saved -> {png_path}")


if __name__ == "__main__":
    main()
