# E-Commerce Retention & Upsell Analytics (SQL + Baseline ML)

> **Disclaimer — Synthetic / Sample Prototype:** All datasets (`data/transactions.csv`), SQL segmentations, and model metrics in this project are derived from **synthetic / sample prototype** data for portfolio demonstration purposes. They do not represent production accuracy or real customer behavior.

## Overview
A self-contained Python + SQLite analytics pipeline ([project2_retention_sql.py](project2_retention_sql.py)) that:
1. Loads `data/transactions.csv` (3,000 synthetic customer records) into SQLite.
2. Executes SQL segmentation queries from [sql/retention_queries.sql](sql/retention_queries.sql) across tenure bands, engagement/upsell tiers, and order frequency tiers.
3. Trains a reproducible `StandardScaler` + `LogisticRegression` churn baseline (`test_size=0.25`, `random_state=42`), printing actual computed test **Accuracy** and **ROC-AUC** and identifying high-retention upsell candidates.

## Folder Structure
```text
ecommerce-retention-upsell-analytics/
├── data/
│   └── transactions.csv          # 3,000 synthetic customer transaction records
├── sql/
│   └── retention_queries.sql     # SQLite segmentation queries
├── outputs/
│   ├── retention_summary.csv     # SQL segmentations + baseline model metrics
│   └── retention_chart.png       # Tenure churn chart + ROC curve
├── project2_retention_sql.py     # Standalone SQL + ML script
├── README.md
└── .gitignore
```

## How to Run
```bash
pip install pandas scikit-learn matplotlib
python project2_retention_sql.py
```
