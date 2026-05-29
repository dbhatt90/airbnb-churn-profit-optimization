# Airbnb Host Churn Prediction — Profit-Maximizing Retention Strategy

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python) ![XGBoost](https://img.shields.io/badge/XGBoost-2.x-orange) ![LightGBM](https://img.shields.io/badge/LightGBM-4.x-green) ![Optuna](https://img.shields.io/badge/Optuna-4.x-blueviolet) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-orange)

> **Business problem:** An Airbnb-style marketplace faces ~23% annual host attrition. Each churned host is a permanent revenue loss. Given a $1,000 retention gift budget per host, which hosts should receive it to maximize platform profit?

---

## Project Highlights

- **Custom profit-maximizing objective** replaces standard accuracy/AUC metrics with a decision-theoretic scoring function grounded in expected value
- **Bayesian hyperparameter optimization** via Optuna TPE sampler across 4 model families (180 total trials)
- **Best model:** Random Forest — $4.38M test-set profit, ROC-AUC 0.791
- **Deployment:** Final model trained on 100% of data and applied to 1,312 new properties; 366 identified for retention gifts with an expected net benefit of $448K

---

## Problem Framing

Standard churn models optimize for classification accuracy. This project reframes the problem as a **profit optimization task**:

| Decision | Outcome | Profit Impact |
|----------|---------|--------------|
| Give gift → host stays | True Positive | `Annual Profit − $1,000` |
| Give gift → host stays anyway | False Positive | `Annual Profit − $1,000` |
| No gift → host stays | True Negative | `Annual Profit` |
| No gift → host leaves | False Negative | `$0` (revenue lost) |

The **decision rule** follows expected value maximization:

> Give the gift when: `P(churn) × Annual Profit > $1,000`

This threshold is derived analytically per host, meaning high-revenue hosts receive gifts at lower churn probability thresholds than low-revenue ones.

---

## Dataset

| Field | Description |
|-------|-------------|
| `propertyid` | Unique host identifier |
| `attrition` | Target — 1 = churned within the year |
| `averagedailyrateusd` | Average nightly price |
| `rating_*` (6 columns) | Communication, accuracy, cleanliness, check-in, location, value |
| `reservationdays1–12` | Monthly reservation days (last 12 months) |
| `nmon` | Months listed on platform |
| **5,247 rows** | ~23.5% attrition rate (class imbalance handled via `scale_pos_weight`) |

**Engineered features:**
- `total_reservationdays` — sum across 12 months
- `reservation_density` — reservations per month listed (proxy for host engagement)
- `rating_std` — standard deviation across sub-ratings (consistency signal)
- `totalRevenue` / `profit` — derived financial metrics used in scoring

---

## Methodology

```
Raw Data
   ↓
Feature Engineering (3 new features)
   ↓
80/20 Stratified Train-Test Split
   ↓
Optuna Bayesian HPO (5-fold CV, profit objective)
   ├── XGBoost    (50 trials)
   ├── LightGBM   (50 trials)
   ├── Random Forest (50 trials)
   └── Logistic Regression (30 trials)
   ↓
Final Models Trained on 100% of Training Data
   ↓
Profit-Based Decision Rule Applied to Test Set
   ↓
Best Model Selected → Retrained on 100% → Deployed to New Data
```

---

## Results

| Model | Test Profit | ROC-AUC | Gifts Given |
|-------|------------|---------|------------|
| **Random Forest** | **$4,384,634** | **0.791** | 323 |
| XGBoost | $4,367,391 | 0.792 | 275 |
| LightGBM | $4,358,222 | 0.781 | 307 |
| Logistic Regression | $4,342,469 | 0.765 | 297 |

**Deployment results (1,312 new properties):**
- 366 properties flagged for $1,000 retention gift
- Expected net benefit: **$448,448**

---

## Key Technical Decisions

1. **Profit scorer inside cross-validation:** The custom `profit_score` function runs inside each CV fold, ensuring hyperparameter selection is directly optimizing the business metric rather than a proxy like AUC.

2. **Stratified splits at every stage:** Class imbalance (~3.3:1) is preserved across all train/val/test splits to prevent optimistic validation estimates.

3. **Per-host profit thresholding:** Rather than a single global classification threshold, each host gets a personalized threshold based on `$1,000 / Annual Profit`, making the decision rule scale-aware.

---

## Repository Structure

```
AI_forMarketing/
├── AI_for_Marketing_Project_Code.ipynb   # Main analysis notebook
├── abb_new_updated.csv                   # New properties for deployment
├── Data & AI Driven Marketing_Team2.pdf  # Project presentation slides
└── README.md
```

---

## How to Run

```bash
pip install xgboost lightgbm optuna optuna-integration scikit-learn pandas numpy matplotlib seaborn
```

Open `AI_for_Marketing_Project_Code.ipynb` in Jupyter or Google Colab. The CSV files are expected in the same directory. Run all cells sequentially — Optuna optimization takes ~10–15 minutes.

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| XGBoost / LightGBM | Gradient boosting classifiers |
| scikit-learn RandomForest | Ensemble classifier |
| Optuna (TPE sampler) | Bayesian hyperparameter optimization |
| pandas / numpy | Data manipulation and feature engineering |
| matplotlib / seaborn | Visualization |
