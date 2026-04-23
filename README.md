# Credit Risk Pipeline

End-to-end multi-class machine learning pipeline for credit risk classification using the [German Credit Data](https://www.openml.org/d/31) (UCI via OpenML).

## Problem Statement

Classify loan applicants into three risk levels:

| Label | Criteria |
|-------|----------|
| `Low_Risk` | Good credit history + small loan amount (≤ 33rd percentile) |
| `Medium_Risk` | Good credit history + larger loan amount |
| `High_Risk` | Bad credit history (any amount) |

## Project Structure

```
.
├── main.py                       # Orchestrator — run this
├── pyproject.toml                # uv project + dependency manifest
├── .gitignore
└── src/
    ├── config.py                 # Global constants (SEED, paths, flags)
    ├── utils.py                  # Shared helpers (save_fig, section banner)
    ├── data_loader.py            # Step 1 : Fetch dataset from OpenML
    ├── target_engineering.py     # Step 2 : Engineer 3-class target
    ├── eda.py                    # Step 3 : EDA + 4 diagnostic plots
    ├── preprocessing.py          # Step 4 : Encode / split / scale / impute
    ├── outlier_removal.py        # Step 5 : IQR outlier removal (train only)
    ├── feature_selection.py      # Step 6 : Mutual-Information SelectKBest
    ├── class_balancing.py        # Step 6b: SMOTE oversampling (train only)
    ├── model_training.py         # Step 7 : Train 13 ML algorithms (5-fold CV)
    ├── hyperparameter_tuning.py  # Step 7b: RandomizedSearchCV (top 3 models)
    ├── model_evaluation.py       # Step 8/9: Compare + detailed best-model report
    └── prediction_pipeline.py   # Step 10: CreditRiskPipeline class (save/load)
```

## Pipeline Steps

| # | Module | What it does |
|---|--------|-------------|
| 1 | `data_loader` | Fetch German Credit Data (1 000 rows × 20 features) from OpenML |
| 2 | `target_engineering` | Create `Low_Risk / Medium_Risk / High_Risk` from binary label + credit amount |
| 3 | `eda` | Shape/stats, missing-value check, 4 saved plots |
| 4 | `preprocessing` | `ColumnTransformer`: median imputation + z-score (numeric), mode imputation + one-hot (categorical) |
| 5 | `outlier_removal` | IQR method (`k = 3`) on raw **train set only** → preprocessor refit on clean data |
| 6 | `feature_selection` | `SelectKBest` with Mutual Information — keeps top 40 features |
| 6b | `class_balancing` | **SMOTE** oversampling on train set to fix High_Risk under-representation |
| 7 | `model_training` | 13 algorithms × 5-fold stratified CV (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, Extra Trees, AdaBoost, SVM, KNN, Naive Bayes, **XGBoost**, **LightGBM**, **HistGradientBoosting**, **Stacking Ensemble**) |
| 7b | `hyperparameter_tuning` | `RandomizedSearchCV` on the top-3 CV-F1 models (`n_iter=20, cv=3`) |
| 8 | `model_evaluation` | Ranked comparison table + grouped bar chart |
| 9 | `model_evaluation` | Full classification report, confusion matrix, feature importances |
| 10 | `prediction_pipeline` | `CreditRiskPipeline` with `predict()` / `predict_proba()` / `save()` / `load()` |

## Outputs

All generated files are written to `outputs/` (git-ignored):

```
outputs/
├── 01_eda_numeric_boxplots.png
├── 02_eda_correlation_heatmap.png
├── 03_eda_class_distribution.png
├── 04_eda_categorical_counts.png
├── 05_feature_importance_mi.png
├── 06_model_comparison.png
├── 07_confusion_matrix.png
├── 08_feature_importances_best_model.png
└── credit_risk_pipeline.pkl      ← serialised production pipeline
```

## Requirements

- Python ≥ 3.10
- [uv](https://github.com/astral-sh/uv) package manager

Dependencies are declared in `pyproject.toml`:

```
scikit-learn, pandas, numpy, matplotlib, seaborn, joblib
xgboost, lightgbm, imbalanced-learn
```

## Setup & Run

```bash
# 1. Install uv (if not already installed)
pip install uv

# 2. Create virtual environment and install all dependencies
uv sync

# 3. Run the full pipeline
uv run python main.py
```

## Using the Saved Pipeline

```python
from src.prediction_pipeline import CreditRiskPipeline
import pandas as pd

pipeline = CreditRiskPipeline.load("outputs/credit_risk_pipeline.pkl")

# predict class labels
labels = pipeline.predict(X_new)

# predict class probabilities
proba_df = pipeline.predict_proba(X_new)
```

## Configuration

Edit `src/config.py` to change key settings without touching any other file:

| Constant | Default | Description |
|----------|---------|-------------|
| `SEED` | `42` | Global random seed |
| `TEST_SIZE` | `0.20` | Test-set fraction |
| `IQR_K` | `3.0` | IQR outlier fence multiplier |
| `N_FEATURES` | `40` | Features kept after MI selection |
| `ENABLE_TUNING` | `True` | Toggle hyperparameter tuning on/off |
| `TUNE_N_ITER` | `20` | Random search iterations per model |
