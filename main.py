# main.py — Orchestrator: runs the full credit-risk ML pipeline end-to-end
import numpy as np
import pandas as pd

from src.config import SEED, OUTPUT_DIR, TARGET, TEST_SIZE, IQR_K, N_FEATURES, ENABLE_TUNING, TUNE_N_ITER
from src.utils import section
from src.data_loader import load_data
from src.target_engineering import engineer_target
from src.eda import run_eda
from src.preprocessing import (
    encode_target,
    split_data,
    create_preprocessor,
    fit_transform_data,
)
from src.outlier_removal import remove_outliers_iqr
from src.feature_selection import select_features
from src.class_balancing import apply_smote
from src.model_training import get_models, train_models
from src.hyperparameter_tuning import tune_top_models
from src.model_evaluation import compare_models, evaluate_best_model
from src.prediction_pipeline import CreditRiskPipeline

import os


def main() -> None:
    # ── STEP 1: Data Loading ──────────────────────────────────────────────────
    section("STEP 1: LOADING DATASET")
    df = load_data()

    # ── STEP 2: Target Engineering ────────────────────────────────────────────
    section("STEP 2: ENGINEERING 3-CLASS TARGET")
    df, _ = engineer_target(df)

    # Derive feature type lists before any splitting
    X_all = df.drop(columns=[TARGET])
    y_all = df[TARGET]
    numeric_cols: list[str] = X_all.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    cat_cols: list[str] = X_all.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # ── STEP 3: EDA ───────────────────────────────────────────────────────────
    section("STEP 3: EXPLORATORY DATA ANALYSIS")
    run_eda(df, TARGET, numeric_cols, cat_cols, OUTPUT_DIR)

    # ── STEP 4: Preprocessing (encode target + split) ─────────────────────────
    section("STEP 4: PREPROCESSING")
    y_enc, le = encode_target(y_all)
    X_train, X_test, y_train, y_test = split_data(
        X_all, y_enc, TEST_SIZE, SEED
    )

    # ── STEP 5: Outlier Removal (raw train set only) ───────────────────────────
    section("STEP 5: OUTLIER DETECTION & REMOVAL")
    X_train_c, y_train_c = remove_outliers_iqr(
        X_train, y_train, numeric_cols, IQR_K
    )

    # Refit preprocessor on CLEAN train data to prevent leakage
    preprocessor = create_preprocessor(numeric_cols, cat_cols)
    X_train_proc, X_test_proc = fit_transform_data(
        preprocessor, X_train_c, X_test
    )

    # ── STEP 6: Feature Selection ─────────────────────────────────────────────
    section("STEP 6: FEATURE SELECTION")
    X_train_sel, X_test_sel, selector = select_features(
        X_train_proc, y_train_c, X_test_proc,
        k=N_FEATURES, seed=SEED, output_dir=OUTPUT_DIR,
    )

    # ── STEP 6b: Class Balancing (SMOTE — train set only) ────────────────────
    section("STEP 6b: CLASS BALANCING (SMOTE)")
    X_train_bal, y_train_bal = apply_smote(X_train_sel, y_train_c, SEED)

    # ── STEP 7: Model Training ────────────────────────────────────────────────
    section("STEP 7: MODEL TRAINING  (13 algorithms × 5-fold CV)")
    models = get_models(SEED)
    results = train_models(
        models, X_train_bal, y_train_bal, X_test_sel, y_test, SEED
    )

    # ── STEP 7b: Hyperparameter Tuning (top-3 models) ────────────────────────
    if ENABLE_TUNING:
        section("STEP 7b: HYPERPARAMETER TUNING (TOP 3 MODELS)")
        results = tune_top_models(
            results,
            X_train_bal, y_train_bal,
            X_test_sel, y_test,
            top_n=3, n_iter=TUNE_N_ITER, seed=SEED,
        )

    # ── STEP 8: Model Comparison ──────────────────────────────────────────────
    section("STEP 8: MODEL COMPARISON")
    results_df = compare_models(results, OUTPUT_DIR)

    # ── STEP 9: Best Model — Detailed Evaluation ──────────────────────────────
    section("STEP 9: BEST MODEL — DETAILED EVALUATION")
    best_name, best_model = evaluate_best_model(
        results, results_df,
        X_test_sel, y_test, le,
        preprocessor, selector,
        numeric_cols, cat_cols,
        OUTPUT_DIR,
    )

    # ── STEP 10: Production Pipeline ──────────────────────────────────────────
    section("STEP 10: PRODUCTION PREDICTION PIPELINE")
    pipeline = CreditRiskPipeline(preprocessor, selector, best_model, le)
    artifact_path = os.path.join(OUTPUT_DIR, "credit_risk_pipeline.pkl")
    pipeline.save(artifact_path)

    # Demo inference on 5 held-out samples
    sample = X_test.head(5).reset_index(drop=True)
    pred_labels = pipeline.predict(sample)
    try:
        pred_proba = pipeline.predict_proba(sample).round(3)
        demo_df = pd.DataFrame({"Predicted Risk": pred_labels}).join(pred_proba)
    except NotImplementedError:
        demo_df = pd.DataFrame({"Predicted Risk": pred_labels})

    print("\nSample Predictions (first 5 test rows):")
    print(demo_df.to_string())
    print(f"\nGround Truth : {le.inverse_transform(y_test[:5])}")

    # ── Final Summary ─────────────────────────────────────────────────────────
    section("PIPELINE COMPLETE — FINAL SUMMARY")
    print(f"\n{'Model':<24}  {'Acc':>6}  {'F1 (macro)':>10}  {'AUC-ROC':>8}")
    print("-" * 58)
    for name, v in results_df.iterrows():
        auc_s = f"{v['AUC-ROC']:.4f}" if v["AUC-ROC"] is not None else "  N/A "
        print(
            f"  {name:<22}  {v['Test Accuracy']:>6.4f}  "
            f"{v['Test F1 (macro)']:>10.4f}  {auc_s:>8}"
        )

    print("=" * 65)
    print(f"  Best Model  : {best_name}")
    print(f"  Test Acc    : {results[best_name]['acc']:.4f}")
    print(f"  Test F1     : {results[best_name]['f1']:.4f}")
    auc_best = results[best_name]["auc"]
    if auc_best is not None:
        print(f"  AUC-ROC     : {auc_best:.4f}")
    print(f"  Outputs     : {OUTPUT_DIR}/")
    print("=" * 65)


if __name__ == "__main__":
    main()
