# src/model_evaluation.py — STEP 8 & 9: Compare all models and deeply evaluate the best
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import LabelEncoder

from src.utils import save_fig


def compare_models(results: dict, output_dir: str) -> pd.DataFrame:
    """
    Build a ranked comparison table and save a grouped bar chart.

    Returns
    -------
    results_df : pd.DataFrame
        Rows = model names, columns = CV F1, Test Accuracy, Test F1, AUC-ROC.
        Sorted descending by Test F1 (macro).
    """
    results_df = (
        pd.DataFrame(
            {
                name: {
                    "CV F1 (mean)": v["cv_mean"],
                    "Test Accuracy": v["acc"],
                    "Test F1 (macro)": v["f1"],
                    "AUC-ROC": v["auc"],
                }
                for name, v in results.items()
            }
        )
        .T.sort_values("Test F1 (macro)", ascending=False)
    )

    print(f"\n{results_df.round(4).to_string()}")

    # Grouped bar chart
    fig, ax = plt.subplots(figsize=(13, 6))
    x, w = np.arange(len(results_df)), 0.22
    ax.bar(x - w, results_df["CV F1 (mean)"], w, label="CV F1 (macro)")
    ax.bar(x, results_df["Test Accuracy"], w, label="Test Accuracy")
    ax.bar(x + w, results_df["Test F1 (macro)"], w, label="Test F1 (macro)")
    ax.set_xticks(x)
    ax.set_xticklabels(results_df.index, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — CV F1 / Test Accuracy / Test F1 (macro)")
    ax.legend()
    plt.tight_layout()
    save_fig(output_dir, "06_model_comparison.png")

    return results_df


def evaluate_best_model(
    results: dict,
    results_df: pd.DataFrame,
    X_test_sel: np.ndarray,
    y_test: np.ndarray,
    le: LabelEncoder,
    preprocessor: ColumnTransformer,
    selector: SelectKBest,
    numeric_cols: list[str],
    cat_cols: list[str],
    output_dir: str,
) -> tuple[str, object]:
    """
    Print the full classification report and save the confusion matrix
    and (for tree-based models) the top-20 feature importances.

    Returns
    -------
    best_name  : str
    best_model : fitted estimator
    """
    best_name = results_df["Test F1 (macro)"].idxmax()
    best_model = results[best_name]["model"]
    print(f"Best Model : {best_name}\n")

    y_pred = best_model.predict(X_test_sel)
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=le.classes_,
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    save_fig(output_dir, "07_confusion_matrix.png")

    # Feature importances (tree-based models only)
    if hasattr(best_model, "feature_importances_"):
        imp = best_model.feature_importances_
        try:
            cat_enc = preprocessor.named_transformers_["cat"]["onehot"]
            cat_names = cat_enc.get_feature_names_out(cat_cols).tolist()
            all_names = numeric_cols + cat_names
            sel_idx = selector.get_support(indices=True)
            sel_names = [
                all_names[i] if i < len(all_names) else f"F{i}" for i in sel_idx
            ]
        except Exception:
            sel_names = [f"F{i}" for i in range(len(imp))]

        top_n = 20
        top_idx = np.argsort(imp)[::-1][:top_n]
        plt.figure(figsize=(10, 5))
        plt.bar(range(top_n), imp[top_idx], color="steelblue")
        plt.xticks(
            range(top_n),
            [sel_names[i] if i < len(sel_names) else f"F{i}" for i in top_idx],
            rotation=45,
            ha="right",
            fontsize=8,
        )
        plt.ylabel("Importance")
        plt.title(f"Top {top_n} Feature Importances — {best_name}")
        plt.tight_layout()
        save_fig(output_dir, "08_feature_importances_best_model.png")

    return best_name, best_model
