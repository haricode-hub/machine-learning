# src/feature_selection.py — STEP 6: Mutual-Information feature selection
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_selection import SelectKBest, mutual_info_classif

from src.utils import save_fig


def select_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 30,
    seed: int = 42,
    output_dir: str = "outputs",
) -> tuple[np.ndarray, np.ndarray, SelectKBest]:
    """
    Select the top-*k* features using Mutual Information.

    The selector is fitted on *X_train* only and then applied to both
    splits, preserving the no-leakage guarantee.

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Preprocessed feature matrices.
    y_train : np.ndarray
        Encoded training labels.
    k : int
        Number of features to keep (capped at the available count).
    seed : int
        Random seed for MI estimator.
    output_dir : str
        Directory for the saved MI-score bar chart.

    Returns
    -------
    X_train_sel, X_test_sel : np.ndarray
    selector : SelectKBest (fitted)
    """
    k = min(k, X_train.shape[1])

    # Compute MI scores for the bar chart (independent of the selector)
    mi_scores = mutual_info_classif(X_train, y_train, random_state=seed)

    selector = SelectKBest(mutual_info_classif, k=k)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)

    print(f"Selected {k} / {X_train.shape[1]} features via Mutual Information")
    print(f"Final train shape : {X_train_sel.shape}")

    # Plot MI scores (all features, sorted descending)
    plt.figure(figsize=(10, 4))
    plt.bar(range(len(mi_scores)), sorted(mi_scores, reverse=True), color="steelblue")
    plt.xlabel("Feature rank (sorted by MI score)")
    plt.ylabel("Mutual Information Score")
    plt.title("Feature Importance via Mutual Information")
    plt.tight_layout()
    save_fig(output_dir, "05_feature_importance_mi.png")

    return X_train_sel, X_test_sel, selector
