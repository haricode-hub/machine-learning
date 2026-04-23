# src/class_balancing.py — STEP 6b: SMOTE oversampling to fix class imbalance
import numpy as np
from imblearn.over_sampling import SMOTE


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique) to balance
    the training set class distribution.

    SMOTE synthesises new minority-class samples by interpolating between
    existing nearest neighbours in feature space, avoiding simple duplication.

    Applied to the **training split only** — the test set is never touched,
    ensuring unbiased evaluation on real, unseen class proportions.

    Parameters
    ----------
    X_train : np.ndarray
        Preprocessed + feature-selected training matrix.
    y_train : np.ndarray
        Integer-encoded training labels.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    X_bal, y_bal : np.ndarray
        Balanced training data with equal class representation.
    """
    unique_before, counts_before = np.unique(y_train, return_counts=True)
    print(
        f"Before SMOTE : {dict(zip(unique_before.tolist(), counts_before.tolist()))}"
    )

    sm = SMOTE(random_state=seed, k_neighbors=5)
    X_bal, y_bal = sm.fit_resample(X_train, y_train)

    unique_after, counts_after = np.unique(y_bal, return_counts=True)
    print(
        f"After  SMOTE : {dict(zip(unique_after.tolist(), counts_after.tolist()))}"
    )
    print(f"Balanced train size : {len(X_bal)} rows")

    return X_bal, y_bal
