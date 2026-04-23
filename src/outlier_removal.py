# src/outlier_removal.py — STEP 5: IQR-based outlier removal (train set only)
import numpy as np
import pandas as pd


def remove_outliers_iqr(
    X: pd.DataFrame,
    y: np.ndarray,
    numeric_cols: list[str],
    k: float = 3.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Remove training rows where **any** numeric column falls outside
    the fence [Q1 - k·IQR,  Q3 + k·IQR].

    This is applied to the **raw** training DataFrame (before the
    ColumnTransformer is fitted) so that outlier statistics never
    contaminate the test set, and the preprocessor is refit on clean data.

    Parameters
    ----------
    X : pd.DataFrame
        Raw training features (original indices preserved).
    y : np.ndarray
        Corresponding labels in the same row order as X.
    numeric_cols : list[str]
        Columns to inspect for outliers.
    k : float
        IQR multiplier (default 3.0 — catches only extreme outliers).

    Returns
    -------
    X_clean : pd.DataFrame
    y_clean : np.ndarray
    """
    keep = pd.Series(True, index=X.index)
    for col in numeric_cols:
        q1, q3 = X[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        keep &= X[col].between(q1 - k * iqr, q3 + k * iqr)

    # Align y with X using the original index
    y_series = pd.Series(y, index=X.index)
    X_clean = X[keep].copy()
    y_clean = y_series[keep].values

    removed = int((~keep).sum())
    print(
        f"Outliers removed : {removed}  "
        f"({removed / len(X) * 100:.1f}% of training set)"
    )
    print(f"Clean train size : {len(X_clean)} rows")
    return X_clean, y_clean
