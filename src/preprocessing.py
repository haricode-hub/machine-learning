# src/preprocessing.py — STEP 4: Encoding, splitting, and feature transformation
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


def encode_target(
    y: pd.Series,
) -> tuple[np.ndarray, LabelEncoder]:
    """
    Encode string class labels to integers.

    Returns
    -------
    y_enc : np.ndarray
        Integer-encoded target array.
    le : LabelEncoder
        Fitted encoder (needed for inverse_transform later).
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print(f"Label encoding : {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return y_enc, le


def split_data(
    X: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Stratified 80/20 train-test split (preserves class proportions).

    Returns
    -------
    X_train, X_test : pd.DataFrame
    y_train, y_test : np.ndarray
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    print(f"Train : {X_train.shape}   Test : {X_test.shape}")
    return X_train, X_test, y_train, y_test


def create_preprocessor(
    numeric_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer:
    """
    Build an **unfitted** ColumnTransformer that:
      - Numeric  : median imputation → z-score scaling
      - Categorical : mode imputation  → one-hot encoding
    """
    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipeline, numeric_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def fit_transform_data(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit *preprocessor* on **train** data only, then transform both splits.

    Calling fit on train only prevents any test-data leakage into the scaler
    or imputer statistics.

    Returns
    -------
    X_train_proc, X_test_proc : np.ndarray
    """
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    print(
        f"After encoding — Train: {X_train_proc.shape}  Test: {X_test_proc.shape}"
    )
    return X_train_proc, X_test_proc
