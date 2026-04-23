# src/prediction_pipeline.py — STEP 10: Production-ready inference pipeline
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest
from sklearn.preprocessing import LabelEncoder


class CreditRiskPipeline:
    """
    Production-ready end-to-end Credit Risk prediction pipeline.

    Chains the full transformation sequence:
        raw DataFrame → preprocessor → feature selector → model → class labels

    Usage
    -----
    >>> pipeline = CreditRiskPipeline.load("outputs/credit_risk_pipeline.pkl")
    >>> labels   = pipeline.predict(X_new)           # np.ndarray of strings
    >>> proba_df = pipeline.predict_proba(X_new)     # DataFrame with class columns
    """

    def __init__(
        self,
        preprocessor: ColumnTransformer,
        selector: SelectKBest,
        model,
        label_encoder: LabelEncoder,
    ) -> None:
        self.preprocessor = preprocessor
        self.selector = selector
        self.model = model
        self.label_encoder = label_encoder

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _transform(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Apply the fitted preprocessor + selector to raw input data."""
        X_proc = self.preprocessor.transform(X_raw)
        return self.selector.transform(X_proc)

    # ── Public prediction API ─────────────────────────────────────────────────

    def predict(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Return predicted risk-level labels as a string array."""
        return self.label_encoder.inverse_transform(
            self.model.predict(self._transform(X_raw))
        )

    def predict_proba(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """
        Return per-class probabilities as a labelled DataFrame.

        Raises
        ------
        NotImplementedError
            If the underlying model does not support ``predict_proba``.
        """
        if not hasattr(self.model, "predict_proba"):
            raise NotImplementedError(
                f"{type(self.model).__name__} does not support predict_proba."
            )
        proba = self.model.predict_proba(self._transform(X_raw))
        return pd.DataFrame(proba, columns=self.label_encoder.classes_)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Serialise the entire pipeline (all fitted objects) to *path*."""
        joblib.dump(self, path)
        print(f"  Pipeline saved → {path}")

    @staticmethod
    def load(path: str) -> "CreditRiskPipeline":
        """Deserialise a previously saved pipeline from *path*."""
        return joblib.load(path)
