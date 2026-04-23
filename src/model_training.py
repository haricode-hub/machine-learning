# src/model_training.py — STEP 7: Define and train all ML algorithms
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def get_models(seed: int = 42) -> dict:
    """
    Return a dict of {name: unfitted_model} for all 9 algorithms.

    All tree-based / linear models use ``class_weight='balanced'`` to
    handle the inherent class imbalance in credit-risk data.
    """
    return {
        # ── Classic baselines ─────────────────────────────────────────────────
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=seed,
            class_weight="balanced",
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=7,
            random_state=seed,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=seed,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100,
            random_state=seed,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            probability=True,
            random_state=seed,
            class_weight="balanced",
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        # ── Advanced boosting models ──────────────────────────────────────────
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=63,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=5,
            max_leaf_nodes=63,
            random_state=seed,
            class_weight="balanced",
        ),
        # ── Stacking ensemble (RF + LightGBM + LR base → LR meta) ────────────
        "Stacking Ensemble": StackingClassifier(
            estimators=[
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=seed,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
                (
                    "lgbm",
                    LGBMClassifier(
                        n_estimators=100,
                        learning_rate=0.05,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
                (
                    "lr",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=seed,
                        class_weight="balanced",
                    ),
                ),
            ],
            final_estimator=LogisticRegression(
                max_iter=1000, random_state=seed, C=0.5
            ),
            cv=3,
            n_jobs=-1,
        ),
    }


def train_models(
    models: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
) -> dict:
    """
    Train every model with 5-fold stratified CV and evaluate on the test set.

    For each model the function records:
      - cv_mean / cv_std  : cross-validated macro F1 on training data
      - acc               : test-set accuracy
      - f1                : test-set macro F1
      - auc               : test-set macro OvR AUC-ROC (None if unavailable)
      - model             : the fitted estimator

    Returns
    -------
    results : dict
        Keyed by model name; values are the metric dicts described above.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results: dict = {}

    header = (
        f"{'Model':<24} | {'CV F1 (mean)':>12} {'±':>2} {'Std':>6} "
        f"| {'Acc':>6} | {'F1':>6} | {'AUC':>6}"
    )
    print(f"\n{header}")
    print("-" * 72)

    for name, model in models.items():
        # 5-fold CV on training data
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
        )

        # Full fit on cleaned training set
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")

        auc = None
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
                auc = roc_auc_score(
                    y_test, proba, multi_class="ovr", average="macro"
                )
            except Exception:
                pass

        results[name] = dict(
            cv_mean=cv_scores.mean(),
            cv_std=cv_scores.std(),
            acc=acc,
            f1=f1,
            auc=auc,
            model=model,
        )

        auc_s = f"{auc:.4f}" if auc is not None else "  N/A "
        print(
            f"{name:<24} | {cv_scores.mean():>12.4f} ± {cv_scores.std():>6.4f} "
            f"| {acc:>6.4f} | {f1:>6.4f} | {auc_s:>6}"
        )

    return results
