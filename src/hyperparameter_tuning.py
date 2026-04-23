# src/hyperparameter_tuning.py — STEP 7b: RandomizedSearchCV for top models
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ── Parameter search spaces ────────────────────────────────────────────────────
# Only models that appear here will be tuned; all others are skipped.
_PARAM_GRIDS: dict[str, dict] = {
    "XGBoost": {
        "n_estimators"     : [200, 300, 500],
        "max_depth"        : [4, 5, 6, 7],
        "learning_rate"    : [0.01, 0.05, 0.1],
        "subsample"        : [0.7, 0.8, 0.9],
        "colsample_bytree" : [0.7, 0.8, 0.9],
        "min_child_weight" : [1, 3, 5],
        "gamma"            : [0, 0.1, 0.2],
    },
    "LightGBM": {
        "n_estimators"      : [200, 300, 500],
        "max_depth"         : [4, 5, 6, -1],
        "learning_rate"     : [0.01, 0.05, 0.1],
        "num_leaves"        : [31, 63, 127],
        "min_child_samples" : [10, 20, 30],
        "subsample"         : [0.7, 0.8, 0.9],
        "colsample_bytree"  : [0.7, 0.8, 0.9],
    },
    "HistGradientBoosting": {
        "max_iter"        : [200, 300, 500],
        "max_depth"       : [None, 5, 10, 15],
        "learning_rate"   : [0.01, 0.05, 0.1],
        "min_samples_leaf": [10, 20, 30],
        "max_leaf_nodes"  : [31, 63, 127],
    },
    "Random Forest": {
        "n_estimators"     : [200, 300, 500],
        "max_depth"        : [None, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf" : [1, 2, 4],
        "max_features"     : ["sqrt", "log2"],
    },
    "Gradient Boosting": {
        "n_estimators" : [150, 200, 300],
        "max_depth"    : [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample"    : [0.7, 0.8, 0.9],
        "min_samples_split": [2, 5],
    },
}


def tune_top_models(
    results: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    top_n: int = 3,
    n_iter: int = 20,
    seed: int = 42,
) -> dict:
    """
    Run ``RandomizedSearchCV`` on the top-*top_n* models ranked by CV F1,
    provided they have a predefined parameter grid.

    Fitted tuned models replace the originals in *results* so downstream
    comparison uses the best hyperparameters found.

    Parameters
    ----------
    results  : dict  — output of model_training.train_models()
    X_train  : np.ndarray — SMOTE-balanced feature matrix
    y_train  : np.ndarray — SMOTE-balanced labels
    X_test   : np.ndarray — original (unbalanced) test features
    y_test   : np.ndarray — original test labels
    top_n    : int  — how many models to tune
    n_iter   : int  — random parameter combinations per model
    seed     : int

    Returns
    -------
    results : dict  (same structure; tuned entries updated in-place)
    """
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    # Sort models by CV F1 descending
    sorted_names = sorted(
        results.keys(), key=lambda n: results[n]["cv_mean"], reverse=True
    )

    tuned = 0
    for name in sorted_names:
        if tuned >= top_n:
            break
        if name not in _PARAM_GRIDS:
            print(f"  Skipping {name} — no param grid defined.")
            continue

        print(f"\n  Tuning '{name}' … (n_iter={n_iter}, cv=3, scoring=f1_macro)")
        base_model = results[name]["model"]

        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=_PARAM_GRIDS[name],
            n_iter=n_iter,
            scoring="f1_macro",
            cv=cv,
            random_state=seed,
            n_jobs=-1,
            verbose=0,
            refit=True,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_

        # Evaluate tuned model on test set
        y_pred = best.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="macro")

        auc = None
        if hasattr(best, "predict_proba"):
            try:
                proba = best.predict_proba(X_test)
                auc   = roc_auc_score(
                    y_test, proba, multi_class="ovr", average="macro"
                )
            except Exception:
                pass

        print(
            f"    Best params : {search.best_params_}\n"
            f"    CV F1       : {search.best_score_:.4f}  "
            f"| Test Acc : {acc:.4f}  | Test F1 : {f1:.4f}"
        )

        results[name].update(
            dict(
                cv_mean=search.best_score_,
                cv_std=0.0,
                acc=acc,
                f1=f1,
                auc=auc,
                model=best,
            )
        )
        tuned += 1

    return results
