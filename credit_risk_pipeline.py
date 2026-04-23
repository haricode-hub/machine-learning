# ==============================================================================
# END-TO-END ML PIPELINE: Credit Risk Multi-Class Classification
# Dataset  : German Credit Data (UCI via OpenML — 'credit-g')
# Problem  : Multi-class Classification
# Target   : Credit Risk Level — Low_Risk / Medium_Risk / High_Risk
# Requires : scikit-learn>=1.2, pandas, numpy, matplotlib, seaborn, joblib
# ==============================================================================

# ─── STEP 0: IMPORTS ──────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import os
import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets        import fetch_openml
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                      cross_val_score)
from sklearn.preprocessing   import (LabelEncoder, StandardScaler,
                                      OneHotEncoder)
from sklearn.impute           import SimpleImputer
from sklearn.pipeline         import Pipeline
from sklearn.compose          import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif, SelectKBest

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import (RandomForestClassifier,
                                      GradientBoostingClassifier,
                                      ExtraTreesClassifier,
                                      AdaBoostClassifier)
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.naive_bayes     import GaussianNB

from sklearn.metrics import (classification_report, confusion_matrix,
                               accuracy_score, f1_score, roc_auc_score,
                               ConfusionMatrixDisplay)
import joblib

# ─── Global config ────────────────────────────────────────────────────────────
SEED       = 42
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    try:
        plt.style.use('seaborn-whitegrid')
    except OSError:
        pass

sns.set_palette('husl')

def save_fig(filename: str) -> None:
    """Save current figure to outputs/ and close it."""
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


# ==============================================================================
# STEP 1: DATA LOADING
# ==============================================================================
print("\n" + "=" * 65)
print("STEP 1: LOADING DATASET")
print("=" * 65)

print("Fetching 'credit-g' from OpenML (German Credit Data) …")
credit = fetch_openml('credit-g', version=1, as_frame=True, parser='auto')
df     = credit.frame.copy()

print(f"Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")
print(f"\nOriginal target distribution:\n{df['class'].value_counts()}\n")


# ==============================================================================
# STEP 2: MULTI-CLASS TARGET ENGINEERING
# ==============================================================================
print("=" * 65)
print("STEP 2: ENGINEERING 3-CLASS TARGET")
print("=" * 65)

# Business logic
#   Low_Risk    — 'good' credit AND credit_amount ≤ 33rd-percentile
#   Medium_Risk — 'good' credit AND credit_amount >  33rd-percentile
#   High_Risk   — 'bad'  credit (all amounts)
q33 = df['credit_amount'].quantile(0.33)

def assign_risk(row: pd.Series) -> str:
    if row['class'] == 'bad':
        return 'High_Risk'
    return 'Low_Risk' if float(row['credit_amount']) <= q33 else 'Medium_Risk'

df['risk_level'] = df.apply(assign_risk, axis=1)
df = df.drop(columns=['class'])

print(f"33rd-percentile credit_amount threshold : {q33:.0f} DM")
print(f"Risk Level distribution:\n{df['risk_level'].value_counts()}\n")


# ==============================================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
print("=" * 65)
print("STEP 3: EXPLORATORY DATA ANALYSIS")
print("=" * 65)

TARGET = 'risk_level'
X_all  = df.drop(columns=[TARGET])
y_all  = df[TARGET]

# Identify feature types
numeric_cols = X_all.select_dtypes(include=[np.number]).columns.tolist()
cat_cols     = X_all.select_dtypes(
                   include=['object', 'category']).columns.tolist()

print(f"Numeric features     ({len(numeric_cols)}) : {numeric_cols}")
print(f"Categorical features ({len(cat_cols)}) : {cat_cols}")
print(f"\nBasic statistics (numeric):\n{X_all[numeric_cols].describe().round(2)}")

# Missing values check
missing = X_all.isnull().sum()
print(f"\nMissing values:\n"
      f"{missing[missing > 0].to_string() if missing.sum() > 0 else 'None detected.'}")

# ── 3a. Boxplots: numeric features by risk level ──────────────────────────────
n_num = min(6, len(numeric_cols))
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Numeric Feature Distributions by Risk Level",
             fontsize=14, y=1.01)
for i in range(6):
    ax  = axes[i // 3][i % 3]
    if i < n_num:
        col = numeric_cols[i]
        sns.boxplot(x=TARGET, y=col, data=df,
                    order=['Low_Risk', 'Medium_Risk', 'High_Risk'],
                    ax=ax, palette='husl')
        ax.set_title(col)
        ax.tick_params(axis='x', rotation=20)
    else:
        ax.set_visible(False)
plt.tight_layout()
save_fig('01_eda_numeric_boxplots.png')

# ── 3b. Correlation heatmap ────────────────────────────────────────────────────
plt.figure(figsize=(9, 7))
corr = X_all[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, cbar_kws={'shrink': 0.8})
plt.title("Correlation Heatmap — Numeric Features")
plt.tight_layout()
save_fig('02_eda_correlation_heatmap.png')

# ── 3c. Target class distribution ─────────────────────────────────────────────
plt.figure(figsize=(6, 4))
order = ['Low_Risk', 'Medium_Risk', 'High_Risk']
ax    = sns.countplot(x=TARGET, data=df, order=order, palette='husl')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=11)
plt.title("Target Class Distribution")
plt.tight_layout()
save_fig('03_eda_class_distribution.png')

# ── 3d. Categorical feature counts (top 4) ────────────────────────────────────
top_cat = cat_cols[:4]
fig, axes = plt.subplots(1, len(top_cat), figsize=(14, 4))
fig.suptitle("Categorical Feature Value Counts", fontsize=13)
for ax, col in zip(axes, top_cat):
    counts = df[col].value_counts().head(6)
    counts.plot(kind='bar', ax=ax, color=sns.color_palette('husl', len(counts)))
    ax.set_title(col)
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
save_fig('04_eda_categorical_counts.png')


# ==============================================================================
# STEP 4: PREPROCESSING
# ==============================================================================
print("=" * 65)
print("STEP 4: PREPROCESSING")
print("=" * 65)

# ── Encode target ──────────────────────────────────────────────────────────────
le    = LabelEncoder()
y_enc = le.fit_transform(y_all)
print(f"Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ── Stratified 80 / 20 split ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_enc, test_size=0.20, random_state=SEED, stratify=y_enc)
print(f"Train: {X_train.shape}   Test: {X_test.shape}")

# ── Numeric pipeline: median imputation → z-score scaling ─────────────────────
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
])

# ── Categorical pipeline: mode imputation → one-hot encoding ──────────────────
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot',  OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, numeric_cols),
    ('cat', cat_pipeline, cat_cols),
], remainder='drop')

# Fit on train, transform both
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc  = preprocessor.transform(X_test)
print(f"After encoding — Train: {X_train_proc.shape}  "
      f"Test: {X_test_proc.shape}")


# ==============================================================================
# STEP 5: OUTLIER DETECTION & REMOVAL  (IQR method — train set only)
# ==============================================================================
print("\n" + "=" * 65)
print("STEP 5: OUTLIER DETECTION & REMOVAL")
print("=" * 65)

def remove_outliers_iqr(X: pd.DataFrame, y: pd.Series,
                         cols: list, k: float = 3.0):
    """
    Remove rows where any numeric column falls outside [Q1 - k*IQR, Q3 + k*IQR].
    Applied to the RAW training set so preprocessing is refit on clean data.
    """
    keep = pd.Series(True, index=X.index)
    for col in cols:
        q1, q3 = X[col].quantile([0.25, 0.75])
        iqr     = q3 - q1
        keep   &= X[col].between(q1 - k * iqr, q3 + k * iqr)
    return X[keep].copy(), y[keep].copy()

y_train_series           = pd.Series(y_train, index=X_train.index)
X_train_c, y_train_c    = remove_outliers_iqr(
                              X_train, y_train_series, numeric_cols, k=3.0)
n_removed = len(X_train) - len(X_train_c)
print(f"Rows removed : {n_removed}  "
      f"({n_removed / len(X_train) * 100:.1f}% of training set)")

# Refit preprocessor on cleaned training data (prevent test data leakage)
X_train_proc = preprocessor.fit_transform(X_train_c)
X_test_proc  = preprocessor.transform(X_test)        # test set untouched
y_train_arr  = y_train_c.values
print(f"Clean train  : {X_train_proc.shape}")


# ==============================================================================
# STEP 6: FEATURE SELECTION  (Mutual Information — SelectKBest)
# ==============================================================================
print("\n" + "=" * 65)
print("STEP 6: FEATURE SELECTION")
print("=" * 65)

mi_scores = mutual_info_classif(X_train_proc, y_train_arr, random_state=SEED)
K         = min(30, X_train_proc.shape[1])

selector     = SelectKBest(mutual_info_classif, k=K)
X_train_sel  = selector.fit_transform(X_train_proc, y_train_arr)
X_test_sel   = selector.transform(X_test_proc)

print(f"Selected {K} / {X_train_proc.shape[1]} features via Mutual Information")
print(f"Final train shape: {X_train_sel.shape}")

# Plot MI scores
plt.figure(figsize=(10, 4))
plt.bar(range(len(mi_scores)), sorted(mi_scores, reverse=True),
        color='steelblue')
plt.xlabel("Feature Rank (sorted by MI score)")
plt.ylabel("Mutual Information Score")
plt.title("Feature Importance via Mutual Information")
plt.tight_layout()
save_fig('05_feature_importance_mi.png')


# ==============================================================================
# STEP 7: MODEL TRAINING (9 algorithms + Stratified 5-fold CV)
# ==============================================================================
print("\n" + "=" * 65)
print("STEP 7: MODEL TRAINING")
print("=" * 65)

models = {
    "Logistic Regression" : LogisticRegression(
                                max_iter=1000, random_state=SEED,
                                class_weight='balanced'),
    "Decision Tree"       : DecisionTreeClassifier(
                                max_depth=7, random_state=SEED,
                                class_weight='balanced'),
    "Random Forest"       : RandomForestClassifier(
                                n_estimators=200, random_state=SEED,
                                class_weight='balanced', n_jobs=-1),
    "Gradient Boosting"   : GradientBoostingClassifier(
                                n_estimators=150, learning_rate=0.1,
                                max_depth=4, random_state=SEED),
    "Extra Trees"         : ExtraTreesClassifier(
                                n_estimators=200, random_state=SEED,
                                class_weight='balanced', n_jobs=-1),
    "AdaBoost"            : AdaBoostClassifier(
                                n_estimators=100, random_state=SEED),
    "SVM (RBF)"           : SVC(
                                kernel='rbf', probability=True,
                                random_state=SEED, class_weight='balanced'),
    "K-Nearest Neighbors" : KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    "Naive Bayes"         : GaussianNB(),
}

cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results = {}

header = f"{'Model':<24} | {'CV F1 (mean)':>12} {'±':>2} {'Std':>6} " \
         f"| {'Acc':>6} | {'F1':>6} | {'AUC':>6}"
print(f"\n{header}")
print("-" * 72)

for name, model in models.items():
    # 5-fold cross-validation on training data
    cv_scores = cross_val_score(
        model, X_train_sel, y_train_arr,
        cv=cv, scoring='f1_macro', n_jobs=-1)

    # Fit on full clean training set
    model.fit(X_train_sel, y_train_arr)
    y_pred = model.predict(X_test_sel)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='macro')

    # AUC-ROC (one-vs-rest, macro-averaged)
    auc = None
    if hasattr(model, 'predict_proba'):
        try:
            proba = model.predict_proba(X_test_sel)
            auc   = roc_auc_score(y_test, proba,
                                  multi_class='ovr', average='macro')
        except Exception:
            pass

    results[name] = dict(cv_mean=cv_scores.mean(), cv_std=cv_scores.std(),
                         acc=acc, f1=f1, auc=auc, model=model)

    auc_s = f"{auc:.4f}" if auc is not None else "  N/A "
    print(f"{name:<24} | {cv_scores.mean():>12.4f} ± {cv_scores.std():>6.4f} "
          f"| {acc:>6.4f} | {f1:>6.4f} | {auc_s:>6}")


# ==============================================================================
# STEP 8: MODEL EVALUATION & COMPARISON
# ==============================================================================
print("\n" + "=" * 65)
print("STEP 8: MODEL COMPARISON")
print("=" * 65)

results_df = pd.DataFrame({
    name: {
        'CV F1 (mean)'   : v['cv_mean'],
        'Test Accuracy'  : v['acc'],
        'Test F1 (macro)': v['f1'],
        'AUC-ROC'        : v['auc'],
    }
    for name, v in results.items()
}).T.sort_values('Test F1 (macro)', ascending=False)

print(f"\n{results_df.round(4).to_string()}")

# ── Comparison bar chart ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 6))
x, w    = np.arange(len(results_df)), 0.22
ax.bar(x - w,     results_df['CV F1 (mean)'],    w, label='CV F1 (macro)')
ax.bar(x,         results_df['Test Accuracy'],    w, label='Test Accuracy')
ax.bar(x + w,     results_df['Test F1 (macro)'],  w, label='Test F1 (macro)')
ax.set_xticks(x)
ax.set_xticklabels(results_df.index, rotation=30, ha='right', fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Score')
ax.set_title('Model Comparison — CV F1 vs Test Accuracy vs Test F1 (macro)')
ax.legend()
plt.tight_layout()
save_fig('06_model_comparison.png')


# ==============================================================================
# STEP 9: BEST MODEL — DETAILED EVALUATION
# ==============================================================================
print("\n" + "=" * 65)
print("STEP 9: BEST MODEL — DETAILED EVALUATION")
print("=" * 65)

best_name  = results_df['Test F1 (macro)'].idxmax()
best_model = results[best_name]['model']

print(f"Best Model : {best_name}\n")
y_pred_best = best_model.predict(X_test_sel)

# ── Classification report ──────────────────────────────────────────────────────
print("Classification Report:")
print(classification_report(y_test, y_pred_best, target_names=le.classes_))

# ── Confusion matrix ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred_best),
    display_labels=le.classes_,
).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
save_fig('07_confusion_matrix.png')

# ── Feature importances (tree-based models) ────────────────────────────────────
if hasattr(best_model, 'feature_importances_'):
    imp = best_model.feature_importances_
    # Reconstruct feature names from preprocessor
    try:
        cat_enc   = preprocessor.named_transformers_['cat']['onehot']
        cat_names = cat_enc.get_feature_names_out(cat_cols).tolist()
        all_names = numeric_cols + cat_names
        sel_idx   = selector.get_support(indices=True)
        sel_names = [all_names[i] if i < len(all_names) else f'F{i}'
                     for i in sel_idx]
    except Exception:
        sel_names = [f'F{i}' for i in range(len(imp))]

    top_n   = 20
    top_idx = np.argsort(imp)[::-1][:top_n]
    plt.figure(figsize=(10, 5))
    plt.bar(range(top_n), imp[top_idx], color='steelblue')
    plt.xticks(range(top_n),
               [sel_names[i] if i < len(sel_names) else f'F{i}'
                for i in top_idx],
               rotation=45, ha='right', fontsize=8)
    plt.ylabel("Importance")
    plt.title(f"Top {top_n} Feature Importances — {best_name}")
    plt.tight_layout()
    save_fig('08_feature_importances_best_model.png')


# ==============================================================================
# STEP 10: PRODUCTION PREDICTION PIPELINE
# ==============================================================================
print("\n" + "=" * 65)
print("STEP 10: PRODUCTION PREDICTION PIPELINE")
print("=" * 65)


class CreditRiskPipeline:
    """
    Production-ready end-to-end Credit Risk prediction pipeline.

    Chains: raw DataFrame → preprocessing → feature selection → model → labels

    Usage
    -----
    pipeline = CreditRiskPipeline.load('outputs/credit_risk_pipeline.pkl')
    labels   = pipeline.predict(X_new)          # array of class strings
    proba_df = pipeline.predict_proba(X_new)    # DataFrame with class columns
    """

    def __init__(self, preprocessor: ColumnTransformer,
                 selector: SelectKBest,
                 model,
                 label_encoder: LabelEncoder) -> None:
        self.preprocessor  = preprocessor
        self.selector      = selector
        self.model         = model
        self.label_encoder = label_encoder

    # ── Internal helper ───────────────────────────────────────────────────────
    def _transform(self, X_raw: pd.DataFrame) -> np.ndarray:
        X_proc = self.preprocessor.transform(X_raw)
        return self.selector.transform(X_proc)

    # ── Public API ────────────────────────────────────────────────────────────
    def predict(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Return predicted risk-level labels (string array)."""
        return self.label_encoder.inverse_transform(
            self.model.predict(self._transform(X_raw))
        )

    def predict_proba(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Return class probabilities as a labelled DataFrame."""
        if not hasattr(self.model, 'predict_proba'):
            raise NotImplementedError(
                f"{type(self.model).__name__} does not support predict_proba.")
        proba = self.model.predict_proba(self._transform(X_raw))
        return pd.DataFrame(proba, columns=self.label_encoder.classes_)

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        joblib.dump(self, path)
        print(f"  Pipeline saved → {path}")

    @staticmethod
    def load(path: str) -> 'CreditRiskPipeline':
        return joblib.load(path)


# ── Instantiate & persist ──────────────────────────────────────────────────────
pipeline      = CreditRiskPipeline(preprocessor, selector, best_model, le)
artifact_path = os.path.join(OUTPUT_DIR, 'credit_risk_pipeline.pkl')
pipeline.save(artifact_path)

# ── Demo inference on held-out samples ────────────────────────────────────────
sample      = X_test.head(5).reset_index(drop=True)
pred_labels = pipeline.predict(sample)

try:
    pred_proba = pipeline.predict_proba(sample).round(3)
    demo_df    = pd.DataFrame({'Predicted Risk': pred_labels}).join(pred_proba)
except NotImplementedError:
    demo_df    = pd.DataFrame({'Predicted Risk': pred_labels})

print("\nSample Predictions:")
print(demo_df.to_string())

# ── Ground truth for the same samples ─────────────────────────────────────────
true_labels = le.inverse_transform(y_test[:5])
print(f"\nGround Truth : {true_labels}")


# ==============================================================================
# SUMMARY
# ==============================================================================
print("\n" + "=" * 65)
print("PIPELINE COMPLETE — FINAL SUMMARY")
print("=" * 65)
print(f"\n{'Model':<24}  {'Acc':>6}  {'F1 (macro)':>10}  {'AUC-ROC':>8}")
print("-" * 58)
for name, v in results_df.iterrows():
    auc_s = f"{v['AUC-ROC']:.4f}" if v['AUC-ROC'] is not None else "  N/A "
    print(f"  {name:<22}  {v['Test Accuracy']:>6.4f}  "
          f"{v['Test F1 (macro)']:>10.4f}  {auc_s:>8}")
print("=" * 65)
print(f"  Best Model  : {best_name}")
print(f"  Test Acc    : {results[best_name]['acc']:.4f}")
print(f"  Test F1     : {results[best_name]['f1']:.4f}")
auc_best = results[best_name]['auc']
print(f"  AUC-ROC     : {auc_best:.4f}" if auc_best else "  AUC-ROC     : N/A")
print(f"  Outputs     : {OUTPUT_DIR}/")
print("=" * 65)
