# src/eda.py — STEP 3: Exploratory Data Analysis
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import save_fig

_RISK_ORDER = ["Low_Risk", "Medium_Risk", "High_Risk"]


def run_eda(
    df: pd.DataFrame,
    target: str,
    numeric_cols: list[str],
    cat_cols: list[str],
    output_dir: str,
) -> None:
    """
    Perform basic EDA and save four diagnostic plots to *output_dir*.

    Plots saved
    -----------
    01_eda_numeric_boxplots.png   — numeric features split by risk level
    02_eda_correlation_heatmap.png — Pearson correlation (lower triangle)
    03_eda_class_distribution.png  — target class counts
    04_eda_categorical_counts.png  — top-4 categorical feature distributions
    """
    X = df.drop(columns=[target])

    # ── Console summary ──────────────────────────────────────────────────────
    print(f"Numeric features     ({len(numeric_cols)}) : {numeric_cols}")
    print(f"Categorical features ({len(cat_cols)}) : {cat_cols}")
    print(f"\nBasic statistics (numeric):\n{X[numeric_cols].describe().round(2)}")

    missing = X.isnull().sum()
    if missing.sum() > 0:
        print(f"\nMissing values:\n{missing[missing > 0].to_string()}")
    else:
        print("\nMissing values : None detected.")

    # ── Plot 1: Boxplots — numeric features by risk level ────────────────────
    n = min(6, len(numeric_cols))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Numeric Feature Distributions by Risk Level", fontsize=14, y=1.01)
    for i in range(6):
        ax = axes[i // 3][i % 3]
        if i < n:
            sns.boxplot(
                x=target,
                y=numeric_cols[i],
                data=df,
                order=_RISK_ORDER,
                ax=ax,
                palette="husl",
            )
            ax.set_title(numeric_cols[i])
            ax.tick_params(axis="x", rotation=20)
        else:
            ax.set_visible(False)
    plt.tight_layout()
    save_fig(output_dir, "01_eda_numeric_boxplots.png")

    # ── Plot 2: Correlation heatmap ───────────────────────────────────────────
    plt.figure(figsize=(9, 7))
    corr = X[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Correlation Heatmap — Numeric Features")
    plt.tight_layout()
    save_fig(output_dir, "02_eda_correlation_heatmap.png")

    # ── Plot 3: Target class distribution ─────────────────────────────────────
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x=target, data=df, order=_RISK_ORDER, palette="husl")
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=11,
        )
    plt.title("Target Class Distribution")
    plt.tight_layout()
    save_fig(output_dir, "03_eda_class_distribution.png")

    # ── Plot 4: Categorical value counts (top 4 columns) ──────────────────────
    top_cat = cat_cols[:4]
    fig, axes = plt.subplots(1, len(top_cat), figsize=(14, 4))
    fig.suptitle("Categorical Feature Value Counts", fontsize=13)
    for ax, col in zip(axes, top_cat):
        counts = df[col].value_counts().head(6)
        counts.plot(
            kind="bar",
            ax=ax,
            color=sns.color_palette("husl", len(counts)),
        )
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    save_fig(output_dir, "04_eda_categorical_counts.png")
