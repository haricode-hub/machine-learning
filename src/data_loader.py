# src/data_loader.py — STEP 1: Load raw dataset from OpenML
import pandas as pd
from sklearn.datasets import fetch_openml


def load_data() -> pd.DataFrame:
    """
    Fetch the German Credit Data ('credit-g') from OpenML.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with all original columns intact.
    """
    print("Fetching 'credit-g' (German Credit Data) from OpenML …")
    credit = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df = credit.frame.copy()

    print(f"Shape   : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Columns : {list(df.columns)}")
    print(f"\nOriginal target distribution:\n{df['class'].value_counts()}\n")

    return df
