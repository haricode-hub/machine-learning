# src/target_engineering.py — STEP 2: Engineer 3-class risk-level target
import pandas as pd


def engineer_target(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Replace the binary 'class' column with a 3-class 'risk_level' column.

    Business logic
    --------------
    - High_Risk   : original label == 'bad'  (any credit amount)
    - Low_Risk    : original label == 'good' AND credit_amount ≤ 33rd percentile
    - Medium_Risk : original label == 'good' AND credit_amount >  33rd percentile

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame containing 'class' and 'credit_amount' columns.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with 'class' dropped and 'risk_level' added.
    q33 : float
        33rd-percentile threshold used for the Low / Medium split.
    """
    df = df.copy()
    q33 = df["credit_amount"].quantile(0.33)

    def _assign_risk(row: pd.Series) -> str:
        if row["class"] == "bad":
            return "High_Risk"
        return "Low_Risk" if float(row["credit_amount"]) <= q33 else "Medium_Risk"

    df["risk_level"] = df.apply(_assign_risk, axis=1)
    df = df.drop(columns=["class"])

    print(f"33rd-percentile credit_amount threshold : {q33:.0f} DM")
    print(f"Risk Level distribution:\n{df['risk_level'].value_counts()}\n")

    return df, q33
