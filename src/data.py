"""Data loading, cleaning, and splitting for Themis.

Cleaning decisions here mirror the findings in notebooks/01_eda.ipynb:
- EDUCATION codes {0, 5, 6} are undocumented -> collapsed into 4 (others)
- MARRIAGE code {0} is undocumented -> collapsed into 3 (others)
- PAY_* codes <= 0 (i.e. -2, -1, 0) are collapsed to 0 ("not delinquent this
  month") since -2/0 aren't defined in the original paper and aren't a clean
  ordinal continuation of the 1..9 "months delinquent" scale
- Exact duplicate rows are dropped (35 found in EDA, no label conflicts)
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "default_of_credit_card_clients.csv"

TARGET = "default_next_month"
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
NUMERIC_COLS = ["LIMIT_BAL", "AGE"] + PAY_COLS + BILL_COLS + PAY_AMT_COLS
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Row-safe cleaning (no dedup) -- also used by the API to normalize a
    single incoming request the same way training data was normalized."""
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    for col in PAY_COLS:
        df[col] = df[col].clip(lower=0)

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    return normalize_categories(df)


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def make_splits(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split. No time column to split on (see EDA
    notebook section 8) so a stratified random split is the correct choice.
    """
    X = df[FEATURE_COLS]
    y = df[TARGET]
    limit_bal = df["LIMIT_BAL"]

    X_train, X_test, y_train, y_test, lb_train, lb_test = train_test_split(
        X, y, limit_bal, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, lb_train, lb_test
