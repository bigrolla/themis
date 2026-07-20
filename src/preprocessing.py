"""Feature preprocessing pipelines for Themis models.

Both the logistic regression baseline and the XGBoost model share the same
one-hot-encoded feature matrix, so SHAP explanations and coefficient/gain
comparisons in later stages line up on identical columns. Fitting happens
inside sklearn Pipelines / cross-validation folds only -- never on the full
dataset before splitting -- so no split-leakage from encoding/scaling.
"""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_COLS, NUMERIC_COLS


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("scaler", StandardScaler())] if scale_numeric else [("passthrough", "passthrough")]
    numeric_pipeline = Pipeline(numeric_steps) if scale_numeric else "passthrough"

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ("num", numeric_pipeline, NUMERIC_COLS),
    ])
