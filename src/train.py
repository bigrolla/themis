"""Stage 3: MLflow-tracked training run for Themis.

Re-runs the same model selection + calibration workflow developed in
notebooks/02_model_and_cost_eval.ipynb, but wrapped in MLflow tracking so
every run's params/metrics/artifacts are recorded, and the winning model is
registered in the MLflow Model Registry.

Usage:
    python -m src.train
"""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import cost as cost_mod
from src.data import load_clean, make_splits
from src.preprocessing import build_preprocessor

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "themis-credit-default"
REGISTERED_MODEL_NAME = "themis-default-model"
RANDOM_STATE = 42


def evaluate(model, X_test, y_test, lb_test):
    probs = model.predict_proba(X_test)[:, 1]
    preds_50 = (probs >= 0.5).astype(int)
    best_t, best_cost, _ = cost_mod.find_optimal_threshold(y_test.values, probs, lb_test.values)
    preds_opt = (probs >= best_t).astype(int)

    return {
        "roc_auc": roc_auc_score(y_test, probs),
        "pr_auc": average_precision_score(y_test, probs),
        "brier": brier_score_loss(y_test, probs),
        "accuracy_at_0.5": accuracy_score(y_test, preds_50),
        "accuracy_at_optimal": accuracy_score(y_test, preds_opt),
        "cost_at_0.5": cost_mod.expected_cost(y_test.values, preds_50, lb_test.values),
        "cost_at_optimal": best_cost,
        "optimal_threshold": best_t,
    }


def train_and_log(name, pipe, grid, X_train, y_train, X_test, y_test, lb_test, cv, register: bool):
    with mlflow.start_run(run_name=name):
        search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)

        mlflow.log_params({f"grid__{k}": v for k, v in search.best_params_.items()})
        mlflow.log_metric("cv_pr_auc", search.best_score_)

        calibrated = CalibratedClassifierCV(search.best_estimator_, method="isotonic", cv=5)
        calibrated.fit(X_train, y_train)

        metrics = evaluate(calibrated, X_test, y_test, lb_test)
        mlflow.log_metrics(metrics)
        mlflow.log_param("calibration_method", "isotonic")
        mlflow.log_param("cost_lgd", cost_mod.LGD)
        mlflow.log_param("cost_margin_rate", cost_mod.MARGIN_RATE)

        sample_input = X_train.head(5)
        signature = mlflow.models.infer_signature(sample_input, calibrated.predict_proba(sample_input))

        model_info = mlflow.sklearn.log_model(
            calibrated,
            name="model",
            signature=signature,
            registered_model_name=REGISTERED_MODEL_NAME if register else None,
            serialization_format="cloudpickle",
        )

        print(f"[{name}] cv_pr_auc={search.best_score_:.4f}  " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        return calibrated, metrics, getattr(model_info, "registered_model_version", None)


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_clean()
    X_train, X_test, y_train, y_test, lb_train, lb_test = make_splits(df, test_size=0.2, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    logreg_pipe = Pipeline([
        ("prep", build_preprocessor(scale_numeric=True)),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
    ])
    logreg_grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_pipe = Pipeline([
        ("prep", build_preprocessor(scale_numeric=False)),
        ("clf", XGBClassifier(
            scale_pos_weight=scale_pos_weight, eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
    xgb_grid = {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [3, 4],
        "clf__learning_rate": [0.05, 0.1],
    }

    logreg_model, logreg_metrics, _ = train_and_log(
        "logreg-baseline", logreg_pipe, logreg_grid, X_train, y_train, X_test, y_test, lb_test, cv, register=False,
    )
    xgb_model, xgb_metrics, xgb_version = train_and_log(
        "xgboost-main", xgb_pipe, xgb_grid, X_train, y_train, X_test, y_test, lb_test, cv, register=True,
    )

    client = mlflow.MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "production", xgb_version)
    print(f"Registered {REGISTERED_MODEL_NAME} v{xgb_version} and aliased 'production'")

    # Plain joblib artifacts for the API to load directly. MLflow is the
    # system of record for experiment tracking/versioning; the API loads a
    # static exported artifact rather than depending on a reachable MLflow
    # tracking server at inference time.
    models_dir = Path(__file__).resolve().parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(xgb_model, models_dir / "xgboost_calibrated.joblib")
    joblib.dump(logreg_model, models_dir / "logreg_calibrated.joblib")

    metadata = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "version": xgb_version,
        "alias": "production",
        "metrics": xgb_metrics,
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=float)

    return logreg_metrics, xgb_metrics


if __name__ == "__main__":
    main()
