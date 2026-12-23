"""Train candidate regressors, track them in MLflow and save the best one.

Usage:
    python -m src.train               # train + log every run to MLflow
    python -m src.train --no-mlflow   # same, without tracking (fast; used in tests/CI)

Lab contract (CIE Task 1): SVR and RandomForest are compared on a fixed
80/20 split (random_state=42) and the best by hold-out RMSE is served.
Extra candidates (scaled SVR, Ridge) and 5-fold CV are logged for analysis
in results/model_comparison.json. They only compete for the served slot when
you pass --select-from all.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src import config

log = logging.getLogger("train")

# Models the CIE brief requires; only these compete for the served slot.
REQUIRED = ("SVR", "RandomForest")


@dataclass
class Candidate:
    name: str
    estimator: BaseEstimator
    params: dict
    metrics: dict = field(default_factory=dict)
    run_id: str | None = None


def build_candidates() -> list[Candidate]:
    svr_params = {"kernel": "rbf", "C": 100, "epsilon": 0.1}
    rf_params = {"n_estimators": 100, "random_state": config.RANDOM_STATE}
    ridge_params = {"alpha": 1.0}
    return [
        Candidate("SVR", SVR(**svr_params), svr_params),
        Candidate("RandomForest", RandomForestRegressor(**rf_params), rf_params),
        # SVR's RBF kernel is distance-based, so unscaled rainfall (50-500)
        # dominates vegetation_index (0.1-0.9). Scaling is the obvious fix.
        Candidate(
            "SVR_scaled",
            make_pipeline(StandardScaler(), SVR(**svr_params)),
            {**svr_params, "scaler": "standard"},
        ),
        Candidate(
            "Ridge",
            make_pipeline(StandardScaler(), Ridge(**ridge_params)),
            {**ridge_params, "scaler": "standard"},
        ),
    ]


def load_data(path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path or config.DATA_PATH)
    missing = set(config.FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"training data is missing columns: {sorted(missing)}")
    if df[config.FEATURES + [config.TARGET]].isna().any().any():
        raise ValueError("training data contains missing values")
    return df[config.FEATURES], df[config.TARGET]


def evaluate(cand: Candidate, X_train, X_test, y_train, y_test, X_all, y_all) -> None:
    model = cand.estimator
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_rmse = -cross_val_score(
        clone(model), X_all, y_all, cv=cv, scoring="neg_root_mean_squared_error"
    )
    cand.metrics = {
        "mae": round(float(mean_absolute_error(y_test, preds)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
        "cv_rmse_std": round(float(cv_rmse.std()), 4),
    }


def log_to_mlflow(cand: Candidate, X_train) -> str:
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    with mlflow.start_run(run_name=cand.name) as run:
        mlflow.set_tag("priority", "high")
        mlflow.set_tag("required_by_brief", str(cand.name in REQUIRED).lower())
        mlflow.log_params(cand.params)
        mlflow.log_metrics(cand.metrics)
        signature = infer_signature(X_train, cand.estimator.predict(X_train))
        mlflow.sklearn.log_model(
            cand.estimator, name="model", signature=signature, input_example=X_train.head(2)
        )
        return run.info.run_id


def train(
    use_mlflow: bool = True,
    select_from: str = "required",
    metric: str = "rmse",
    data_path: Path | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
) -> dict:
    data_path = data_path or config.DATA_PATH
    models_dir = models_dir or config.MODELS_DIR
    results_dir = results_dir or config.RESULTS_DIR
    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    log.info("loaded %d rows (%d train / %d test)", len(X), len(X_train), len(X_test))

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(config.EXPERIMENT_NAME)

    candidates = build_candidates()
    for cand in candidates:
        evaluate(cand, X_train, X_test, y_train, y_test, X, y)
        if use_mlflow:
            cand.run_id = log_to_mlflow(cand, X_train)
        log.info("%-13s %s", cand.name, cand.metrics)

    required = [c for c in candidates if c.name in REQUIRED]
    pool = required if select_from == "required" else candidates
    best = min(pool, key=lambda c: c.metrics[metric])
    lab_best = min(required, key=lambda c: c.metrics["rmse"])

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.estimator, models_dir / config.MODEL_FILE)
    metadata = {
        "model_name": best.name,
        "run_id": best.run_id,
        "features": config.FEATURES,
        "target": config.TARGET,
        "selection": {"pool": select_from, "metric": metric},
        "metrics": best.metrics,
        "params": best.params,
        "n_train_rows": len(X_train),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (models_dir / config.METADATA_FILE).write_text(json.dumps(metadata, indent=2))

    # CIE Task 1 output (exact schema from the brief: required models only).
    step1 = {
        "experiment_name": config.EXPERIMENT_NAME,
        "models": [
            {"name": c.name, "mae": c.metrics["mae"], "rmse": c.metrics["rmse"]} for c in required
        ],
        "best_model": lab_best.name,
        "best_metric_name": "rmse",
        "best_metric_value": lab_best.metrics["rmse"],
    }
    (results_dir / "step1_s1.json").write_text(json.dumps(step1, indent=2))

    comparison = {
        "split": {"test_size": config.TEST_SIZE, "random_state": config.RANDOM_STATE},
        "cv_folds": config.CV_FOLDS,
        "selection": {"pool": select_from, "metric": metric},
        "served_model": best.name,
        "models": [{"name": c.name, **c.metrics} for c in candidates],
    }
    (results_dir / "model_comparison.json").write_text(json.dumps(comparison, indent=2))
    log.info("served model: %s (%s=%.4f)", best.name, metric, best.metrics[metric])
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow tracking")
    parser.add_argument(
        "--select-from",
        choices=["required", "all"],
        default="required",
        help="'required' = only SVR/RandomForest (CIE rule); 'all' = include extra candidates",
    )
    parser.add_argument(
        "--metric",
        choices=["rmse", "mae", "cv_rmse_mean"],
        default="rmse",
        help="metric used to pick the served model (lower is better)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    print(
        json.dumps(
            train(use_mlflow=not args.no_mlflow, select_from=args.select_from, metric=args.metric),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
