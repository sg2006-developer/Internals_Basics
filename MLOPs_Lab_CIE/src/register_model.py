"""Register the served model's MLflow run in the Model Registry (CIE Task 4).

Run after `python -m src.train` (with MLflow enabled):
    python -m src.register_model [--alias champion]
"""

from __future__ import annotations

import argparse
import json

import mlflow
from mlflow import MlflowClient

from src import config


def register(alias: str | None = "champion") -> dict:
    metadata = json.loads((config.MODELS_DIR / config.METADATA_FILE).read_text())
    run_id = metadata.get("run_id")
    if not run_id:
        raise SystemExit("models/metadata.json has no run_id; retrain without --no-mlflow")

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    registered = mlflow.register_model(f"runs:/{run_id}/model", config.REGISTERED_MODEL_NAME)
    if alias:
        # Aliases replace the deprecated Staging/Production stages in MLflow 2.9+.
        MlflowClient().set_registered_model_alias(
            config.REGISTERED_MODEL_NAME, alias, registered.version
        )

    selection_metric = metadata.get("selection", {}).get("metric", "rmse")
    result = {
        "registered_model_name": config.REGISTERED_MODEL_NAME,
        "version": int(registered.version),
        "run_id": run_id,
        "source_metric": selection_metric,
        "source_metric_value": metadata["metrics"][selection_metric],
    }
    if alias:
        result["alias"] = alias
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "step4_s6.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--alias", default="champion", help="registry alias ('' to skip)")
    args = parser.parse_args()
    print(json.dumps(register(alias=args.alias or None), indent=2))


if __name__ == "__main__":
    main()
