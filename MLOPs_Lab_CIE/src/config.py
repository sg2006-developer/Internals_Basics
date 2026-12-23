"""Central configuration. Every path/setting can be overridden with an env var."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path(env: str, default: str) -> Path:
    return Path(os.getenv(env, str(PROJECT_ROOT / default)))


DATA_PATH = _path("DATA_PATH", "data/training_data.csv")
MODELS_DIR = _path("MODELS_DIR", "models")
RESULTS_DIR = _path("RESULTS_DIR", "results")

MODEL_FILE = "best_model.joblib"
METADATA_FILE = "metadata.json"

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "geosurvey-land-stability-score")
REGISTERED_MODEL_NAME = os.getenv(
    "REGISTERED_MODEL_NAME", "geosurvey-land-stability-score-predictor"
)
# Local SQLite backend + ./mlruns artifact store; point at a remote server in prod.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")

# Fixed by the CIE brief: random_state=42, test_size=0.2.
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = int(os.getenv("CV_FOLDS", "5"))

TARGET = "land_stability_score"
# Feature name -> (min, max) valid range, as given in the problem statement.
FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "slope_degrees": (5.0, 45.0),
    "rainfall_mm": (50.0, 500.0),
    "soil_depth_m": (0.5, 5.0),
    "vegetation_index": (0.1, 0.9),
}
FEATURES = list(FEATURE_RANGES)

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8888"))
# When "1", /infer and the CLI also write the CIE proof-of-execution JSON files.
RECORD_RESULTS = os.getenv("RECORD_RESULTS", "0") == "1"
