"""Load the trained model once and run predictions (shared by API and CLI)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src import config


class ModelNotFoundError(RuntimeError):
    pass


class Predictor:
    def __init__(self, models_dir: Path | None = None):
        # Resolve at call time so env/config overrides (and tests) take effect.
        models_dir = models_dir or config.MODELS_DIR
        model_path = models_dir / config.MODEL_FILE
        meta_path = models_dir / config.METADATA_FILE
        if not model_path.exists():
            raise ModelNotFoundError(f"no model at {model_path}; run `python -m src.train` first")
        self.model = joblib.load(model_path)
        self.metadata: dict = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.features: list[str] = self.metadata.get("features", config.FEATURES)

    @property
    def name(self) -> str:
        return self.metadata.get("model_name", "unknown")

    def predict(self, rows: list[dict[str, float]]) -> list[float]:
        # A DataFrame with named columns keeps feature order explicit and
        # matches what the model saw at fit time (no sklearn feature-name warning).
        frame = pd.DataFrame(rows, columns=self.features)
        return [round(float(p), 4) for p in self.model.predict(frame)]

    def predict_one(self, row: dict[str, float]) -> float:
        return self.predict([row])[0]
