import json

import pandas as pd
import pytest

from src import config
from src.train import REQUIRED, load_data, train


def test_load_data_has_expected_shape():
    X, y = load_data()
    assert list(X.columns) == config.FEATURES
    assert len(X) == len(y) == 25


def test_load_data_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"slope_degrees": [1.0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_data(bad)


def test_step1_matches_cie_schema(trained_dirs):
    step1 = json.loads((trained_dirs["results"] / "step1_s1.json").read_text())
    assert set(step1) == {
        "experiment_name",
        "models",
        "best_model",
        "best_metric_name",
        "best_metric_value",
    }
    assert [m["name"] for m in step1["models"]] == list(REQUIRED)
    best = min(step1["models"], key=lambda m: m["rmse"])
    assert step1["best_model"] == best["name"]
    assert step1["best_metric_value"] == best["rmse"]


def test_training_is_reproducible(trained_dirs):
    # random_state=42 everywhere -> same numbers as the original CIE submission.
    rf = next(m for m in trained_dirs["comparison"]["models"] if m["name"] == "RandomForest")
    assert rf["rmse"] == pytest.approx(14.0344, abs=1e-4)


def test_artefacts_written(trained_dirs):
    meta = json.loads((trained_dirs["models"] / config.METADATA_FILE).read_text())
    assert meta["features"] == config.FEATURES
    assert meta["model_name"] in REQUIRED
    assert (trained_dirs["models"] / config.MODEL_FILE).exists()


def test_select_from_all_can_pick_extra_candidate(tmp_path):
    comparison = train(
        use_mlflow=False,
        select_from="all",
        metric="cv_rmse_mean",
        models_dir=tmp_path / "m",
        results_dir=tmp_path / "r",
    )
    best = min(comparison["models"], key=lambda m: m["cv_rmse_mean"])
    assert comparison["served_model"] == best["name"]
    # step1 still follows the CIE rule regardless of the served model.
    step1 = json.loads((tmp_path / "r" / "step1_s1.json").read_text())
    assert step1["best_model"] in REQUIRED
