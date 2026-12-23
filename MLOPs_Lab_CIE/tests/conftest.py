import pytest

from src import config
from src.train import train


@pytest.fixture(scope="session")
def trained_dirs(tmp_path_factory):
    """Train once (no MLflow) into temp dirs so tests never touch committed artefacts."""
    root = tmp_path_factory.mktemp("artefacts")
    models, results = root / "models", root / "results"
    comparison = train(use_mlflow=False, models_dir=models, results_dir=results)
    return {"models": models, "results": results, "comparison": comparison}


@pytest.fixture
def isolated_dirs(trained_dirs, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", trained_dirs["models"])
    monkeypatch.setattr(config, "RESULTS_DIR", trained_dirs["results"])
    return trained_dirs
