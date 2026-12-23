import pytest
from fastapi.testclient import TestClient

from src import api, config

VALID = {"slope_degrees": 31.9, "rainfall_mm": 315.3, "soil_depth_m": 2.4, "vegetation_index": 0.6}


@pytest.fixture
def client(isolated_dirs):
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy", "model_loaded": True}
    assert "x-request-id" in r.headers


def test_infer_matches_cie_reference(client):
    r = client.post("/infer", json=VALID)
    assert r.status_code == 200
    assert r.json()["prediction"] == pytest.approx(54.6953, abs=1e-4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("slope_degrees", 4.9),
        ("rainfall_mm", 501),
        ("soil_depth_m", 0.4),
        ("vegetation_index", 1.0),
    ],
)
def test_out_of_range_returns_422(client, field, value):
    r = client.post("/infer", json={**VALID, field: value})
    assert r.status_code == 422


def test_missing_and_extra_fields_return_422(client):
    payload = dict(VALID)
    payload.pop("rainfall_mm")
    assert client.post("/infer", json=payload).status_code == 422
    assert client.post("/infer", json={**VALID, "foo": 1}).status_code == 422


def test_batch(client):
    r = client.post("/infer/batch", json={"instances": [VALID, {**VALID, "slope_degrees": 10}]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 2
    assert body["predictions"][0] == pytest.approx(54.6953, abs=1e-4)
    assert client.post("/infer/batch", json={"instances": []}).status_code == 422


def test_model_info(client):
    r = client.get("/model")
    assert r.status_code == 200
    assert r.json()["features"] == config.FEATURES


def test_record_results_is_opt_in(client, isolated_dirs, monkeypatch):
    out = isolated_dirs["results"] / "step3_s4.json"
    out.unlink(missing_ok=True)
    client.post("/infer", json=VALID)
    assert not out.exists()
    monkeypatch.setattr(config, "RECORD_RESULTS", True)
    client.post("/infer", json=VALID)
    assert out.exists()


def test_missing_model_is_unhealthy(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    with TestClient(api.app) as c:
        assert c.get("/health").json() == {"status": "unhealthy", "model_loaded": False}
        assert c.post("/infer", json=VALID).status_code == 503
