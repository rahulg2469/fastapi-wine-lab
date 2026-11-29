"""API tests. Run from the project root: python -m pytest -v"""
import pytest
from fastapi.testclient import TestClient

from src import main
from src.data import load_data
from src.main import EXAMPLE, FEATURE_FIELDS, app


@pytest.fixture(scope="module")
def client():
    # Using the context manager runs the lifespan, so the model gets loaded.
    with TestClient(app) as c:
        yield c


def sample(**overrides):
    return {**EXAMPLE, **overrides}


# ---------- Health / root ----------
def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["docs"] == "/docs"


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_health_and_predict_503_when_model_missing(client, monkeypatch):
    monkeypatch.setattr(main.wine_model, "pipeline", None)
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=sample()).status_code == 503


# ---------- Predict: valid ----------
def test_predict_example_is_class_0(client):
    r = client.post("/predict", json=sample())
    assert r.status_code == 200
    body = r.json()
    assert body["class_name"] == "class_0"
    assert body["warnings"] == []
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3


@pytest.mark.parametrize("label", [0, 1, 2])
def test_predict_one_real_sample_per_class(client, label):
    X, y, _, class_names = load_data()
    row = X[list(y).index(label)]
    payload = dict(zip(FEATURE_FIELDS, row.tolist()))
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert r.json()["class_name"] == class_names[label]


# ---------- Predict: validation ----------
def test_missing_field_422(client):
    payload = sample()
    payload.pop("proline")
    assert client.post("/predict", json=payload).status_code == 422


def test_extra_field_422(client):
    assert client.post("/predict", json=sample(price=20)).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("alcohol", -1), ("alcohol", 0), ("hue", 3.5), ("proline", 5000), ("ash", "abc"),
])
def test_invalid_values_422(client, field, value):
    assert client.post("/predict", json=sample(**{field: value})).status_code == 422


def test_boundary_values(client):
    # le=20 means exactly 20 is allowed, anything above is not.
    assert client.post("/predict", json=sample(alcohol=20)).status_code == 200
    assert client.post("/predict", json=sample(alcohol=20.01)).status_code == 422


def test_out_of_training_range_warning(client):
    r = client.post("/predict", json=sample(proline=2500))
    assert r.status_code == 200
    assert any("proline" in w for w in r.json()["warnings"])


# ---------- Batch ----------
def test_batch(client):
    r = client.post("/predict/batch", json={"samples": [sample(), sample(proline=2500)]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert body["predictions"][1]["warnings"]


def test_batch_empty_422(client):
    assert client.post("/predict/batch", json={"samples": []}).status_code == 422


def test_batch_too_large_422(client):
    assert client.post("/predict/batch", json={"samples": [sample()] * 101}).status_code == 422


# ---------- Model info / quality ----------
def test_model_info(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["features"] == FEATURE_FIELDS
    assert len(body["classes"]) == 3
    assert len(body["top_features"]) == 5


def test_model_meets_accuracy_threshold(client):
    info = client.get("/model/info").json()
    assert info["cv_accuracy_mean"] >= 0.90
    assert info["test_accuracy"] >= 0.90


# ---------- Middleware ----------
def test_process_time_header(client):
    r = client.get("/health")
    assert r.headers["x-process-time"].endswith("ms")
