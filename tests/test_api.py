"""Flask API and static frontend tests matching docs/API_DOCUMENTATION.md."""
from __future__ import annotations

import json

import pytest

from backend import metrics as metrics_store
from backend.app import create_app
from config import settings as S
from src.classification import predict


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json() == {"status": "healthy"}


def test_static_frontend_routes(client):
    for route in ("/", "/index.html", "/predict.html", "/compare.html", "/style.css", "/api.js", "/charts.js", "/app.js"):
        res = client.get(route)
        assert res.status_code == 200, f"failed serving {route}"

    # Unknown route returns JSON 404
    missing = client.get("/api/does-not-exist")
    assert missing.status_code == 404
    assert "error" in missing.get_json()


def test_overview_models_features_metrics_endpoints(client):
    overview = client.get("/api/overview")
    assert overview.status_code == 200
    ov = overview.get_json()
    assert ov["dataset"] == S.DATASET
    assert ov["label_rule"]["threshold"] == S.RUL_THRESHOLD
    assert ov["models_trained"] == len(S.MODEL_NAMES)
    assert ov["best_model"]["name"] in S.MODEL_NAMES

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    mdata = models_res.get_json()
    assert mdata["default"] == S.DEFAULT_MODEL
    assert mdata["trained"] == len(S.MODEL_NAMES)

    feat_res = client.get("/api/features")
    assert feat_res.status_code == 200
    fdata = feat_res.get_json()
    assert fdata["window"] == S.WINDOW
    assert fdata["rul_threshold"] == S.RUL_THRESHOLD
    assert len(fdata["sensors"]) > 0

    metrics_res = client.get("/api/metrics")
    assert metrics_res.status_code == 200
    raw_text = metrics_res.get_data(as_text=True)

    # Strict browser-compatible JSON check: Infinity and NaN must never appear
    def _reject_non_finite(token: str):
        raise AssertionError(f"Non-standard JSON token found in /api/metrics: {token}")

    met = json.loads(raw_text, parse_constant=_reject_non_finite)
    for name in S.MODEL_NAMES:
        assert name in met["models"]
        for split in S.EVAL_SPLITS:
            assert "auc" in met["models"][name][split]
            assert "roc" in met["models"][name][split]


def test_engines_and_trajectory_endpoints(client):
    res = client.get("/api/engines")
    assert res.status_code == 200
    data = res.get_json()
    assert data["count"] == 100
    assert 12 in data["engine_ids"]

    traj = client.get("/api/engines/31/trajectory?model=random_forest")
    assert traj.status_code == 200
    tdata = traj.get_json()
    assert tdata["engine_id"] == 31
    assert tdata["model"] == "random_forest"
    assert len(tdata["cycles"]) == tdata["total_cycles"] == len(tdata["probabilities"])
    assert 0.0 <= tdata["cycle_agreement"] <= 1.0
    assert tdata["danger_start_cycle"] is not None

    # Unknown engine -> 404
    bad_engine = client.get("/api/engines/9999/trajectory")
    assert bad_engine.status_code == 404
    assert "error" in bad_engine.get_json()

    # Unknown model -> 400
    bad_model = client.get("/api/engines/12/trajectory?model=xgboost")
    assert bad_model.status_code == 400
    assert "error" in bad_model.get_json()


def test_predict_risk_mode_a_and_mode_b(client):
    # Mode A: demo test engine with default model and up_to_cycle
    res_a = client.post("/api/predict/risk", json={"engine_id": 12, "up_to_cycle": 120})
    assert res_a.status_code == 200
    body_a = res_a.get_json()
    assert body_a["model"] == S.DEFAULT_MODEL
    assert body_a["engine_id"] == 12
    assert body_a["cycle"] == 120
    assert body_a["cycles_used"] == 120
    assert 0.0 <= body_a["probability"] <= 1.0
    assert 0.5 <= body_a["confidence"] <= 1.0
    assert body_a["risk_label"] in S.LABEL_NAMES.values()
    assert body_a["true_label"] in S.LABEL_NAMES.values()
    assert isinstance(body_a["true_rul"], int)

    # Mode B: caller's own sensor readings
    sensors = client.get("/api/features").get_json()["sensors"]
    row1 = {"cycle": 10, **{s: 100.0 for s in sensors}}
    row2 = {"cycle": 11, **{s: 101.0 for s in sensors}}
    res_b = client.post(
        "/api/predict/risk",
        json={"model": "gradient_boosting", "cycles": [row1, row2]},
    )
    assert res_b.status_code == 200
    body_b = res_b.get_json()
    assert body_b["model"] == "gradient_boosting"
    assert body_b["cycles_used"] == 2
    assert "engine_id" not in body_b
    assert "true_rul" not in body_b


def test_predict_risk_validation_and_error_codes(client, monkeypatch, tmp_path):
    # 400: empty / non-object body
    assert client.post("/api/predict/risk", json={}).status_code == 400
    assert client.post("/api/predict/risk", data="not json", content_type="application/json").status_code == 400

    # 400: both engine_id and cycles
    assert client.post("/api/predict/risk", json={"engine_id": 1, "cycles": []}).status_code == 400

    # 400: unknown model
    assert client.post("/api/predict/risk", json={"model": "svm", "engine_id": 1}).status_code == 400

    # 400: up_to_cycle exceeds engine max cycle
    assert client.post("/api/predict/risk", json={"engine_id": 1, "up_to_cycle": 99999}).status_code == 400

    # 400: missing sensors / non-numeric sensor / non-increasing cycle in Mode B
    assert client.post("/api/predict/risk", json={"cycles": [{"cycle": 1}]}).status_code == 400
    sensors = client.get("/api/features").get_json()["sensors"]
    bad_val = {"cycle": 1, **{s: 1.0 for s in sensors}}
    bad_val[sensors[0]] = "nan_text"
    assert client.post("/api/predict/risk", json={"cycles": [bad_val]}).status_code == 400

    good_row = {"cycle": 5, **{s: 1.0 for s in sensors}}
    assert client.post("/api/predict/risk", json={"cycles": [good_row, good_row]}).status_code == 400

    # 404: unknown engine
    assert client.post("/api/predict/risk", json={"engine_id": 9999}).status_code == 404

    # 503: missing dataset files via MACHINA_DATA_DIR override
    monkeypatch.setenv("MACHINA_DATA_DIR", str(tmp_path))
    predict.clear_caches()
    res_503 = client.get("/api/engines")
    assert res_503.status_code == 503
    assert "error" in res_503.get_json()
    predict.clear_caches()

    # 404: missing metrics.json (not trained yet)
    monkeypatch.setattr(S, "METRICS_FILE", tmp_path / "missing_metrics.json")
    metrics_store.clear_cache()
    res_404 = client.get("/api/metrics")
    assert res_404.status_code == 404
    assert "error" in res_404.get_json()
    metrics_store.clear_cache()
