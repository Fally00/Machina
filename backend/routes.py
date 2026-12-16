"""All Machina JSON API routes in a single Flask blueprint.

Endpoints match docs/API_DOCUMENTATION.md:
  GET  /api/health
  GET  /api/overview
  GET  /api/models
  GET  /api/features
  GET  /api/metrics
  GET  /api/engines
  GET  /api/engines/<engine_id>/trajectory
  POST /api/predict/risk
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend import metrics as metrics_store
from src.classification import predict
from src.utils import validation
from src.utils.errors import ValidationError

api = Blueprint("api", __name__, url_prefix="/api")


@api.get("/health")
def health():
    return jsonify({"status": "healthy"})


@api.get("/overview")
def overview():
    return jsonify(metrics_store.overview())


@api.get("/models")
def list_models():
    return jsonify(metrics_store.models_payload())


@api.get("/features")
def features():
    return jsonify(metrics_store.features_payload())


@api.get("/metrics")
def metrics():
    return jsonify(metrics_store.load_metrics())


@api.get("/engines")
def list_engines():
    engines = predict.engines_summary()
    return jsonify({
        "count": len(engines),
        "engine_ids": [item["engine_id"] for item in engines],
        "engines": engines,
    })


@api.get("/engines/<engine_id>/trajectory")
def engine_trajectory(engine_id: str):
    eid = validation.engine_id(engine_id)
    model = validation.model_name(request.args.get("model"))
    return jsonify(predict.trajectory(model_name=model, engine_id=eid))


@api.post("/predict/risk")
def predict_risk():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValidationError("request body must be a JSON object")

    model = validation.model_name(body.get("model"))
    has_engine = body.get("engine_id") is not None
    has_cycles = body.get("cycles") is not None

    if has_engine and has_cycles:
        raise ValidationError("send either engine_id or cycles, not both")
    if not has_engine and not has_cycles:
        raise ValidationError("send engine_id (a demo engine) or cycles (your own readings)")

    if has_engine:
        eid = validation.engine_id(body.get("engine_id"))
        cutoff = validation.up_to_cycle(body.get("up_to_cycle"))
        return jsonify(predict.predict_engine(model, eid, cutoff))

    if not isinstance(body.get("cycles"), list):
        raise ValidationError("cycles must be a non-empty list of sensor readings")
    return jsonify(predict.predict_from_cycles(model, body["cycles"]))
