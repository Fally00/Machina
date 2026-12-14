"""The shape of a request body, checked before any model is touched."""
from __future__ import annotations

from src.utils import validation
from src.utils.errors import ValidationError


def predict_risk_request(body) -> dict:
    """Normalise POST /api/predict/risk.

    Either an engine from the test set (`engine_id`, optional `up_to_cycle`) or
    the caller's own readings (`cycles`), never both. `model` defaults to
    settings.DEFAULT_MODEL. Sensor values inside `cycles` are checked later,
    against the sensor list the models were actually trained on.
    """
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
        return {
            "model": model,
            "engine_id": validation.engine_id(body.get("engine_id")),
            "up_to_cycle": validation.up_to_cycle(body.get("up_to_cycle")),
            "cycles": None,
        }

    if not isinstance(body.get("cycles"), list):
        raise ValidationError("cycles must be a non-empty list of sensor readings")
    return {"model": model, "engine_id": None, "up_to_cycle": None, "cycles": body["cycles"]}
