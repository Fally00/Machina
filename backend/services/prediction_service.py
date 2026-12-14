"""Prediction work the routes ask for.

The maths lives in src/classification/predict.py; this layer only decides which
of its two entry points a request means, and keeps the routes thin.
"""
from __future__ import annotations

from src.classification import predict
from src.utils import validation


def predict_risk(model: str, engine_id: int | None = None, up_to_cycle: int | None = None,
                 cycles: list[dict] | None = None) -> dict:
    """Mode A: a demo engine. Mode B: the caller's own readings."""
    if engine_id is not None:
        return predict.predict_engine(model, engine_id, up_to_cycle)
    if cycles is None:
        raise validation.ValidationError("send either engine_id or cycles")
    return predict.predict_from_cycles(model, cycles)


def trajectory(model: str, engine_id: int) -> dict:
    return predict.trajectory(model, engine_id)


def engine_ids() -> list[int]:
    return predict.engine_ids()
