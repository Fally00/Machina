"""Model registry collecting every classifier's `build_model()` Pipeline.

Every model is a scikit-learn Pipeline so its scaler is fitted on training
engines only and reused identically at inference time.
"""
from __future__ import annotations

from collections.abc import Callable

from sklearn.pipeline import Pipeline

from config import settings as S
from src.classification.models import (
    gradient_boosting,
    logistic_regression,
    random_forest,
)

MODEL_BUILDERS: dict[str, Callable[..., Pipeline]] = {
    "logistic_regression": logistic_regression.build_model,
    "random_forest": random_forest.build_model,
    "gradient_boosting": gradient_boosting.build_model,
}


def get_model(name: str, **kwargs) -> Pipeline:
    """Build a fresh, unfitted Pipeline for `name`."""
    if name not in MODEL_BUILDERS:
        allowed = ", ".join(S.MODEL_NAMES)
        raise ValueError(f"Unknown model {name!r}; choose one of: {allowed}")
    return MODEL_BUILDERS[name](**kwargs)


def get_models() -> dict[str, Pipeline]:
    """Return a dict of all configured unfitted Pipelines in UI display order."""
    return {name: get_model(name) for name in S.MODEL_NAMES}


__all__ = ["MODEL_BUILDERS", "get_model", "get_models"]
