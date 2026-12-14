"""Whether a model can actually be used right now.

A name in metrics.json is not enough: the .joblib and the feature config have to
be on disk too, otherwise /api/predict/risk would fail later with a confusing
error instead of a clear 404.
"""
from __future__ import annotations

from config import settings as S
from src.classification import predict
from src.utils import paths
from src.utils.errors import NotTrainedError


def is_available(model_name: str) -> bool:
    """True when the saved pipeline for `model_name` exists on disk."""
    return paths.model_file(model_name).is_file()


def available_models() -> dict[str, bool]:
    return {name: is_available(name) for name in S.MODEL_NAMES}


def require_trained(model_name: str | None = None) -> None:
    """Raise NotTrainedError unless the feature config and the model(s) are on disk."""
    predict.load_feature_config()
    for name in (S.MODEL_NAMES if model_name is None else (model_name,)):
        if not is_available(name):
            raise NotTrainedError(
                f"model {name!r} is not trained yet. Run `python -m src.classification.train`."
            )
