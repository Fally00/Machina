"""Read and cache artifacts/metrics/metrics.json for the dashboard and API.

Re-reads automatically when metrics.json changes on disk so retraining while
the server is running shows up without a restart.
"""
from __future__ import annotations

import json
from pathlib import Path

from config import settings as S
from src.utils import paths
from src.utils.errors import NotTrainedError

_cache: dict[str, object] = {"path": None, "mtime": None, "data": None}


def clear_cache() -> None:
    """Clear the in-process metrics cache."""
    _cache.update({"path": None, "mtime": None, "data": None})


def _model_ready(name: str, info: dict) -> bool:
    return bool(info.get("trained")) and paths.model_file(name).is_file()


def load_metrics() -> dict:
    """Return the full metrics.json payload."""
    path = paths.metrics_file()
    if not path.is_file():
        raise NotTrainedError(
            f"{paths.as_relative(path)} is missing. Run `python -m src.classification.train`."
        )

    mtime = path.stat().st_mtime
    if _cache["path"] != path or _cache["mtime"] != mtime or _cache["data"] is None:
        _cache["data"] = json.loads(Path(path).read_text(encoding="utf-8"))
        _cache["mtime"] = mtime
        _cache["path"] = path
    return _cache["data"]  # type: ignore[return-value]


def overview() -> dict:
    """Dashboard summary: label rule, dataset sizes, best model."""
    m = load_metrics()
    label_rule = m.get("label_rule", {})
    dataset = m.get("dataset", {})
    features = m.get("features", {})
    models = m.get("models", {})
    threshold = label_rule.get("threshold")
    pos_name = label_rule.get("label_names", {}).get(str(label_rule.get("positive_label", 1)))

    return {
        "dataset": dataset.get("name"),
        "generated_at": m.get("generated_at"),
        "schema_version": m.get("schema_version"),
        "label_rule": {
            "threshold": threshold,
            "positive_label": label_rule.get("positive_label"),
            "rule": f"RUL <= {threshold} -> {pos_name}",
            "label_names": label_rule.get("label_names", {}),
        },
        "window": features.get("window"),
        "decision_threshold": m.get("decision_threshold", S.DECISION_THRESHOLD),
        "engines": {
            "train": dataset.get("train_engines"),
            "validation": dataset.get("validation_engines"),
            "test": dataset.get("test_engines"),
        },
        "rows": {
            "train": dataset.get("train_rows"),
            "validation": dataset.get("validation_rows"),
            "test": dataset.get("test_rows"),
        },
        "models_total": len(models),
        "models_trained": sum(1 for name, info in models.items() if _model_ready(name, info)),
        "best_model": m.get("best_model", {}),
        "splits": list(S.EVAL_SPLITS),
        "features": {
            "n_features": features.get("n_features"),
            "kept_sensors": len(features.get("kept_sensors", [])),
            "dropped_sensors": len(features.get("constant_sensors_dropped", [])),
        },
    }


def models_payload() -> dict:
    """Model names, display labels, readiness, and AUC scores."""
    m = load_metrics()
    best_name = m.get("best_model", {}).get("name")
    items = [
        {
            "name": name,
            "display_name": info.get("display_name", name),
            "trained": _model_ready(name, info),
            "artifact": info.get("artifact"),
            "validation_auc": info.get("validation", {}).get("auc"),
            "test_auc": info.get("test", {}).get("auc"),
            "is_best": name == best_name,
        }
        for name, info in m.get("models", {}).items()
    ]
    return {
        "default": S.DEFAULT_MODEL,
        "count": len(items),
        "trained": sum(1 for item in items if item["trained"]),
        "models": items,
    }


def features_payload() -> dict:
    """Sensors and feature settings required for Mode B custom predictions."""
    m = load_metrics()
    features = m.get("features", {})
    return {
        "dataset": m.get("dataset", {}).get("name"),
        "window": features.get("window"),
        "use_rolling_features": features.get("use_rolling_features"),
        "rul_threshold": m.get("label_rule", {}).get("threshold"),
        "sensors": features.get("kept_sensors", []),
        "constant_sensors_dropped": features.get("constant_sensors_dropped", []),
        "feature_columns": features.get("feature_columns", []),
        "n_features": features.get("n_features"),
    }
