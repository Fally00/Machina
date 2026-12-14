"""Read artifacts/metrics/metrics.json, the one file everything reports from.

The file is written by src/classification/train.py; its schema is documented at
the top of that module. It is cached per process and re-read when the file
changes on disk, so retraining while the app is running shows up immediately.
"""
from __future__ import annotations

import json
from pathlib import Path

from config import settings as S
from src.utils import paths
from src.utils.errors import NotTrainedError

_cache: dict[str, object] = {"mtime": None, "metrics": None}


def load_metrics() -> dict:
    """The whole metrics.json."""
    path = paths.metrics_file()
    if not path.is_file():
        raise NotTrainedError(
            f"{paths.as_relative(path)} is missing. Run `python -m src.classification.train`."
        )

    mtime = path.stat().st_mtime
    if _cache["mtime"] != mtime or _cache["metrics"] is None:
        _cache["metrics"] = json.loads(Path(path).read_text(encoding="utf-8"))
        _cache["mtime"] = mtime
    return _cache["metrics"]  # type: ignore[return-value]


def overview() -> dict:
    """The dashboard summary: label rule, dataset sizes, best model."""
    metrics = load_metrics()
    label_rule = metrics.get("label_rule", {})
    dataset = metrics.get("dataset", {})
    features = metrics.get("features", {})
    models = metrics.get("models", {})
    threshold = label_rule.get("threshold")
    positive_name = label_rule.get("label_names", {}).get(str(label_rule.get("positive_label", 1)))

    return {
        "dataset": dataset.get("name"),
        "generated_at": metrics.get("generated_at"),
        "schema_version": metrics.get("schema_version"),
        "label_rule": {
            "threshold": threshold,
            "positive_label": label_rule.get("positive_label"),
            "rule": f"RUL <= {threshold} -> {positive_name}",
            "label_names": label_rule.get("label_names", {}),
        },
        "window": features.get("window"),
        "decision_threshold": metrics.get("decision_threshold", S.DECISION_THRESHOLD),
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
        "models_trained": sum(1 for model in models.values() if model.get("trained")),
        "best_model": metrics.get("best_model", {}),
        "splits": list(S.EVAL_SPLITS),
        "features": {
            "n_features": features.get("n_features"),
            "kept_sensors": len(features.get("kept_sensors", [])),
            "dropped_sensors": len(features.get("constant_sensors_dropped", [])),
        },
    }


def models_payload() -> dict:
    """Model names, display labels, and what they scored."""
    metrics = load_metrics()
    models = metrics.get("models", {})
    items = [
        {
            "name": name,
            "display_name": model.get("display_name", name),
            "trained": bool(model.get("trained")),
            "artifact": model.get("artifact"),
            "validation_auc": model.get("validation", {}).get("auc"),
            "test_auc": model.get("test", {}).get("auc"),
            "is_best": name == metrics.get("best_model", {}).get("name"),
        }
        for name, model in models.items()
    ]
    return {
        "default": S.DEFAULT_MODEL,
        "count": len(items),
        "trained": sum(1 for item in items if item["trained"]),
        "models": items,
    }


def features_payload() -> dict:
    """The sensors and settings a caller needs to send their own readings."""
    metrics = load_metrics()
    features = metrics.get("features", {})
    label_rule = metrics.get("label_rule", {})
    return {
        "dataset": metrics.get("dataset", {}).get("name"),
        "window": features.get("window"),
        "use_rolling_features": features.get("use_rolling_features"),
        "rul_threshold": label_rule.get("threshold"),
        "sensors": features.get("kept_sensors", []),
        "constant_sensors_dropped": features.get("constant_sensors_dropped", []),
        "feature_columns": features.get("feature_columns", []),
        "n_features": features.get("n_features"),
    }
