"""Model comparison table and best-model choice (Jomana)."""
import json

import pandas as pd

from config import settings as S

METRIC_KEYS = ("auc", "precision", "recall", "f1")


def load_metrics(path=None):
    with open(path or S.METRICS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _models_dict(metrics):
    """Accept either the full metrics.json payload or a flat {model_name: ...} dict."""
    if isinstance(metrics, dict) and isinstance(metrics.get("models"), dict):
        return metrics["models"]
    return metrics


def _split_metrics(model_metrics, split):
    """Metrics of one split; accepts {split: {...}} or a flat dict for 'validation'."""
    if split in model_metrics and isinstance(model_metrics[split], dict):
        return model_metrics[split]
    if split == "validation" and "auc" in model_metrics:
        return model_metrics
    return None


def comparison_table(metrics):
    """One row per model, columns = metric per split (validation, test, ...)."""
    model_entries = _models_dict(metrics)
    rows = []
    for name in S.MODEL_NAMES:
        if name not in model_entries:
            continue
        row = {"model": S.MODEL_DISPLAY_NAMES[name]}
        for split in S.EVAL_SPLITS:
            m = _split_metrics(model_entries[name], split)
            if not m:
                continue
            for key in METRIC_KEYS:
                if key in m:
                    row[f"{split}_{key}"] = m[key]
        rows.append(row)
    return pd.DataFrame(rows)


def best_model(metrics):
    """Name of the model with the highest VALIDATION AUC (never test)."""
    model_entries = _models_dict(metrics)
    scores = {}
    for name in S.MODEL_NAMES:
        if name not in model_entries:
            continue
        m = _split_metrics(model_entries[name], "validation")
        if m and "auc" in m:
            scores[name] = m["auc"]
    if not scores:
        raise ValueError("No model has a validation AUC in metrics.")
    return max(scores, key=scores.get)
