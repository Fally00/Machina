"""End-to-end training and evaluation pipeline for Machina.

Reads raw NASA C-MAPSS FD001 data, splits by engine (80/20), detects constant
sensors on training engines only, builds rolling features, trains all three
classifiers, evaluates on validation / test / test_last_cycle plus grouped CV,
runs the RUL threshold sensitivity sweep, and writes:
  - artifacts/models/classification/<model>.joblib
  - artifacts/preprocessors/feature_config.json
  - artifacts/metrics/metrics.json

metrics.json schema (v1):
  schema_version, generated_at, decision_threshold,
  label_rule: {threshold, positive_label, label_names},
  dataset: {name, train_engines, validation_engines, test_engines,
            train_rows, validation_rows, test_rows},
  features: {window, use_rolling_features, kept_sensors,
             constant_sensors_dropped, feature_columns, n_features},
  best_model: {name, display_name, selection_metric, validation_auc, test_auc},
  models: {<name>: {display_name, trained, artifact, validation, test,
                    test_last_cycle, cv, feature_importance}},
  threshold_sensitivity: {"20"|"30"|"50": {rul_threshold, validation, test}}
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from config import settings as S
from src.classification.evaluate import evaluate_model, grouped_cv_auc
from src.classification.label_generator import (
    add_test_labels,
    add_train_labels,
    rul_to_label,
)
from src.classification.models import get_model
from src.classification.models.random_forest import describe_feature
from src.data.feature_engineering import build_features, feature_columns
from src.data.loader import load_raw
from src.data.preprocessing import select_active_sensors, split_train_validation
from src.evaluation.comparison import best_model
from src.utils import paths

SCHEMA_VERSION = 1


def _xy(df: pd.DataFrame, cols: list[str], rul_threshold: int) -> tuple[pd.DataFrame, np.ndarray]:
    y = rul_to_label(df[S.RUL_COLUMN], threshold=rul_threshold).astype(int).to_numpy()
    return df[cols], y


def _last_cycle(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby(S.ENGINE_COLUMN)[S.CYCLE_COLUMN].idxmax()
    return df.loc[idx].sort_values(S.ENGINE_COLUMN).reset_index(drop=True)


def _slim(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "roc"}


def _feature_importance(model, X_val: pd.DataFrame, y_val: np.ndarray, cols: list[str]) -> list[dict]:
    clf = model.steps[-1][1]

    if hasattr(clf, "feature_importances_"):
        values = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        values = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        n = min(2000, len(X_val))
        rng = np.random.RandomState(S.RANDOM_STATE)
        sample = rng.choice(len(X_val), n, replace=False)
        values = permutation_importance(
            model,
            X_val.iloc[sample],
            y_val[sample],
            scoring="roc_auc",
            n_repeats=3,
            random_state=S.RANDOM_STATE,
        ).importances_mean

    pairs = sorted(zip(cols, values), key=lambda pair: pair[1], reverse=True)
    return [
        {
            "feature": feature,
            "importance": float(score),
            "description": describe_feature(feature),
        }
        for feature, score in pairs[:15]
    ]


def train_all() -> dict:
    """Run the full training pipeline, write artifacts, and return the metrics dict."""
    paths.ensure_artifact_dirs()

    train_raw, test_raw, test_rul_series = load_raw()
    train_labeled = add_train_labels(train_raw, threshold=S.RUL_THRESHOLD)
    test_labeled = add_test_labels(test_raw, test_rul_series, threshold=S.RUL_THRESHOLD)

    train_df, val_df = split_train_validation(
        train_labeled,
        val_size=S.VALIDATION_SIZE,
        random_state=S.RANDOM_STATE,
    )

    # Decide constant sensors on training engines ONLY (zero leakage).
    kept_sensors, dropped_sensors = select_active_sensors(train_df, S.SENSOR_COLUMNS)
    cols = feature_columns(kept_sensors, use_rolling=S.USE_ROLLING_FEATURES)

    train_f = build_features(train_df, kept_sensors, S.WINDOW, S.USE_ROLLING_FEATURES)
    val_f = build_features(val_df, kept_sensors, S.WINDOW, S.USE_ROLLING_FEATURES)
    test_f = build_features(test_labeled, kept_sensors, S.WINDOW, S.USE_ROLLING_FEATURES)
    test_last = _last_cycle(test_f)

    X_tr, y_tr = _xy(train_f, cols, S.RUL_THRESHOLD)
    X_va, y_va = _xy(val_f, cols, S.RUL_THRESHOLD)
    X_te, y_te = _xy(test_f, cols, S.RUL_THRESHOLD)
    X_tl, y_tl = _xy(test_last, cols, S.RUL_THRESHOLD)
    groups = train_f[S.GROUP_COLUMN].to_numpy()

    model_results: dict[str, dict] = {}
    for name in S.MODEL_NAMES:
        print(f"training {name} ...")
        model = get_model(name).fit(X_tr, y_tr)
        model_path = paths.model_file(name)
        joblib.dump(model, model_path)

        val_metrics = evaluate_model(model, X_va, y_va, threshold=S.DECISION_THRESHOLD)
        test_metrics = evaluate_model(model, X_te, y_te, threshold=S.DECISION_THRESHOLD)
        test_last_metrics = evaluate_model(model, X_tl, y_tl, threshold=S.DECISION_THRESHOLD)
        cv_metrics = grouped_cv_auc(get_model(name), X_tr, y_tr, groups, n_splits=S.CV_FOLDS)

        model_results[name] = {
            "display_name": S.MODEL_DISPLAY_NAMES[name],
            "trained": True,
            "artifact": paths.as_relative(model_path),
            "validation": val_metrics,
            "test": test_metrics,
            "test_last_cycle": test_last_metrics,
            "cv": cv_metrics,
            "feature_importance": _feature_importance(model, X_va, y_va, cols),
        }

    # Select best model on validation AUC only (never test).
    best_name = best_model(model_results)

    # Label-rule sensitivity experiment across RUL <= 20 / 30 / 50 using the best model.
    sensitivity: dict[str, dict] = {}
    for thr in S.RUL_THRESHOLD_SENSITIVITY:
        Xa, ya = _xy(train_f, cols, thr)
        Xv, yv = _xy(val_f, cols, thr)
        Xt, yt = _xy(test_f, cols, thr)
        fitted = get_model(best_name).fit(Xa, ya)
        sensitivity[str(thr)] = {
            "rul_threshold": int(thr),
            "validation": _slim(evaluate_model(fitted, Xv, yv, threshold=S.DECISION_THRESHOLD)),
            "test": _slim(evaluate_model(fitted, Xt, yt, threshold=S.DECISION_THRESHOLD)),
        }

    metrics = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision_threshold": float(S.DECISION_THRESHOLD),
        "label_rule": {
            "threshold": int(S.RUL_THRESHOLD),
            "positive_label": int(S.LABEL_POSITIVE),
            "label_names": {str(k): v for k, v in S.LABEL_NAMES.items()},
        },
        "dataset": {
            "name": S.DATASET,
            "train_engines": int(train_df[S.ENGINE_COLUMN].nunique()),
            "validation_engines": int(val_df[S.ENGINE_COLUMN].nunique()),
            "test_engines": int(test_labeled[S.ENGINE_COLUMN].nunique()),
            "train_rows": int(len(train_f)),
            "validation_rows": int(len(val_f)),
            "test_rows": int(len(test_f)),
        },
        "features": {
            "window": int(S.WINDOW),
            "use_rolling_features": bool(S.USE_ROLLING_FEATURES),
            "kept_sensors": kept_sensors,
            "constant_sensors_dropped": dropped_sensors,
            "feature_columns": cols,
            "n_features": len(cols),
        },
        "best_model": {
            "name": best_name,
            "display_name": S.MODEL_DISPLAY_NAMES[best_name],
            "selection_metric": "validation.auc",
            "validation_auc": model_results[best_name]["validation"]["auc"],
            "test_auc": model_results[best_name]["test"]["auc"],
        },
        "models": model_results,
        "threshold_sensitivity": sensitivity,
    }

    paths.metrics_file().write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    feature_config = {
        "dataset": S.DATASET,
        "sensors": kept_sensors,
        "constant_sensors_dropped": dropped_sensors,
        "window": int(S.WINDOW),
        "use_rolling_features": bool(S.USE_ROLLING_FEATURES),
        "columns": cols,
        "rul_threshold": int(S.RUL_THRESHOLD),
        "decision_threshold": float(S.DECISION_THRESHOLD),
    }
    paths.feature_config_file().write_text(
        json.dumps(feature_config, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(
        f"done. best model on validation: {best_name} "
        f"(val AUC={model_results[best_name]['validation']['auc']:.4f}, "
        f"test AUC={model_results[best_name]['test']['auc']:.4f})"
    )
    return metrics


def main() -> None:
    train_all()


if __name__ == "__main__":
    main()
