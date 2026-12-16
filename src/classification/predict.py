"""Inference helpers for trained classification models.

Supports:
  - Mode A (`predict_engine`): score a test engine from FD001, optionally up to
    an earlier cycle, returning the prediction plus true RUL/label.
  - Mode B (`predict_from_cycles`): score caller-supplied sensor histories
    ordered oldest to newest.
  - `trajectory`: score every cycle of one test engine, including ground-truth
    danger-zone timing and cycle-level agreement stats for clear visualization.

Uses the exact same `build_features()` and `feature_config.json` produced by
`train.py`, and caches models, config, and test data by file mtime.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import settings as S
from src.classification.label_generator import add_test_labels
from src.data.feature_engineering import build_features
from src.data.loader import load_rul, load_test
from src.utils import paths, validation
from src.utils.errors import NotTrainedError, UnknownEngineError, ValidationError

_config_cache: dict[str, object] = {"mtime": None, "path": None, "data": None}
_model_cache: dict[str, tuple[float, object]] = {}
_test_cache: dict[str, object] = {"key": None, "df": None}


def clear_caches() -> None:
    """Clear in-process caches (helpful in tests)."""
    _config_cache.update({"mtime": None, "path": None, "data": None})
    _model_cache.clear()
    _test_cache.update({"key": None, "df": None})


def load_feature_config() -> dict:
    """Load artifacts/preprocessors/feature_config.json (cached by mtime)."""
    path = paths.feature_config_file()
    if not path.is_file():
        raise NotTrainedError(
            f"{paths.as_relative(path)} is missing. Run `python -m src.classification.train`."
        )
    mtime = path.stat().st_mtime
    if _config_cache["path"] != path or _config_cache["mtime"] != mtime or _config_cache["data"] is None:
        _config_cache["data"] = json.loads(Path(path).read_text(encoding="utf-8"))
        _config_cache["mtime"] = mtime
        _config_cache["path"] = path
    return _config_cache["data"]  # type: ignore[return-value]


def load_model(model_name: str):
    """Load a trained scikit-learn Pipeline from disk (cached by mtime)."""
    name = validation.model_name(model_name)
    path = paths.model_file(name)
    if not path.is_file():
        raise NotTrainedError(
            f"model {name!r} is not trained yet. Run `python -m src.classification.train`."
        )
    mtime = path.stat().st_mtime
    cached = _model_cache.get(name)
    if cached is None or cached[0] != mtime:
        _model_cache[name] = (mtime, joblib.load(path))
    return _model_cache[name][1]


def _load_test_data(rul_threshold: int = S.RUL_THRESHOLD) -> pd.DataFrame:
    """Load test_FD001 + RUL_FD001 and attach ground-truth RUL/labels (cached)."""
    raw_directory = paths.raw_dir()
    test_path = paths.test_file(raw_directory)
    rul_path = paths.rul_file(raw_directory)
    key = (
        str(raw_directory),
        int(rul_threshold),
        test_path.stat().st_mtime if test_path.is_file() else None,
        rul_path.stat().st_mtime if rul_path.is_file() else None,
    )
    if _test_cache["key"] != key or _test_cache["df"] is None:
        test_df = load_test(raw_dir=raw_directory)
        rul_df = load_rul(raw_dir=raw_directory)
        _test_cache["df"] = add_test_labels(
            test_df,
            rul_df[S.RUL_COLUMN],
            threshold=rul_threshold,
        )
        _test_cache["key"] = key
    return _test_cache["df"]  # type: ignore[return-value]


def _positive_proba(model, X: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(getattr(model, "classes_", [S.LABEL_NEGATIVE, S.LABEL_POSITIVE]))
    idx = np.where(classes == S.LABEL_POSITIVE)[0]
    if len(idx) != 1:
        raise ValueError(f"Model must expose positive class {S.LABEL_POSITIVE}.")
    probs = np.asarray(model.predict_proba(X), dtype=float)
    return probs[:, idx[0]]


def _verdict(probability: float, decision_threshold: float) -> tuple[str, float]:
    is_risk = probability >= decision_threshold
    label = S.LABEL_NAMES[S.LABEL_POSITIVE if is_risk else S.LABEL_NEGATIVE]
    confidence = probability if is_risk else (1.0 - probability)
    return label, float(confidence)


def engine_ids() -> list[int]:
    """Sorted list of test engine IDs available in the dataset."""
    df = _load_test_data()
    return sorted(int(eid) for eid in df[S.ENGINE_COLUMN].unique())


def engines_summary() -> list[dict[str, int | str]]:
    """Per-engine summary (engine_id, total_cycles, final_rul, final_label)."""
    df = _load_test_data()
    last_rows = df.loc[df.groupby(S.ENGINE_COLUMN)[S.CYCLE_COLUMN].idxmax()].sort_values(S.ENGINE_COLUMN)
    return [
        {
            "engine_id": int(row[S.ENGINE_COLUMN]),
            "total_cycles": int(row[S.CYCLE_COLUMN]),
            "final_rul": int(round(float(row[S.RUL_COLUMN]))),
            "final_label": S.LABEL_NAMES[int(row[S.LABEL_COLUMN])],
        }
        for _, row in last_rows.iterrows()
    ]


def _get_engine_frame(engine_id: int, rul_threshold: int) -> pd.DataFrame:
    df = _load_test_data(rul_threshold=rul_threshold)
    engine_df = df[df[S.ENGINE_COLUMN] == engine_id].sort_values(S.CYCLE_COLUMN)
    if engine_df.empty:
        raise UnknownEngineError(f"test engine {engine_id} does not exist")
    return engine_df


def predict_engine(
    model_name: str,
    engine_id: int,
    up_to_cycle: int | None = None,
) -> dict:
    """Mode A: classify a demo test engine, optionally truncated to `up_to_cycle`."""
    name = validation.model_name(model_name)
    eid = validation.engine_id(engine_id)
    cutoff = validation.up_to_cycle(up_to_cycle)

    cfg = load_feature_config()
    model = load_model(name)

    rul_threshold = int(cfg.get("rul_threshold", S.RUL_THRESHOLD))
    decision_threshold = float(cfg.get("decision_threshold", S.DECISION_THRESHOLD))

    engine_df = _get_engine_frame(eid, rul_threshold)
    max_cycle = int(engine_df[S.CYCLE_COLUMN].max())

    if cutoff is not None:
        if cutoff > max_cycle:
            raise ValidationError(
                f"up_to_cycle ({cutoff}) exceeds engine {eid}'s last cycle ({max_cycle})"
            )
        sliced = engine_df[engine_df[S.CYCLE_COLUMN] <= cutoff]
        if sliced.empty:
            raise ValidationError(f"no cycles <= {cutoff} for engine {eid}")
    else:
        sliced = engine_df

    featured = build_features(
        sliced,
        sensors=cfg["sensors"],
        window=int(cfg["window"]),
        use_rolling=bool(cfg.get("use_rolling_features", S.USE_ROLLING_FEATURES)),
    )
    last_row = featured.iloc[[-1]]
    prob = float(_positive_proba(model, last_row[cfg["columns"]])[0])
    risk_label, confidence = _verdict(prob, decision_threshold)

    true_rul = int(round(float(last_row[S.RUL_COLUMN].iloc[0])))
    true_label_code = int(last_row[S.LABEL_COLUMN].iloc[0])

    return {
        "model": name,
        "risk_label": risk_label,
        "probability": round(prob, 6),
        "confidence": round(confidence, 6),
        "cycles_used": int(len(sliced)),
        "engine_id": eid,
        "cycle": int(last_row[S.CYCLE_COLUMN].iloc[0]),
        "true_rul": true_rul,
        "true_label": S.LABEL_NAMES[true_label_code],
    }


def predict_from_cycles(model_name: str, cycles: list[dict]) -> dict:
    """Mode B: classify caller-supplied sensor histories (oldest to newest)."""
    name = validation.model_name(model_name)
    cfg = load_feature_config()
    model = load_model(name)

    clean_rows = validation.cycles_payload(cycles, cfg["sensors"])
    frame = pd.DataFrame(clean_rows)
    frame[S.ENGINE_COLUMN] = 0

    featured = build_features(
        frame,
        sensors=cfg["sensors"],
        window=int(cfg["window"]),
        use_rolling=bool(cfg.get("use_rolling_features", S.USE_ROLLING_FEATURES)),
    )
    last_row = featured.iloc[[-1]]
    decision_threshold = float(cfg.get("decision_threshold", S.DECISION_THRESHOLD))
    prob = float(_positive_proba(model, last_row[cfg["columns"]])[0])
    risk_label, confidence = _verdict(prob, decision_threshold)

    return {
        "model": name,
        "risk_label": risk_label,
        "probability": round(prob, 6),
        "confidence": round(confidence, 6),
        "cycles_used": int(len(clean_rows)),
    }


def trajectory(model_name: str, engine_id: int) -> dict:
    """Risk probability at every cycle of one test engine, plus summary diagnostics."""
    name = validation.model_name(model_name)
    eid = validation.engine_id(engine_id)

    cfg = load_feature_config()
    model = load_model(name)

    rul_threshold = int(cfg.get("rul_threshold", S.RUL_THRESHOLD))
    decision_threshold = float(cfg.get("decision_threshold", S.DECISION_THRESHOLD))
    engine_df = _get_engine_frame(eid, rul_threshold)

    featured = build_features(
        engine_df,
        sensors=cfg["sensors"],
        window=int(cfg["window"]),
        use_rolling=bool(cfg.get("use_rolling_features", S.USE_ROLLING_FEATURES)),
    )
    probs = _positive_proba(model, featured[cfg["columns"]])

    cycles_list = [int(c) for c in featured[S.CYCLE_COLUMN].tolist()]
    probs_list = [round(float(p), 6) for p in probs.tolist()]
    rul_list = [int(round(float(r))) for r in featured[S.RUL_COLUMN].tolist()]
    true_codes = [int(lbl) for lbl in featured[S.LABEL_COLUMN].tolist()]
    label_list = [S.LABEL_NAMES[code] for code in true_codes]

    pred_codes = [S.LABEL_POSITIVE if p >= decision_threshold else S.LABEL_NEGATIVE for p in probs_list]
    matches = sum(int(p == t) for p, t in zip(pred_codes, true_codes))

    danger_start_cycle = next(
        (c for c, r in zip(cycles_list, rul_list) if r <= rul_threshold),
        None,
    )
    first_alert_cycle = next(
        (c for c, p in zip(cycles_list, probs_list) if p >= decision_threshold),
        None,
    )

    return {
        "model": name,
        "engine_id": eid,
        "total_cycles": len(cycles_list),
        "final_rul": rul_list[-1],
        "decision_threshold": decision_threshold,
        "rul_threshold": rul_threshold,
        "danger_start_cycle": danger_start_cycle,
        "first_alert_cycle": first_alert_cycle,
        "cycle_agreement": round(matches / len(cycles_list), 4),
        "cycles": cycles_list,
        "probabilities": probs_list,
        "true_rul": rul_list,
        "points": [
            {
                "cycle": cycle,
                "probability": prob,
                "true_rul": rul,
                "true_label": true_label,
            }
            for cycle, prob, rul, true_label in zip(cycles_list, probs_list, rul_list, label_list)
        ],
    }
