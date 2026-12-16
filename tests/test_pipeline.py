"""Unit and integration tests for Machina's data, labeling, and ML modules."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import settings as S
from src.classification.evaluate import evaluate_model, grouped_cv_auc
from src.classification import label_generator
from src.classification.models import get_model, get_models
from src.data.feature_engineering import build_features, feature_columns
from src.data.loader import load_raw
from src.data.preprocessing import (
    find_constant_sensors,
    select_active_sensors,
    split_train_validation,
)
from src.data.split_dataset import split_training_engines
from src.evaluation.comparison import best_model, comparison_table
from src.evaluation.metrics import classification_metrics, roc_points


def test_label_generator_boundaries():
    df = pd.DataFrame({
        S.ENGINE_COLUMN: [1, 1, 1, 2, 2],
        S.CYCLE_COLUMN: [1, 2, 3, 1, 2],
    })
    ruls = label_generator.train_rul(df)
    assert ruls.tolist() == [2, 1, 0, 1, 0]

    labeled = label_generator.add_train_labels(df, threshold=1)
    assert labeled[S.LABEL_COLUMN].tolist() == [0, 1, 1, 1, 1]

    # Exact boundary RUL == threshold must be positive (1)
    boundary = label_generator.rul_to_label(pd.Series([29, 30, 31]), threshold=30)
    assert boundary.tolist() == [1, 1, 0]

    # Test RUL adds RUL_FD001[engine] to (last_cycle - cycle)
    test_ruls = label_generator.test_rul(df, pd.Series([10, 50]))
    assert test_ruls.tolist() == [12.0, 11.0, 10.0, 51.0, 50.0]

    test_labeled = label_generator.add_test_labels(df, pd.Series([29, 50]), threshold=30)
    assert test_labeled[S.LABEL_COLUMN].tolist() == [0, 1, 1, 0, 0]


def test_feature_engineering_causal_and_no_engine_bleed():
    df = pd.DataFrame({
        S.ENGINE_COLUMN: [1, 1, 1, 2, 2],
        S.CYCLE_COLUMN: [1, 2, 3, 1, 2],
        "s_2": [10.0, 20.0, 30.0, 100.0, 200.0],
    })
    out = build_features(df, sensors=["s_2"], window=2, use_rolling=True)

    # Original df must not be mutated
    assert "s_2_mean" not in df.columns

    # Engine 1 rolling means over window=2: [10, 15, 25]
    # Engine 2 rolling means over window=2: [100, 150] (no bleed from engine 1)
    assert out["s_2_mean"].tolist() == pytest.approx([10.0, 15.0, 25.0, 100.0, 150.0])
    # Cycle 1 of every engine has std == 0.0 (no NaNs)
    assert not out["s_2_std"].isna().any()
    assert out.loc[out[S.CYCLE_COLUMN] == 1, "s_2_std"].tolist() == [0.0, 0.0]

    cols = feature_columns(["s_2"], use_rolling=True)
    assert cols == [S.CYCLE_COLUMN, "s_2", "s_2_mean", "s_2_std"]
    assert feature_columns(["s_2"], use_rolling=False) == [S.CYCLE_COLUMN, "s_2"]


def test_metrics_and_evaluate_and_comparison():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.6, 0.4, 0.8, 0.9])
    m = classification_metrics(y_true, y_prob, threshold=0.5)
    assert 0.0 <= m["auc"] <= 1.0
    assert m["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}

    roc = roc_points(y_true, y_prob)
    assert len(roc["fpr"]) == len(roc["tpr"]) == len(roc["thresholds"])

    # comparison.py works on both nested metrics.json and flat dict
    nested = {
        "models": {
            "logistic_regression": {"validation": {"auc": 0.95, "precision": 0.8, "recall": 0.9, "f1": 0.85}},
            "random_forest": {"validation": {"auc": 0.97, "precision": 0.85, "recall": 0.91, "f1": 0.88}},
            "gradient_boosting": {"validation": {"auc": 0.98, "precision": 0.88, "recall": 0.92, "f1": 0.90}},
        }
    }
    assert best_model(nested) == "gradient_boosting"
    assert best_model(nested["models"]) == "gradient_boosting"
    tbl = comparison_table(nested)
    assert len(tbl) == 3
    assert "validation_auc" in tbl.columns


def test_model_registry_builds_all_three_pipelines():
    models = get_models()
    assert tuple(models.keys()) == S.MODEL_NAMES
    for name, pipe in models.items():
        assert hasattr(pipe, "fit")
        assert hasattr(pipe, "predict_proba")
        assert get_model(name) is not pipe


def test_fd001_loader_split_and_preprocessing(tmp_path):
    train_df, test_df, rul_series = load_raw()
    assert train_df[S.ENGINE_COLUMN].nunique() == 100
    assert test_df[S.ENGINE_COLUMN].nunique() == 100
    assert len(rul_series) == 100

    # Engine-level split has zero engine overlap
    tr_df, va_df = split_train_validation(train_df)
    tr_engines = set(tr_df[S.ENGINE_COLUMN].unique())
    va_engines = set(va_df[S.ENGINE_COLUMN].unique())
    assert tr_engines.isdisjoint(va_engines)
    assert len(tr_engines) + len(va_engines) == 100

    # Constant sensors detected on training engines match FD001 expectation
    kept, dropped = select_active_sensors(tr_df)
    assert set(dropped).issuperset(set(S.FD001_EXPECTED_CONSTANT_SENSORS) - {"s_6"})
    assert len(kept) + len(dropped) == len(S.SENSOR_COLUMNS)
    assert find_constant_sensors(tr_df) == dropped

    # 4-part split into tmp_path has 25 engines per part and zero overlap
    summary = split_training_engines(output_dir=tmp_path, num_parts=4)
    assert len(summary) == 4
    seen_engines: set[int] = set()
    total_rows = 0
    for item in summary:
        assert item["engines"] == 25
        part_df = pd.read_csv(tmp_path / item["part"])
        part_engines = set(part_df[S.ENGINE_COLUMN].unique())
        assert seen_engines.isdisjoint(part_engines)
        seen_engines |= part_engines
        total_rows += len(part_df)
    assert len(seen_engines) == 100
    assert total_rows == len(train_df)
