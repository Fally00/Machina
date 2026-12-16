"""Preprocessing helpers: constant-sensor detection and engine-level splitting.

Every choice here (which sensors are constant, which engines go to validation)
is computed on the training engines only, never on validation or test data.
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import settings as S


def find_constant_sensors(
    df: pd.DataFrame,
    sensor_columns: Sequence[str] = S.SENSOR_COLUMNS,
    std_threshold: float = S.CONSTANT_SENSOR_STD_THRESHOLD,
) -> list[str]:
    """Return sensors whose standard deviation over `df` is below `std_threshold`."""
    stds = df[list(sensor_columns)].std(ddof=0)
    return [sensor for sensor in sensor_columns if float(stds[sensor]) < std_threshold]


# Short alias used across training scripts.
constant_sensors = find_constant_sensors


def select_active_sensors(
    df: pd.DataFrame,
    sensor_columns: Sequence[str] = S.SENSOR_COLUMNS,
    std_threshold: float = S.CONSTANT_SENSOR_STD_THRESHOLD,
) -> tuple[list[str], list[str]]:
    """Return `(kept_sensors, dropped_constant_sensors)` fitted on `df`."""
    dropped = find_constant_sensors(df, sensor_columns=sensor_columns, std_threshold=std_threshold)
    dropped_set = set(dropped)
    kept = [sensor for sensor in sensor_columns if sensor not in dropped_set]
    return kept, dropped


def split_train_validation(
    df: pd.DataFrame,
    val_size: float = S.VALIDATION_SIZE,
    random_state: int = S.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `df` into `(train_df, val_df)` by engine id (zero engine leakage)."""
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=val_size,
        random_state=random_state,
    )
    train_idx, val_idx = next(splitter.split(df, groups=df[S.GROUP_COLUMN]))
    return df.iloc[train_idx].copy(), df.iloc[val_idx].copy()
