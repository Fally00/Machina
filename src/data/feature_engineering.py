"""Feature engineering shared identically between training and inference.

Per cycle, each engine gets:
  - operating cycle index (`cycle`)
  - kept sensor readings (`s_2`, `s_3`, ...)
  - causal rolling mean and rolling std over the last `window` cycles of the
    same engine (when `use_rolling` is True).

Pure functions: input DataFrames are never mutated.
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from config import settings as S
from src.data.preprocessing import constant_sensors


def feature_columns(
    sensors: Sequence[str],
    use_rolling: bool = S.USE_ROLLING_FEATURES,
) -> list[str]:
    """Ordered list of model input columns for a given list of kept sensors."""
    base = [S.CYCLE_COLUMN, *sensors]
    if not use_rolling:
        return base
    means = [f"{sensor}{S.ROLLING_MEAN_SUFFIX}" for sensor in sensors]
    stds = [f"{sensor}{S.ROLLING_STD_SUFFIX}" for sensor in sensors]
    return [*base, *means, *stds]


def build_features(
    df: pd.DataFrame,
    sensors: Sequence[str],
    window: int = S.WINDOW,
    use_rolling: bool = S.USE_ROLLING_FEATURES,
) -> pd.DataFrame:
    """Return a copy of `df` sorted by (engine_id, cycle) with rolling features added."""
    sensor_list = list(sensors)
    ordered = df.sort_values([S.ENGINE_COLUMN, S.CYCLE_COLUMN]).copy()

    if not use_rolling:
        return ordered

    grouped = ordered.groupby(S.ENGINE_COLUMN, sort=False)[sensor_list]

    rolling_mean = (
        grouped.rolling(window=window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    rolling_mean.columns = [f"{sensor}{S.ROLLING_MEAN_SUFFIX}" for sensor in sensor_list]

    rolling_std = (
        grouped.rolling(window=window, min_periods=1)
        .std()
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    rolling_std.columns = [f"{sensor}{S.ROLLING_STD_SUFFIX}" for sensor in sensor_list]

    return pd.concat([ordered, rolling_mean, rolling_std], axis=1)


__all__ = ["build_features", "constant_sensors", "feature_columns"]
