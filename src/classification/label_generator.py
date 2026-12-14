"""Turn remaining useful life into the maintenance label.

Pure functions: each one returns a new Series or DataFrame, never mutates the
frame it was given, and never touches the disk.

Train: RUL = last_cycle - cycle (every training engine runs until failure).
Test:  RUL = RUL_FD001[engine] + (last_cycle - cycle) (the history stops early).
Label: 1 = Approaching Maintenance when RUL <= RUL_THRESHOLD, else 0 = Normal.
"""
from collections.abc import Mapping, Sequence

import pandas as pd

from config import settings as S

# Engine id -> remaining life at that engine's last cycle, i.e. RUL_FD001.txt.
RulReference = Mapping[int, float] | pd.Series


def train_rul(df: pd.DataFrame) -> pd.Series:
    """Remaining useful life of training data: last_cycle - cycle, per engine."""
    _require_columns(df, (S.ENGINE_COLUMN, S.CYCLE_COLUMN))
    last_cycle = df.groupby(S.ENGINE_COLUMN)[S.CYCLE_COLUMN].transform("max")
    return (last_cycle - df[S.CYCLE_COLUMN]).rename(S.RUL_COLUMN)


def test_rul(df: pd.DataFrame, rul_at_last_cycle: RulReference) -> pd.Series:
    """Remaining useful life of test data: RUL_FD001[engine] + (last_cycle - cycle)."""
    _require_columns(df, (S.ENGINE_COLUMN, S.CYCLE_COLUMN))
    reference = _engine_reference(rul_at_last_cycle)

    engines = df[S.ENGINE_COLUMN]
    missing = sorted(set(engines.unique()) - set(reference.index))
    if missing:
        raise KeyError(f"{S.RUL_FILE} has no row for engine(s) {missing[:10]}")

    last_cycle = df.groupby(S.ENGINE_COLUMN)[S.CYCLE_COLUMN].transform("max")
    remaining_at_last = engines.map(reference)
    return (remaining_at_last + (last_cycle - df[S.CYCLE_COLUMN])).rename(S.RUL_COLUMN)


def rul_to_label(rul: pd.Series, threshold: int = S.RUL_THRESHOLD) -> pd.Series:
    """1 where RUL <= threshold (the boundary is inside the window), else 0."""
    return (rul <= threshold).astype("int8").rename(S.LABEL_COLUMN)


def add_train_labels(df: pd.DataFrame, threshold: int = S.RUL_THRESHOLD) -> pd.DataFrame:
    """Return a copy of df with `rul` and `label` added."""
    rul = train_rul(df)
    return df.assign(**{S.RUL_COLUMN: rul, S.LABEL_COLUMN: rul_to_label(rul, threshold)})


def add_test_labels(
    df: pd.DataFrame,
    rul_at_last_cycle: RulReference,
    threshold: int = S.RUL_THRESHOLD,
) -> pd.DataFrame:
    """Return a copy of df with `rul` and `label` added, using RUL_FD001.txt."""
    rul = test_rul(df, rul_at_last_cycle)
    return df.assign(**{S.RUL_COLUMN: rul, S.LABEL_COLUMN: rul_to_label(rul, threshold)})


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"missing column(s) {missing}")


def _engine_reference(rul_at_last_cycle: RulReference) -> pd.Series:
    """Normalise RUL_FD001.txt to a Series indexed by engine id.

    A plain sequence, or a Series on a 0..n-1 RangeIndex (which is what
    pandas.read_csv gives for RUL_FD001.txt), is read as positional: row 1 is
    engine 1. Any other Series is taken as already indexed by engine id.
    """
    if isinstance(rul_at_last_cycle, pd.Series):
        reference = rul_at_last_cycle
        if reference.index.equals(pd.RangeIndex(len(reference))):
            reference = pd.Series(reference.to_numpy(), index=reference.index + 1)
    elif isinstance(rul_at_last_cycle, Mapping):
        reference = pd.Series(dict(rul_at_last_cycle))
    elif isinstance(rul_at_last_cycle, Sequence) and not isinstance(rul_at_last_cycle, str):
        reference = pd.Series(list(rul_at_last_cycle), index=range(1, len(rul_at_last_cycle) + 1))
    else:
        raise TypeError(
            "expected a mapping or a sequence of RUL values, "
            f"got {type(rul_at_last_cycle).__name__}"
        )

    if reference.index.has_duplicates:
        raise ValueError("RUL_FD001 reference has duplicate engine ids")
    return reference.astype("float64")
