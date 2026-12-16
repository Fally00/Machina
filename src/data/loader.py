"""Data loader for the NASA C-MAPSS (FD001) turbofan degradation dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import settings as S
from src.utils import paths
from src.utils.errors import DatasetMissingError

COLUMNS: list[str] = list(S.DATA_COLUMNS)
DEFAULT_RAW_DIR: Path = S.RAW_DIR


def _resolve_raw_dir(raw_dir: Path | None) -> Path:
    return Path(raw_dir) if raw_dir is not None else paths.raw_dir()


def _read_space_separated(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a headerless, whitespace-separated C-MAPSS text file."""
    if not path.is_file():
        raise DatasetMissingError(
            f"Missing dataset file {paths.as_relative(path)}. "
            f"Place {S.TRAIN_FILE}, {S.TEST_FILE}, and {S.RUL_FILE} in data/raw/ "
            "or set MACHINA_DATA_DIR."
        )
    return pd.read_csv(path, sep=r"\s+", header=None, names=columns)


def load_train(raw_dir: Path | None = None, subset: str = S.DATASET) -> pd.DataFrame:
    """Load the training trajectories with named columns."""
    directory = _resolve_raw_dir(raw_dir)
    return _read_space_separated(directory / f"train_{subset}.txt", COLUMNS)


def load_test(raw_dir: Path | None = None, subset: str = S.DATASET) -> pd.DataFrame:
    """Load the test trajectories with named columns."""
    directory = _resolve_raw_dir(raw_dir)
    return _read_space_separated(directory / f"test_{subset}.txt", COLUMNS)


def load_rul(raw_dir: Path | None = None, subset: str = S.DATASET) -> pd.DataFrame:
    """Load the ground-truth Remaining Useful Life (RUL) values for the test engines."""
    directory = _resolve_raw_dir(raw_dir)
    return _read_space_separated(directory / f"RUL_{subset}.txt", [S.RUL_COLUMN])


def load_fd001(
    raw_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and RUL DataFrames for the FD001 subset."""
    directory = _resolve_raw_dir(raw_dir)
    return (
        load_train(directory, S.DATASET),
        load_test(directory, S.DATASET),
        load_rul(directory, S.DATASET),
    )


def load_raw(
    raw_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load train DataFrame, test DataFrame, and test-RUL Series."""
    train_df, test_df, rul_df = load_fd001(raw_dir=raw_dir)
    return train_df, test_df, rul_df[S.RUL_COLUMN]


if __name__ == "__main__":
    train_df, test_df, rul_df = load_fd001()
    print(f"train: {train_df.shape}, engines={train_df[S.ENGINE_COLUMN].nunique()}")
    print(f"test:  {test_df.shape}, engines={test_df[S.ENGINE_COLUMN].nunique()}")
    print(f"rul:   {rul_df.shape}")
    print(f"columns ({len(train_df.columns)}): {list(train_df.columns)}")
