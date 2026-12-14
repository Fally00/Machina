"""Data loader for the NASA C-MAPSS (FD001) turbofan degradation dataset."""

from pathlib import Path
import pandas as pd

COLUMNS: list[str] = [
    "engine_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *(f"s_{i}" for i in range(1, 22)),
]

DEFAULT_RAW_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "raw"


def _read_space_separated(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a headerless, whitespace-separated C-MAPSS text file."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=columns)


def load_train(raw_dir: Path = DEFAULT_RAW_DIR, subset: str = "FD001") -> pd.DataFrame:
    """Load the training trajectories with named columns."""
    return _read_space_separated(Path(raw_dir) / f"train_{subset}.txt", COLUMNS)


def load_test(raw_dir: Path = DEFAULT_RAW_DIR, subset: str = "FD001") -> pd.DataFrame:
    """Load the test trajectories with named columns."""
    return _read_space_separated(Path(raw_dir) / f"test_{subset}.txt", COLUMNS)


def load_rul(raw_dir: Path = DEFAULT_RAW_DIR, subset: str = "FD001") -> pd.DataFrame:
    """Load the ground-truth Remaining Useful Life (RUL) values for the test engines."""
    return _read_space_separated(Path(raw_dir) / f"RUL_{subset}.txt", ["RUL"])


def load_fd001(
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and RUL DataFrames for the FD001 subset."""
    raw_path = Path(raw_dir)
    return (
        load_train(raw_path, "FD001"),
        load_test(raw_path, "FD001"),
        load_rul(raw_path, "FD001"),
    )


if __name__ == "__main__":
    train_df, test_df, rul_df = load_fd001()
    print(f"train: {train_df.shape}, engines={train_df['engine_id'].nunique()}")
    print(f"test:  {test_df.shape}, engines={test_df['engine_id'].nunique()}")
    print(f"rul:   {rul_df.shape}")
    print(f"columns ({len(train_df.columns)}): {list(train_df.columns)}")
