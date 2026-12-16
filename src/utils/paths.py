"""Path helpers built on config/settings.py.

Every file location goes through here so MACHINA_DATA_DIR and repo-relative
paths stay consistent across training, prediction, and the Flask backend.
"""
from __future__ import annotations

import os
from pathlib import Path

from config import settings as S


def raw_dir() -> Path:
    """Directory holding train_FD001.txt, test_FD001.txt, and RUL_FD001.txt."""
    override = os.environ.get("MACHINA_DATA_DIR")
    return Path(override) if override else S.RAW_DIR


def test_file(directory: Path | None = None) -> Path:
    return (Path(directory) if directory is not None else raw_dir()) / S.TEST_FILE


def rul_file(directory: Path | None = None) -> Path:
    return (Path(directory) if directory is not None else raw_dir()) / S.RUL_FILE


def model_file(model_name: str) -> Path:
    return S.MODELS_DIR / S.MODEL_FILE_PATTERN.format(model=model_name)


def feature_config_file() -> Path:
    return S.FEATURE_CONFIG_FILE


def metrics_file() -> Path:
    return S.METRICS_FILE


def frontend_dir() -> Path:
    return S.FRONTEND_DIR


def ensure_artifact_dirs() -> None:
    """Create artifact directories if they do not exist yet."""
    for directory in (S.MODELS_DIR, S.PREPROCESSORS_DIR, S.METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def as_relative(path: Path) -> str:
    """Display a path relative to REPO_ROOT with forward slashes when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(S.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()
