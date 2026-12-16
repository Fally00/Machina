"""Application-level errors mapped to HTTP status codes by backend/app.py.

  ValidationError     -> 400 bad request
  NotTrainedError     -> 404 models or metrics not trained yet
  UnknownEngineError  -> 404 engine id not found in test set
  DatasetMissingError -> 503 raw FD001 files missing
"""
from __future__ import annotations


class MachinaError(Exception):
    """Base error for predictable domain failures."""


class ValidationError(MachinaError):
    """Invalid input from the caller (unknown model, bad sensor, invalid cycle)."""


class NotTrainedError(MachinaError):
    """Serialized models, feature config, or metrics.json are missing on disk."""


class UnknownEngineError(MachinaError):
    """Requested test engine id does not exist in the dataset."""


class DatasetMissingError(MachinaError):
    """Required C-MAPSS raw dataset files are missing from data/raw/."""
