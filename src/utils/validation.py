"""Input validation shared by the API schemas and prediction pipeline.

Every failure raises ValidationError (HTTP 400 in backend/app.py).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from config import settings as S
from src.utils.errors import ValidationError


def _as_positive_int(value, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} must be a positive integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
    else:
        raise ValidationError(f"{field_name} must be a positive integer")

    if parsed < 1:
        raise ValidationError(f"{field_name} must be >= 1")
    return parsed


def _as_finite_float(value, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValidationError(f"{field_name} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise ValidationError(f"{field_name} must be a finite number")
    return parsed


def model_name(value: str | None) -> str:
    """Validate model name, defaulting None/empty to settings.DEFAULT_MODEL."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return S.DEFAULT_MODEL
    if not isinstance(value, str):
        raise ValidationError("model must be a string")
    cleaned = value.strip()
    if cleaned not in S.MODEL_NAMES:
        allowed = ", ".join(S.MODEL_NAMES)
        raise ValidationError(f"unknown model {cleaned!r}; choose one of: {allowed}")
    return cleaned


def engine_id(value) -> int:
    """Validate a test engine id (positive integer)."""
    return _as_positive_int(value, S.ENGINE_COLUMN)


def up_to_cycle(value) -> int | None:
    """Validate an optional cycle cutoff (None or positive integer)."""
    if value is None:
        return None
    return _as_positive_int(value, "up_to_cycle")


def cycles_payload(cycles, required_sensors: Sequence[str]) -> list[dict[str, float | int]]:
    """Validate Mode B custom sensor readings (oldest to newest)."""
    if not isinstance(cycles, list) or len(cycles) == 0:
        raise ValidationError("cycles must be a non-empty list of sensor readings")

    normalised: list[dict[str, float | int]] = []
    prev_cycle: int | None = None

    for idx, row in enumerate(cycles):
        if not isinstance(row, dict):
            raise ValidationError(f"cycles[{idx}] must be a JSON object")

        if S.CYCLE_COLUMN not in row:
            raise ValidationError(f"cycles[{idx}] is missing required field {S.CYCLE_COLUMN!r}")
        cycle = _as_positive_int(row[S.CYCLE_COLUMN], f"cycles[{idx}].{S.CYCLE_COLUMN}")

        if prev_cycle is not None and cycle <= prev_cycle:
            raise ValidationError(
                f"cycles must be ordered strictly oldest to newest "
                f"(cycles[{idx}].{S.CYCLE_COLUMN}={cycle} <= {prev_cycle})"
            )
        prev_cycle = cycle

        clean_row: dict[str, float | int] = {S.CYCLE_COLUMN: cycle}
        missing = [sensor for sensor in required_sensors if sensor not in row]
        if missing:
            preview = ", ".join(missing[:6])
            suffix = " ..." if len(missing) > 6 else ""
            raise ValidationError(f"cycles[{idx}] missing sensor(s): {preview}{suffix}")

        for sensor in required_sensors:
            clean_row[sensor] = _as_finite_float(row[sensor], f"cycles[{idx}].{sensor}")

        normalised.append(clean_row)

    return normalised
