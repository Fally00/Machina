"""Split NASA C-MAPSS FD001 training engines into 4 balanced CSV parts.

Engines are never split across parts (zero data leakage). Engines are sorted by
cycle count (longest first) and dealt out so every part holds the same number of
engines while keeping row counts as close as possible.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import settings as S
from src.data.loader import load_train
from src.utils import paths

DEFAULT_PROCESSED_DIR: Path = S.PROCESSED_DIR


def _balanced_engine_groups(
    engine_lengths: dict[int, int],
    num_parts: int,
) -> list[list[int]]:
    """Assign engines to num_parts with equal engine counts and balanced total rows."""
    base, extra = divmod(len(engine_lengths), num_parts)
    capacities = [base + (1 if idx < extra else 0) for idx in range(num_parts)]

    groups: list[list[int]] = [[] for _ in range(num_parts)]
    row_totals = [0] * num_parts

    # Longest engines first -> greedy assignment to the lightest part with capacity.
    ordered = sorted(engine_lengths.items(), key=lambda item: (-item[1], item[0]))
    for eid, length in ordered:
        eligible = [i for i in range(num_parts) if len(groups[i]) < capacities[i]]
        target = min(eligible, key=lambda i: (row_totals[i], len(groups[i]), i))
        groups[target].append(eid)
        row_totals[target] += length

    return [sorted(group) for group in groups]


def split_training_engines(
    raw_dir: Path | None = None,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    num_parts: int = S.PART_COUNT,
) -> list[dict[str, int | str]]:
    """Split FD001 training data by engine_id into num_parts balanced CSV files."""
    train_df = load_train(raw_dir=raw_dir, subset=S.DATASET)
    lengths = (
        train_df.groupby(S.ENGINE_COLUMN)[S.CYCLE_COLUMN]
        .size()
        .astype(int)
        .to_dict()
    )
    engine_groups = _balanced_engine_groups(lengths, num_parts)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, int | str]] = []
    for part_idx, group in enumerate(engine_groups, start=1):
        part_df = train_df[train_df[S.ENGINE_COLUMN].isin(group)].copy()
        filename = S.PART_FILE_PATTERN.format(part=part_idx)
        part_df.to_csv(out_path / filename, index=False)
        summary.append(
            {
                "part": filename,
                "part_number": part_idx,
                "engines": len(group),
                "rows": int(len(part_df)),
            }
        )
    return summary


if __name__ == "__main__":
    stats = split_training_engines(raw_dir=paths.raw_dir())
    for row in stats:
        print(f"{row['part']}: {row['engines']} engines, {row['rows']} rows")
