"""Split NASA C-MAPSS FD001 training engines into 4 equal CSV parts."""

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DEFAULT_RAW_DIR, load_train

DEFAULT_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"


def _chunk_list(items: list[int], num_parts: int) -> list[list[int]]:
    """Split items into num_parts contiguous chunks as evenly as possible."""
    base, extra = divmod(len(items), num_parts)
    chunks: list[list[int]] = []
    start = 0
    for idx in range(num_parts):
        size = base + (1 if idx < extra else 0)
        chunks.append(items[start : start + size])
        start += size
    return chunks


def split_training_engines(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    num_parts: int = 4,
) -> list[dict[str, int | str]]:
    """Split FD001 training data by engine_id into num_parts CSV files."""
    train_df = load_train(raw_dir=raw_dir, subset="FD001")
    engine_ids = sorted(int(eid) for eid in train_df["engine_id"].unique())
    engine_chunks = _chunk_list(engine_ids, num_parts)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, int | str]] = []
    for part_idx, chunk in enumerate(engine_chunks, start=1):
        part_df: pd.DataFrame = train_df[train_df["engine_id"].isin(chunk)]
        file_path = out_path / f"part_{part_idx}.csv"
        part_df.to_csv(file_path, index=False)
        summary.append(
            {
                "part": f"part_{part_idx}.csv",
                "engines": len(chunk),
                "engine_min": chunk[0],
                "engine_max": chunk[-1],
                "rows": len(part_df),
            }
        )
    return summary


if __name__ == "__main__":
    stats = split_training_engines()
    for row in stats:
        print(
            f"{row['part']}: {row['engines']} engines "
            f"({row['engine_min']}-{row['engine_max']}), {row['rows']} rows"
        )
