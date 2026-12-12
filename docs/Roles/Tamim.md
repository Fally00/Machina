# Tamim — Dataset

**Your job:** find the dataset, load it, and split it into 4 equal parts.

## Tasks

- [ ] Download NASA C-MAPSS (Turbofan Engine Degradation Simulation), subset **FD001**. You need 3 files in `data/raw/`: `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`. Do not commit them.
- [ ] `src/data/loader.py`: read the 3 files (no header, space separated) and give the columns names: `engine_id, cycle, setting_1..3, s_1..s_21`.
- [ ] `src/data/split_dataset.py`: split the training engines into **4 parts**, write `data/processed/part_1.csv` … `part_4.csv`.
- [ ] Put a small table in `docs/DATASET.md`: engines and rows per part.

## How the 4-way split works

- Split by **engine**, not by row. One engine's cycles must never be spread across two parts (that leaks information between parts).
- 100 training engines → **25 engines per part**.
- Rows can't be *exactly* equal without cutting an engine in half, so assign engines so the row totals are as close as possible (for example: sort engines by length, deal them out so the parts balance).
- Suggested use: 4-fold cross-validation (train on 3 parts, validate on 1, rotate). Rayan wires this into `train.py`.

## Files you own

```text
data/raw/                      # the downloaded files (not committed)
data/processed/                # part_1..4.csv
src/data/loader.py
src/data/split_dataset.py
```

## Depends on / hands off to

- Needs from Rayan: column names and paths in `config/settings.py`.
- Gives everyone: `loader.py` and the 4 parts. **Everyone is waiting on you, so this goes first.**

## Due

- Sat 22:00: files downloaded, `loader.py` works
- Sat night: `split_dataset.py` + the table in `DATASET.md`
