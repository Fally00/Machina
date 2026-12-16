# Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation**, subset **FD001** (one operating condition, one fault mode, 100 train engines, 100 test engines).

## Required files (put in `data/raw/`, not committed)

| File | Content |
|---|---|
| `train_FD001.txt` | Full histories, each engine runs until failure |
| `test_FD001.txt` | Histories that stop *before* failure |
| `RUL_FD001.txt` | True remaining life at the **last** cycle of each test engine (row i = engine i) |

`RUL_FD001.txt` is required: without it the test set has no labels.

## Columns

No header in the files. `src/data/loader.py` assigns: `engine_id, cycle, setting_1..3, s_1..s_21` (26 columns).

## Labels

- Train: `RUL = last_cycle - cycle`.
- Test: `RUL = RUL_FD001[engine] + (last_cycle - cycle)`.
- Label: `1 = Approaching Maintenance` if `RUL <= 30`, else `0 = Normal` (`config/settings.py`).

## Processing

1. Split training engines into train/validation **by engine** (80/20).
2. Drop constant sensors, decided on the training engines only (in FD001 about 6–7 sensors are constant).
3. The 3 operating settings are not used (noise in FD001).
4. Features per cycle: kept sensors, rolling mean and rolling std over the last 10 cycles of the same engine, and the cycle number.
5. `StandardScaler` is part of each model Pipeline, so it is fitted on training data only.

## 4-part split (Tamim)

The training engines are split into **4 parts** (`data/processed/part_1.csv` … `part_4.csv`) by `src/data/split_dataset.py`.

- Split by **engine**, never by row: all cycles of one engine stay in the same part.
- 100 training engines → 25 engines per part, assigned so the row counts are as close as possible. Exactly equal rows would mean cutting an engine in half, which leaks information between parts.
- Suggested use: 4-fold cross-validation (train on 3 parts, validate on 1, rotate).
- Fill in this table after running the split:

| Part | Engines | Rows |
|---|---|---|
| 1 | 25 | 5,155 |
| 2 | 25 | 5,159 |
| 3 | 25 | 5,159 |
| 4 | 25 | 5,158 |

## Licensing

Simulated data, no personal information. Do not commit the raw files.
