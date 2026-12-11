# Dataset Documentation

## Dataset

Machina uses the **NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**. The initial implementation uses the **FD001** subset.

FD001 represents a single operating condition and fault mode. It is suitable for establishing the baseline classification pipeline before considering additional C-MAPSS subsets.

## Required Files

Place the original files in `data/raw/`:

```text
data/raw/
├── train_FD001.txt
└── test_FD001.txt
```

- `train_FD001.txt` contains complete engine histories ending at engine failure.
- `test_FD001.txt` contains truncated engine histories.

## Data Columns

The raw text files do not include headers. A consistent positional schema should be assigned during loading:

| Column group | Fields |
|---|---|
| Engine data | Engine ID |
| Cycle data | Operational cycle |
| Operating settings | Three setting variables |
| Sensor data | Twenty-one sensor measurements |

The project should use a documented list of selected sensor columns instead of automatically selecting every available measurement.

## Training Data

Each row represents one engine cycle. One engine contains many rows ordered by cycle. Training maintenance-risk labels are calculated from the remaining life for each cycle.

## Test Data

Test labels must be defined before evaluation using a fixed, documented maintenance criterion. Test-set labels must not be used to fit preprocessing, select features, or tune models.

## Validation Split

Data must be split by engine ID rather than by individual row. This prevents cycles from the same engine appearing in both training and validation sets and provides a more realistic estimate of generalization.

## Preprocessing

The preprocessing pipeline should:

- Remove or document constant and low-information columns.
- Handle missing or invalid values explicitly.
- Fit scalers and encoders on training data only.
- Apply the same fitted preprocessing objects during validation and inference.
- Preserve engine and cycle identifiers for data organization.

Processed datasets should be written under `data/processed/` with no raw dataset copied or renamed inside the repository.

## Classification Target

The binary maintenance-risk label should be derived by a clear, configurable classification rule. The positive class is **Approaching Maintenance** and the negative class is **Normal**.

The rule must remain consistent across training, evaluation, API responses, and documentation.

## Data Privacy and Licensing

The NASA C-MAPSS dataset is simulated and does not contain personal information. Redistribution or repository inclusion should still follow the dataset's license or terms of use. Do not commit large raw data files by default.