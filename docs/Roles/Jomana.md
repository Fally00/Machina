# Jomana — Data Preparation and Labels

## Role

Own dataset preparation, feature processing, and the maintenance-risk label contract for classification.

## Responsibilities

- Load the C-MAPSS files and preserve engine/cycle identifiers for grouped processing.
- Check columns, data types, missing values, and constant or invalid sensor measurements.
- Define and document the positive and negative maintenance-risk classes with the team.
- Ensure train, validation, and test features use the same schema.
- Share prepared inputs and label assumptions with Haneen before model training.

## Files and Structure

```text
Machina/
├── data/
│   ├── raw/                            # Original dataset inputs
│   └── processed/                      # Prepared data outputs
└── src/
    ├── data/
    │   ├── loader.py                  # Jomana: dataset loading
    │   ├── preprocessing.py           # Jomana: cleaning and transforms
    │   └── feature_engineering.py     # Jomana: selected model features
    └── classification/
        └── label_generator.py         # Jomana + Haneen: label/model contract
```

## Collaboration

- **Haneen:** Agree on label encoding, feature names, and transformed input shape; review each other's changes to `label_generator.py`.
- **Remas:** Tell Remas the positive class and validation-label conventions so ROC/AUC calculations use the correct class.