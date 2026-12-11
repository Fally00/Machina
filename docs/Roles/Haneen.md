# Haneen — Classification Models

## Role

Own classification model definitions, training, and prediction behavior, coordinating closely with Jomana on data and labels.

## Responsibilities

- Implement and train Logistic Regression and Random Forest Classifier models.
- Keep training and inference feature order and preprocessing consistent.
- Export prediction labels and positive-class probabilities for evaluation and API use.
- Record model parameters and the artifact names required by backend integration.
- Provide evaluation-ready probabilities to Remas and metrics for Tamim.

## Files and Structure

```text
Machina/
├── src/classification/
│   ├── models.py                       # Haneen: model definitions
│   ├── train.py                        # Haneen: model training
│   ├── predict.py                      # Haneen: prediction interface
│   └── label_generator.py             # Haneen + Jomana: shared contract
└── artifacts/
    ├── models/classification/          # Haneen: trained model outputs
    └── preprocessors/                  # Haneen: fitted preprocessing outputs
```

## Collaboration

- **Jomana:** Validate label encoding and feature schema together; review changes to the shared label generator.
- **Remas:** Ensure probability scores are available and identify the positive class explicitly for ROC/AUC evaluation.
- **Omar Tarek:** Document how models and preprocessing objects are loaded by backend services.