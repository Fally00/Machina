# Remas — ROC/AUC Evaluation

## Role

Own classification evaluation, focusing on ROC curves and AUC-based comparison of model discrimination.

## Responsibilities

- Evaluate classification models using held-out, engine-level validation data.
- Obtain probability scores for the positive class and compute false-positive and true-positive rates across thresholds.
- Compute AUC from the ROC data and compare models without fabricating results.
- Produce ROC figures and save evaluation outputs using agreed artifact formats.
- Document the split, positive-class definition, and metric calculation used.

## Files and Structure

```text
Machina/
├── src/
│   ├── classification/
│   │   └── evaluate.py                # Remas: classification evaluation
│   └── evaluation/
│       ├── metrics.py                 # Remas: ROC/AUC calculations
│       └── comparison.py              # Remas: evaluation comparison
├── artifacts/metrics/                 # Remas: saved metric outputs
└── reports/figures/                   # Remas: ROC curve figures
```

## Collaboration

- **Rayan:** Rayan helps review evaluation inputs, metric calculations, and integration.
- **Tamim:** Remas provides verified ROC/AUC values and figures; Tamim incorporates them into comparison reports.
- **Haneen:** Confirm that model probability outputs correspond to the agreed positive class.