# Model Evaluation

## Evaluation Design

Machina evaluates the binary maintenance-risk task using validation data grouped by engine ID. No engine used for training should appear in the validation set.

Preprocessing objects must be fitted on training data only and reused for validation and prediction.

## Classification Evaluation

The classification models are:

- Logistic Regression
- Random Forest Classifier

The positive class is **Approaching Maintenance**, and the negative class is **Normal**.

### Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall fraction of correct classifications |
| Precision | Fraction of predicted maintenance-risk cases that are correct |
| Recall | Fraction of actual maintenance-risk cases detected |
| F1-score | Balance between precision and recall |
| Confusion matrix | Counts true and false predictions by class |
| ROC curve | Shows true-positive and false-positive rates at every threshold |
| AUC | Summarizes ROC discrimination into one score from 0 to 1 |

### Comparison Questions

- Which model detects approaching-maintenance engines most effectively?
- Which model produces fewer false alarms?
- Which model misses more high-risk engines?
- How sensitive are results to the 30-cycle threshold?
- Which model has the larger AUC?
- How do ROC curves compare across probability thresholds?

## Model Selection

The preferred model should balance measured performance, result stability, inference cost, and interpretability. A simple model may be preferred when its results are close to a more complex model.

The selected models and preprocessing objects should be stored under:

```text
artifacts/
├── models/
├── preprocessors/
└── metrics/
```

## Reporting

Final reports should contain only evaluated results. Metrics, tables, and figures must identify:

- dataset subset;
- engine-level split method;
- selected features;
- model parameters;
- preprocessing behavior;
- validation setup;
- maintenance threshold.

No performance values should be presented until models have actually been trained and evaluated.