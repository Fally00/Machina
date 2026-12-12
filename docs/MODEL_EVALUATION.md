# Model Evaluation

## Design

- Positive class: **Approaching Maintenance** (`RUL <= 30`).
- Training engines are split 80/20 **by engine** into train and validation.
- Cross-validation on the training engines uses `GroupKFold(5)` (engines never straddle folds).
- Models are compared on three views:
  1. **validation**: held-out engines (used to choose the model)
  2. **test**: all cycles of the 100 test engines
  3. **test_last_cycle**: one row per test engine (the "is this engine about to fail right now" view)

## Metrics

| Metric | Why we care |
|---|---|
| Recall | Missing an engine that is about to fail is the expensive mistake |
| Precision | Too many false alarms waste maintenance |
| F1 | Balance of the two |
| AUC / ROC | Quality across all probability cut-offs, threshold-free |
| Confusion matrix | Exact FP / FN counts |

## Experiments (these make the report)

1. **Model comparison**: Logistic Regression vs Random Forest vs Gradient Boosting.
2. **Threshold sensitivity**: RUL ≤ 20 / 30 / 50 (`threshold_sensitivity` in `metrics.json`).
3. **Feature-engineering ablation**: raw sensors only vs raw + rolling features (set `WINDOW`/features in settings and rerun).
4. **Window size**: 5 vs 10 vs 20.
5. **Decision threshold**: lower the probability cut-off to raise recall, and report the precision cost.
6. **Feature importance**: which sensors drive the prediction.

## Reporting rules

State dataset, split method, features, parameters, label threshold. Only report numbers from `artifacts/metrics/metrics.json`; never estimate or invent a result. Select the model on validation, quote test results afterwards.
