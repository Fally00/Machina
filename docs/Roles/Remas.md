# Remas — ROC/AUC and Metrics

**Your job:** the metric functions, the ROC curves, the AUC numbers and the figures. You are part of the ROC/AUC team with Haneen and Jomana, and you help on **both** Logistic Regression and Random Forest.

## Tasks

- [ ] `src/evaluation/metrics.py`:
  - `classification_metrics(y_true, y_prob)`: accuracy, precision, recall, F1, confusion matrix, AUC
  - `roc_points(y_true, y_prob)`: false/true positive rates for plotting
- [ ] Check that `y_prob` is always the probability of the **positive class** (Approaching Maintenance), for every model. This is the classic ROC/AUC bug
- [ ] ROC figure with all models on one plot, saved in `reports/figures/`
- [ ] Recall-first experiment: lower the decision threshold (for example 0.5 → 0.3) and report what happens to recall and precision
- [ ] Threshold sensitivity figure: label rule at RUL ≤ 20 / 30 / 50
- [ ] Help Haneen (LR) and Jomana (RF) so both are evaluated exactly the same way

## Files you own

```text
src/evaluation/metrics.py
reports/figures/
```

## Depends on / hands off to

- Needs: model outputs from Haneen, Jomana and Omar.
- Gives: Haneen your metric functions (**early, she builds on them**); the report gets your figures.

## Due

- Sat night: `metrics.py` (pure functions, test them with small fake arrays, no dataset needed)
- Sun 14:00: ROC figure from real models
- Sun night: threshold experiments
