# Jomana — Random Forest and Model Comparison

**Your job:** own the Random Forest model and the comparison of all models. You are part of the ROC/AUC team with Haneen and Remas.

## The algorithm

**Random Forest** is 200 decision trees that vote. It handles non-linear sensor interactions and gives feature importance.

## Tasks

- [ ] `models/random_forest.py`: `build_model()` returns a Pipeline (scaler + Random Forest, 200 trees, balanced class weights)
- [ ] Tune depth and minimum leaf size with grouped cross-validation (by engine) and write down the chosen values and their score
- [ ] Feature importance: top 15 features, with one line on what each sensor is
- [ ] Ablation experiment: raw sensors only vs raw + rolling features. This is the best story for the report
- [ ] `comparison.py`: `comparison_table(metrics)` and `best_model(metrics)` from `metrics.json` (pick by **validation** AUC)
- [ ] With Haneen and Remas: ROC curve + AUC for LR and RF, same split, same positive class

## Files you own

```text
src/classification/models/random_forest.py
src/evaluation/comparison.py
```

## Depends on / hands off to

- Needs: Tamim's parts, Rayan's `settings.py` and features, Haneen's `evaluate_model()`.
- Gives: Rayan a `build_model()` for `train.py`; the report and the Compare tab get your comparison table.
- Pairs with Haneen on LR so the two models are compared fairly.

## Due

- Sat night: `build_model()` with default settings (it's small, you can start now)
- Sun 14:00: tuned + feature importance
- Sun night: ablation + `comparison.py`
