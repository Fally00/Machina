# Haneen — Logistic Regression and Evaluation Runner

**Your job:** own the Logistic Regression model and the function that evaluates any model. You are part of the ROC/AUC team with Jomana and Remas.

## The algorithm

**Logistic Regression** is a linear baseline that draws one boundary through sensor space. It's fast and interpretable, and it's the model to beat.

## Tasks

- [ ] `models/logistic_regression.py`: `build_model()` returns a Pipeline (scaler + Logistic Regression, balanced class weights)
- [ ] Tune the regularisation strength with grouped cross-validation (by engine) and write down the chosen value and its score
- [ ] `evaluate.py`: `evaluate_model(model, X, y)` works for **any** fitted model (LR, RF, GB) and returns metrics + ROC points, using Remas's `metrics.py`
- [ ] Window-size experiment (5 / 10 / 20 cycles): what changes for LR?
- [ ] With Jomana and Remas: ROC curve + AUC for LR and RF, same split, same positive class

## Files you own

```text
src/classification/models/logistic_regression.py
src/classification/evaluate.py
```

## Depends on / hands off to

- Needs: Tamim's parts, Rayan's `settings.py` and features, Remas's `metrics.py`.
- Gives: Rayan a `build_model()` for `train.py`; everyone `evaluate_model()`.
- Pairs with Jomana on RF so the two models are compared fairly.

## Due

- Sat night: `build_model()` with default settings (it's small, you can start now)
- Sun 14:00: tuned + `evaluate_model()` working
- Sun night: window experiment written up
