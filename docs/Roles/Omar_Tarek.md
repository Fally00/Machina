# Omar Tarek — Gradient Boosting

**Your job:** own the third algorithm.

## The algorithm

**Gradient Boosting** builds trees one after another, each fixing the previous one's mistakes. It's usually the best on tabular data, and it's the one we added on top of the course minimum.

## Tasks

- [ ] `models/gradient_boosting.py`: `build_model()` returns a Pipeline (scaler + scikit-learn `HistGradientBoostingClassifier`, balanced class weights)
- [ ] Tune learning rate, number of iterations and depth with grouped cross-validation (by engine); write down the chosen values and their score
- [ ] Use Haneen's `evaluate_model()` to get your metrics, and Remas's ROC code to plot yours
- [ ] Write a short explanation for the report: how boosting works, how it differs from Random Forest, and whether it actually won here

## Files you own

```text
src/classification/models/gradient_boosting.py
```

## Depends on / hands off to

- Needs: Tamim's parts, Rayan's `settings.py` and features, Haneen's `evaluate_model()`.
- Gives: Rayan a `build_model()` for `train.py`.

## Due

- Sat night: `build_model()` with default settings (it's small, you can start now)
- Sun 14:00: tuned
- Sun night: report paragraph

## Note

This is the lightest load on the team. If Rayan is drowning, you're the first person to ask for help.
