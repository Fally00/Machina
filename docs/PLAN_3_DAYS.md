# 3-Day Plan (Sat 12 Dec → Mon 14 Dec)

**Goal:** a working app and a report with *real* numbers and 4–5 real experiments. All code files start empty; each person fills their own.

## Who does what

| Who | Task |
|---|---|
| Rayan | `config/settings.py`, labels, features, `train.py`, `predict.py`, backend/API, `api.js`, report |
| Tamim | Download FD001, `loader.py`, split into 4 equal parts |
| Haneen | Logistic Regression, `evaluate.py` (+ ROC/AUC) |
| Jomana | Random Forest, `comparison.py` (+ ROC/AUC) |
| Remas | `metrics.py`, ROC/AUC figures, threshold experiments (+ helps on LR and RF) |
| Omar Tarek | Gradient Boosting |
| Abdelrahman | `index.html` + `app.js` (one page, three tabs) |
| Basouny | `style.css` + `charts.js` (no API) |

Details per person: `docs/Roles/`.

## Saturday: set the base (people can start in parallel)

- **Rayan** (by evening): `settings.py` and `label_generator.py`. They unblock the model people.
- **Tamim** (by 22:00): files downloaded, `loader.py` working, then the 4-part split.
- **Haneen / Jomana / Omar**: `build_model()` with default settings. Each one is small and needs no data to write.
- **Remas**: `metrics.py` with fake arrays (no dataset needed).
- **Abdelrahman / Basouny**: page skeleton, CSS and charts using **fake data**.

## Sunday: make it real, then experiments

- **Rayan**: `train.py` end to end on the real data (by noon), then backend + `api.js`.
- **Haneen / Jomana / Omar**: tune with grouped cross-validation; Haneen finishes `evaluate_model()`.
- **Remas + Haneen + Jomana**: ROC/AUC for all models, same split, same positive class.
- **Experiments for the report:**
  1. Raw sensors vs rolling features (Jomana)
  2. Window size 5 / 10 / 20 (Haneen)
  3. Label rule RUL ≤ 20 / 30 / 50 (Remas)
  4. Lower decision threshold to catch more failures (Remas)
  5. Feature importance (Jomana)
- **Abdelrahman**: swap fake data for the real API.

## Monday: freeze and polish

- Morning: bug fixes only. **Freeze at noon.**
- Retrain once on the final settings.
- Rayan: report and slides, using only numbers from `metrics.json`.
- Everyone: rehearse the demo (Predict tab: pick an engine, drag the slider, watch risk climb).
- Last hour: fresh clone, fresh venv, install, train, run. If that works, submit.

## Rules

1. Shared things (label rule, sensors, names) change in `config/settings.py` only, and tell the group.
2. One owner per file. Small PRs, merge fast.
3. No number in the report that is not in `metrics.json`.
4. If it is not done by Sunday night, cut it. Dashboard + Compare tab are enough.
