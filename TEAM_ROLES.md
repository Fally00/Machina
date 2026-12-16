# Team Roles

Rayan is team leader. **One owner per file.** If you need a change in someone else's file, ask them.

| Member | Owns | Files |
|---|---|---|
| [Rayan](docs/Roles/Rayan.md) | API + backend + everything left over (config, labels, features, training glue, prediction, report) | `config/`, `backend/`, `run.py`, `frontend/api.js`, `src/utils/`, `src/classification/{label_generator,train,predict}.py`, `src/classification/models/__init__.py`, `src/data/{preprocessing,feature_engineering}.py` |
| [Tamim](docs/Roles/Tamim.md) | Find the dataset, load it, split it into 4 equal parts | `src/data/loader.py`, `src/data/split_dataset.py` |
| [Haneen](docs/Roles/Haneen.md) | Logistic Regression + the evaluation runner (ROC/AUC team) | `src/classification/models/logistic_regression.py`, `src/classification/evaluate.py` |
| [Jomana](docs/Roles/Jomana.md) | Random Forest + model comparison (ROC/AUC team) | `src/classification/models/random_forest.py`, `src/evaluation/comparison.py` |
| [Remas](docs/Roles/Remas.md) | ROC/AUC + metric functions + figures (ROC/AUC team), helps on both LR and RF | `src/evaluation/metrics.py`, `reports/figures/` |
| [Omar Tarek](docs/Roles/Omar_Tarek.md) | Gradient Boosting | `src/classification/models/gradient_boosting.py` |
| [Abdelrahman](docs/Roles/Abdelrahman.md) | Frontend: pages and application logic | `frontend/index.html`, `frontend/predict.html`, `frontend/compare.html`, `frontend/app.js` |
| [Basouny](docs/Roles/Basouny.md) | Frontend support: styling and charts. **Never touches the API.** | `frontend/style.css`, `frontend/charts.js` |

## Who works on which algorithm

- **Logistic Regression** and **Random Forest** are shared by the three ROC/AUC people: Haneen leads LR, Jomana leads RF, Remas helps on both and makes sure both are evaluated the same way.
- **Gradient Boosting** is Omar's alone.
- ROC curve and AUC evaluation belongs to **Haneen + Jomana + Remas** together.

## Contracts (names only, so everyone can start now)

| Who | Exposes | Takes / returns |
|---|---|---|
| Model files (Haneen, Jomana, Omar) | `build_model()` | returns a scikit-learn `Pipeline` (scaler + classifier) with probabilities available |
| Remas `metrics.py` | `classification_metrics(y_true, y_prob)`, `roc_points(y_true, y_prob)` | `y_prob` = probability of the positive class (Approaching Maintenance) |
| Haneen `evaluate.py` | `evaluate_model(model, X, y)` | returns a dict of metrics + ROC points for any fitted model |
| Jomana `comparison.py` | `comparison_table(metrics)`, `best_model(metrics)` | reads `artifacts/metrics/metrics.json` |
| Tamim `split_dataset.py` | writes `data/processed/part_1.csv` … `part_4.csv` | engine-level split, 25 engines per part |
| Basouny `charts.js` | `drawRoc(data)`, `drawTrajectory(data)`, `drawSensitivity(data)`, `drawImportance(data)` | plain JS objects, **no fetching** |
| Rayan `api.js` | one function per endpoint in `docs/API_DOCUMENTATION.md` | Abdelrahman calls these, nobody else touches the file |

## Frontend (kept small on purpose)

One page, three tabs (Dashboard / Predict / Compare). 5 files instead of 13:

```text
frontend/
├── index.html    # Abdelrahman: the page and its 3 sections
├── app.js        # Abdelrahman: tab switching, filling tables, wiring buttons
├── style.css     # Basouny: look + responsive
├── charts.js     # Basouny: Plotly chart functions
└── api.js        # Rayan: all backend calls
```

## Shared rules

- Label rule, sensors and names live in `config/settings.py` (Rayan). Nobody hardcodes them.
- Split by **engine**, never by row. Fit scalers on training data only.
- Pick the model on **validation**, report **test** once.
- No number in the report that is not in `metrics.json`.
- Small PRs, merge fast, tell the group when a shared file changes.
