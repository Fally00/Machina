# Architecture

```
raw files ──► loader ──► labels (RUL) ──► 4-part engine split ──► drop constant sensors
                                                                      │
                                                      rolling features (mean/std, window 10)
                                                                      │
                          build_model() x3 (Logistic Regression | Random Forest | Gradient Boosting)
                                                                      │  train.py
              artifacts/models/*.joblib  +  preprocessors/feature_config.json  +  metrics/metrics.json
                                                                      │
                          predict.py ◄── Flask services ◄── routes ◄── frontend/api.js ◄── app.js + charts.js
```

## Layout

```
Machina/
├── config/settings.py            # single source of truth (label rule, features, names, paths)
├── data/{raw,processed}/         # processed = part_1..4.csv from Tamim
├── src/
│   ├── data/                     # loader, split_dataset, preprocessing, feature_engineering
│   ├── classification/
│   │   ├── label_generator.py  train.py  predict.py  evaluate.py
│   │   └── models/               # one file per algorithm
│   │       ├── __init__.py             # Rayan: registry
│   │       ├── logistic_regression.py  # Haneen
│   │       ├── random_forest.py        # Jomana
│   │       └── gradient_boosting.py    # Omar Tarek
│   ├── evaluation/               # metrics (Remas), comparison (Jomana)
│   └── utils/                    # errors, paths, validation
├── backend/                      # Flask: app.py, routes.py, metrics.py (Rayan)
├── frontend/                     # Dashboard, Predict, Compare static web app
│   ├── index.html  predict.html  compare.html  app.js  # Abdelrahman
│   ├── style.css  charts.js                            # Basouny
│   └── api.js                                          # Rayan
├── artifacts/                    # generated: models, preprocessors, metrics
├── reports/{figures,results}/
└── run.py
```

## Contracts between modules

- `config/settings.py` owns names and rules. Nobody hardcodes the label threshold, a sensor list or an artifact name.
- Every model file exposes `build_model()` returning a scikit-learn Pipeline.
- `metrics.json` (written by `train.py`) is what `/api/metrics`, the comparison table and the frontend read.
- `charts.js` only draws. It never fetches. `api.js` only fetches. It never draws.
