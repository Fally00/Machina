# MACHINA — Predictive Maintenance Risk Classification

Machina predicts whether a turbofan engine is **Normal** or **Approaching Maintenance** from its sensor history (NASA C-MAPSS FD001), compares three classifiers, and shows everything in a small web dashboard.

> Academic prototype on simulated data. Not a certified maintenance system.

## The problem in one paragraph

Each engine runs until it fails. For every cycle we know its **remaining useful life (RUL)**. We label a cycle **Approaching Maintenance (1)** when `RUL <= 30`, otherwise **Normal (0)**, then learn that label from the sensors. Rule lives in `config/settings.py` (`RUL_THRESHOLD`).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

1. Download C-MAPSS from NASA's Prognostics Center data repository ("Turbofan Engine Degradation Simulation") and put **three** files in `data/raw/`:
   `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`
2. Train + evaluate (about 1–2 minutes):
   ```bash
   python -m src.classification.train
   ```
3. Run the app:
   ```bash
   python run.py        # http://127.0.0.1:5000
   ```

Different dataset folder? `set MACHINA_DATA_DIR=C:\path\to\folder` (Windows) / `export MACHINA_DATA_DIR=...` (Linux/Mac).

## What is inside

| Part | Where | What |
|---|---|---|
| Config / contract | `config/settings.py` | Label rule, features, split, model names, paths. **Change things here only.** |
| Data | `src/data/` | Loading, constant-sensor removal, engine-level split, rolling-window features |
| Models | `src/classification/` | Label generator, Logistic Regression / Random Forest / Gradient Boosting, train, evaluate, predict |
| Evaluation | `src/evaluation/` | Metrics, ROC/AUC, model comparison |
| Backend | `backend/` | Flask app, routes, services, validation |
| Frontend | `frontend/` | Dashboard, live prediction, model comparison (Plotly) |
| Outputs | `artifacts/`, `reports/` | Trained models + `metrics.json` (generated, not committed), figures/tables for the report |

## Algorithms

- **Logistic Regression**: linear baseline, interpretable, fast.
- **Random Forest**: many decision trees, handles non-linear sensor interactions, gives feature importance.
- **Gradient Boosting** (`HistGradientBoostingClassifier`): trees built sequentially to fix earlier mistakes; usually the strongest tabular model.

All three use `class_weight="balanced"` because *Approaching Maintenance* is the minority class.

## Pipeline rules (do not break these)

- Split by **engine**, never by row.
- Fit scalers/feature choices on **training engines only** (the Pipeline does it).
- Select the model on **validation**, report **test** once.
- Same `build_features()` for training and inference.
- Never write a performance number in the report that did not come from `metrics.json`.

## Docs

[Dataset](docs/DATASET.md) · [API](docs/API_DOCUMENTATION.md) · [Evaluation](docs/MODEL_EVALUATION.md) · [Architecture](docs/ARCHITECTURE.md) · [3-day plan](docs/PLAN_3_DAYS.md) · [Team roles](TEAM_ROLES.md)

Horus University — Machine Learning course.
