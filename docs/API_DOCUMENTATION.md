# API

Base URL `http://127.0.0.1:5000`. Errors are JSON: `{"error": "message"}`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | `{"status": "healthy"}` |
| GET | `/api/overview` | Dashboard summary: label rule, dataset sizes, best model |
| GET | `/api/models` | Model names, display labels, which are trained |
| GET | `/api/features` | Sensors the models need, window size, RUL threshold |
| GET | `/api/metrics` | Full `metrics.json` (all splits, ROC points, sensitivity, feature importance) |
| GET | `/api/engines` | Test engines available for the demo |
| GET | `/api/engines/<id>/trajectory?model=` | Risk probability at every cycle of one engine |
| POST | `/api/predict/risk` | Classify maintenance risk |

## POST /api/predict/risk

Two ways to call it.

**A. Demo engine from the test set**
```json
{ "model": "random_forest", "engine_id": 12, "up_to_cycle": 120 }
```
`model` defaults to `random_forest`. `up_to_cycle` is optional (pretend the engine is only that old).

**B. Your own readings** (oldest to newest, the last one is scored; rolling features use the earlier ones)
```json
{
  "model": "gradient_boosting",
  "cycles": [
    { "cycle": 119, "s_2": 642.1, "s_3": 1589.7, "...": "every sensor from /api/features" },
    { "cycle": 120, "s_2": 642.3, "s_3": 1590.1, "...": "..." }
  ]
}
```

**Response**
```json
{
  "model": "random_forest",
  "risk_label": "Approaching Maintenance",
  "probability": 0.87,
  "confidence": 0.87,
  "cycles_used": 120,
  "engine_id": 12, "cycle": 120, "true_rul": 18, "true_label": "Approaching Maintenance"
}
```
`probability` is P(Approaching Maintenance). The last four fields appear only in mode A.

## Status codes

| Code | Meaning |
|---|---|
| 200 | OK |
| 400 | Invalid request (unknown model, missing/non-numeric sensor, bad body) |
| 404 | Unknown engine/route, or models not trained yet |
| 503 | Dataset files missing in `data/raw/` |
| 500 | Unexpected error |

Validation lives in `src/utils/validation.py`.
