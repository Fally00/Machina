# API Documentation

## Base URL

The local Flask server is available at:

```text
http://127.0.0.1:5000
```

All API routes use the `/api` prefix.

## Response Format

Successful JSON responses should include a successful result object or a direct resource object. Error responses should return a JSON object containing an `error` field and the appropriate HTTP status code.

Example error:

```json
{
  "error": "Invalid prediction request"
}
```

## Endpoints

### Get Dashboard Overview

```http
GET /api/overview
```

Returns dashboard summary values, available prediction tasks, and general project statistics.

### Predict Maintenance Risk

```http
POST /api/predict/risk
```

Example request:

```json
{
  "model": "random_forest",
  "operational_settings": [0.0, 0.0, 100.0],
  "sensor_values": {
    "sensor_1": 518.67,
    "sensor_2": 642.15
  }
}
```

Example response:

```json
{
  "model": "random_forest",
  "risk_label": "Approaching Maintenance",
  "confidence": 0.87
}
```

### List Available Models

```http
GET /api/models
```

Returns the configured classification models.

Example response:

```json
{
  "classification": ["logistic_regression", "random_forest"]
}
```

### Get Model Metrics

```http
GET /api/metrics
```

Returns stored model evaluation results from `artifacts/metrics/`.

### Check API Health

```http
GET /api/health
```

Example response:

```json
{
  "status": "healthy"
}
```

## Validation Rules

The API should reject requests that:

- omit required fields;
- provide unknown model names;
- contain non-numeric sensor values;
- omit required sensor or operating-setting features;
- contain values outside configured validation bounds.

## Status Codes

| Code | Meaning |
|---|---|
| 200 | Successful request |
| 400 | Invalid request or validation failure |
| 404 | Resource or model not found |
| 500 | Unexpected server or model failure |

## Contract Requirements

Backend request and response names must remain synchronized with:

- backend route modules;
- backend request schemas;
- prediction services;
- frontend API JavaScript;
- model and preprocessing feature definitions.