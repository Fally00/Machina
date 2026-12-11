# Omar Tarek — Backend

## Role

Own the Flask backend, API contracts, prediction services, and integration of the classification artifacts.

## Responsibilities

- Wire the Flask application and register API routes.
- Implement overview, classification prediction, models, metrics, and health routes.
- Validate incoming fields and return clear HTTP status codes and JSON errors.
- Load trained models and preprocessing objects through backend services.
- Keep API responses synchronized with frontend requirements and the model probability/label contract.

## Files and Structure

```text
Machina/
└── backend/
    ├── app.py                          # Omar Tarek: Flask application
    ├── routes/
    │   ├── overview.py                 # Omar Tarek: dashboard data
    │   ├── classification.py           # Omar Tarek: prediction endpoint
    │   ├── models.py                   # Omar Tarek: available models
    │   └── health.py                   # Omar Tarek: health endpoint
    ├── services/
    │   ├── prediction_service.py       # Omar Tarek: inference orchestration
    │   ├── model_service.py            # Omar Tarek + Rayan: model loading
    │   └── metrics_service.py          # Omar Tarek: evaluation data access
    └── schemas/
        └── request_schemas.py          # Omar Tarek: request validation
```

## Collaboration

- **Rayan:** Rayan helps with application wiring, health checks, and model service integration; Omar remains the backend owner.
- **Haneen:** Confirm model names, input feature order, probability output, and artifact paths.
- **Basouny and Abdelrahman:** Share request/response shapes and error behavior before frontend integration.
- **Remas and Tamim:** Confirm how metrics and ROC/AUC results are saved and exposed.