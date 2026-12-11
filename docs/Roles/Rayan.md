# Rayan — Team Leader

## Role

Lead coordination and integration, while assisting Omar Tarek with backend work and Remas with ROC/AUC evaluation.

## Responsibilities

- Set weekly priorities, check progress, and resolve ownership or integration conflicts.
- Help Omar connect model loading, API routes, and prediction services.
- Help Remas verify metric calculations, evaluation inputs, and interpretation of ROC/AUC results.
- Review shared API and model-input contracts before integration.
- Track that documentation and deliverables reflect completed work.

## Files and Structure

```text
Machina/
├── backend/
│   ├── app.py                         # Support Omar: application wiring
│   ├── routes/health.py               # Support Omar: health endpoint
│   └── services/
│       └── model_service.py           # Support Omar: model loading/integration
├── src/evaluation/
│   ├── metrics.py                     # Support Remas: metric review
│   └── comparison.py                  # Support Remas/Tamim: comparison review
└── TEAM_ROLES.md                      # Team coordination and ownership
```

## Collaboration

- **Omar Tarek:** Omar owns backend implementation; Rayan helps with application wiring, health checks, and model-service integration.
- **Remas:** Remas owns evaluation implementation; Rayan helps review ROC/AUC inputs, outputs, and interpretation.
- **All members:** Rayan checks dependencies and integration readiness without replacing each member's primary ownership.