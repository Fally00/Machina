## Project Structure

```
Machina/
│
├── README.md
├── requirements.txt
├── .gitignore
├── run.py
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── README.md
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   ├── preprocessing.py
│   │   ├── feature_engineering.py
│   │   └── label_generator.py
│   │
│   ├── classification/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   ├── models.py
│   │   └── label_generator.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── comparison.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── paths.py
│       └── validation.py
│
├── backend/
│   ├── __init__.py
│   ├── app.py
│   │
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── overview.py
│   │   ├── classification.py
│   │   ├── models.py
│   │   └── health.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── prediction_service.py
│   │   ├── model_service.py
│   │   └── metrics_service.py
│   │
│   └── schemas/
│       ├── __init__.py
│       └── request_schemas.py
│
├── frontend/
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html
│   │   ├── classification.html
│   │   ├── comparison.html
│   │   └── about.html
│   │
│   └── static/
│       ├── css/
│       │   ├── style.css
│       │   ├── dashboard.css
│       │   └── responsive.css
│       │
│       ├── js/
│       │   ├── main.js
│       │   ├── api.js
│       │   ├── dashboard.js
│       │   ├── classification.js
│       │   └── comparison.js
│       │
│       └── assets/
│           ├── images/
│           └── icons/
│
├── artifacts/
│   ├── models/
│   │   └── classification/
│   │       └── .gitkeep
│   │
│   ├── preprocessors/
│   │   └── .gitkeep
│   │
│   └── metrics/
│       └── .gitkeep
│
├── docs/
│   ├── PROJECT_OVERVIEW.md
│   ├── DATASET.md
│   ├── API_DOCUMENTATION.md
│   ├── MODEL_EVALUATION.md
│   └── TEAM_ROLES.md
│
└── reports/
    ├── figures/
    └── results/
