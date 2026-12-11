# Abdelrahman — Frontend

## Role

Own the web interface pages, visual presentation, and user flow for classification and model comparison.

## Responsibilities

- Build and maintain dashboard, classification, comparison, and about pages.
- Display prediction results, class labels, model metrics, and ROC/AUC comparisons clearly.
- Keep shared styling consistent and usable at desktop and mobile sizes.
- Handle loading, empty, and error states in the interface.
- Coordinate expected API responses with Omar Tarek and frontend requests with Basouny.

## Files and Structure

```text
Machina/
└── frontend/
    ├── pages/
    │   ├── base.html                  # Abdelrahman: shared page layout
    │   ├── index.html                 # Abdelrahman: dashboard
    │   ├── classification.html        # Abdelrahman: prediction page
    │   ├── comparison.html            # Abdelrahman: model comparison
    │   └── about.html                 # Abdelrahman: project information
    ├── css/
    │   ├── style.css                  # Abdelrahman: shared styling
    │   └── dashboard.css              # Abdelrahman: dashboard and charts
    └── js/
        ├── main.js                    # Abdelrahman: shared page behavior
        ├── dashboard.js               # Abdelrahman: dashboard interactions
        ├── classification.js          # Abdelrahman: prediction interactions
        └── comparison.js              # Abdelrahman: metrics/ROC display
```

## Collaboration

- **Basouny:** Basouny helps with responsive styles and API requests in `frontend/js/api.js`; Abdelrahman owns page and visual integration.
- **Omar Tarek:** Agree on endpoint contracts and render API errors rather than silently hiding them.
- **Remas and Tamim:** Use their verified metric and ROC/AUC formats for comparison displays.