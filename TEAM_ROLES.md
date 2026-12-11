# Team Roles

Rayan is the team leader. Each member has a primary area and a defined collaboration partner so shared files and interfaces stay coordinated.

| Member | Primary responsibility | Collaboration |
|---|---|---|
| [Rayan](docs/Roles/Rayan.md) | Team leadership and backend integration support | Helps Omar Tarek with backend; helps Remas with evaluation |
| [Basouny](docs/Roles/Basouny.md) | Frontend support and API-to-UI integration | Helps Abdelrahman |
| [Remas](docs/Roles/Remas.md) | ROC curve and AUC evaluation | Gets evaluation support from Rayan; coordinates reports with Tamim |
| [Jomana](docs/Roles/Jomana.md) | Dataset preparation, feature processing, and risk labels | Works jointly with Haneen |
| [Haneen](docs/Roles/Haneen.md) | Classification models and prediction pipeline | Works jointly with Jomana |
| [Abdelrahman](docs/Roles/Abdelrahman.md) | Frontend pages and visual presentation | Gets frontend support from Basouny |
| [Omar Tarek](docs/Roles/Omar_Tarek.md) | Backend API and prediction services | Gets backend integration support from Rayan |
| [Tamim](docs/Roles/Tamim.md) | Model comparison and final evaluation reporting | Coordinates ROC/AUC results with Remas |

## Ownership Tree

The names mark primary owners; collaboration partners are noted in the individual role files.

```text
Machina/
├── src/
│   ├── data/                              # Jomana; Haneen supports
│   ├── classification/                    # Haneen; Jomana supports labels
│   └── evaluation/                        # Remas; Rayan supports, Tamim reports
├── backend/
│   ├── app.py                             # Omar Tarek; Rayan supports
│   ├── routes/                            # Omar Tarek
│   ├── services/                          # Omar Tarek; Rayan supports model service
│   └── schemas/                           # Omar Tarek
├── frontend/
│   ├── pages/                             # Abdelrahman; Basouny supports
│   ├── css/                               # Abdelrahman; Basouny supports responsive UI
│   └── js/                                # Abdelrahman; Basouny supports API integration
├── artifacts/metrics/                     # Remas; Tamim supports reporting
├── reports/                               # Tamim; Remas supplies evaluation results
└── docs/Roles/                            # Each member maintains their own role file
```

## Shared Responsibilities

- Keep the feature schema, label definition, and model input columns consistent.
- Use engine-level data splits and avoid fitting preprocessing on validation or test data.
- Agree on model/artifact names before backend integration.
- Coordinate changes to shared files with their listed collaborators.
- Record measured ROC/AUC results; do not invent or estimate performance values.
- Keep project documentation and final presentation aligned with the implementation.
