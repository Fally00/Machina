# MACHINA

## Predictive Maintenance Risk Classification

Machina is a machine learning application that predicts maintenance risk for industrial machinery using historical sensor data.

The system combines:

- **Classification:** Identifies whether equipment is normal or approaching a maintenance threshold.
- **Model evaluation:** Compares classification performance using ROC curves and AUC scores.
- **Web interface:** Displays predictions, model results, and visualizations.

---

## Models

### Classification

- Logistic Regression
- Random Forest Classifier

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC curve
- AUC score

The classification task uses two classes:

- Approaching Maintenance
- Normal

The maintenance label and threshold are project-defined and must be documented consistently.

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Backend | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Machine learning | Scikit-learn |
| Data processing | Pandas, NumPy |
| Visualization | Plotly.js |
| Model serialization | Joblib |

---

## Dataset

Machina uses the NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset, initially using the FD001 subset.

Place the original files in `data/raw/`:

```text
data/raw/
├── train_FD001.txt
└── test_FD001.txt
```

Do not commit the original dataset unless its distribution terms and repository policy have been checked.

See [docs/DATASET.md](docs/DATASET.md) for dataset preparation and processing details.

---

## Repository Structure

```text
Machina/
├── config/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   ├── classification/
│   ├── evaluation/
│   └── utils/
├── backend/
│   ├── routes/
│   ├── services/
│   └── schemas/
├── frontend/
│   ├── templates/
│   └── static/
├── artifacts/
│   ├── models/
│   ├── preprocessors/
│   └── metrics/
├── docs/
├── reports/
├── requirements.txt
├── run.py
└── README.md
```

---

## Installation

Requirements:

- Python 3.12 or newer
- Git
- pip
- A modern web browser

```bash
git clone https://github.com/YOUR_USERNAME/Machina.git
cd Machina
python -m venv .venv
```

Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

Run the pipelines from the repository root:

```bash
python -m src.classification.train
```

Trained models and preprocessing objects should be stored under `artifacts/`.

Training requirements:

- Split training and validation data by engine ID.
- Fit preprocessing transformations using training data only.
- Apply the same fitted transformations during inference.
- Keep the maintenance-risk label and feature preprocessing consistent.
- Document selected features and model parameters.

---

## Running the Application

```bash
python run.py
```

Open `http://127.0.0.1:5000`.

---

## API Overview

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/overview` | Dashboard statistics |
| POST | `/api/predict/risk` | Classify maintenance risk |
| GET | `/api/models` | Retrieve available algorithms |
| GET | `/api/metrics` | Retrieve model evaluation results |
| GET | `/api/health` | Check API availability |

Detailed formats will be documented in [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md).

---

## Team Organization

- Classification label generation
- Classification preprocessing
- Logistic Regression and Random Forest Classifier
- Classification evaluation, ROC curves, AUC scores, and prediction pipeline

### Shared Responsibilities

- Data processing
- Backend API integration
- Frontend development
- Model artifact integration
- Documentation and presentation

---

## Project Information

- **Domain:** Machine Learning / Predictive Analytics
- **Dataset:** NASA C-MAPSS FD001
- **Core task:** Maintenance risk classification
- **Team size:** 8 members
- **Development duration:** 2 weeks
- **Institution:** Horus University

Machina is an academic prototype. Predictions are based on simulated engine degradation data and must not replace professional inspection or certified maintenance procedures.

---

*Machina — Predict degradation. Estimate remaining life. Make maintenance smarter.*
