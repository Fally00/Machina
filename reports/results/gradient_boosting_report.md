# Gradient Boosting (HistGradientBoostingClassifier) — Report Section & Tuning Summary

**Owner:** Omar Tarek  
**Code:** `src/classification/models/gradient_boosting.py`  
**Figure:** `reports/figures/gradient_boosting_roc.png`  
**Source of numbers:** `artifacts/metrics/metrics.json` (NASA C-MAPSS FD001, 80/20 engine-level split, 46 features with 10-cycle causal rolling mean/std, label rule `RUL <= 30`, decision threshold `0.50`).

---

## 1. Report Explanation (Ready to Paste)

**How Gradient Boosting works:** Unlike a single decision tree, Gradient Boosting builds an ensemble of shallow decision trees *sequentially*. Each new tree is trained on the negative gradient of the log-loss (the residual errors) left behind by all previous trees combined, and its predictions are added to the running score scaled by a small `learning_rate`. We use scikit-learn's `HistGradientBoostingClassifier`, which bins continuous sensor values into histograms for fast split finding, wrapped inside a `StandardScaler` `Pipeline` with `class_weight="balanced"` so the minority *Approaching Maintenance* cycles (`RUL <= 30`, ~15% of training rows) are properly weighted.

**How it differs from Random Forest:** Random Forest trains 200 deep trees *independently in parallel* on bootstrap samples and averages their votes to reduce **variance**. Gradient Boosting trains shallow trees *one after another*, where every tree explicitly corrects the mistakes of the prior ensemble to reduce **bias** while relying on small learning rates and tight tree depth (`max_depth=2`) to control overfitting.

**Did it win here?** By our pre-agreed selection rule (highest **validation ROC-AUC**), **Random Forest won narrowly** (`0.9906` validation AUC and `0.9902` test AUC vs. Gradient Boosting's `0.9897` validation AUC and `0.9886` test AUC). On FD001, after dropping the 6 constant sensors and adding 10-cycle rolling means and standard deviations, engine degradation is smooth and nearly monotonic—leaving limited non-linear residual structure for boosting to beat a well-regularized Random Forest on overall AUC. However, tuned Gradient Boosting delivered the **highest Recall across every split** (`0.9613` validation, `0.8343` test all-cycles, and `0.8800` test last-cycle—catching 22 of 25 near-failure test engines vs. 20 of 25 for Random Forest) and achieved the **highest Test Last-Cycle ROC-AUC (`0.9835` vs. `0.9819`)**, trading slightly lower precision (`0.5358` vs. `0.6397` on all test cycles) for fewer missed failures.

---

## 2. Grouped 5-Fold Cross-Validation Tuning (Training Engines Only)

Tuning was run strictly on the 80 training engines (`16,561` rows, 46 features) using `GroupKFold(n_splits=5)` grouped by `engine_id` (`src/classification/evaluate.py:grouped_cv_auc`), with `early_stopping=False` to avoid scikit-learn's internal random row-level validation split.

- **Grid searched:** `learning_rate ∈ {0.03, 0.05, 0.1}`, `max_iter ∈ {100, 150, 200, 300}`, `max_depth ∈ {2, 3, 4, 6}`, `min_samples_leaf=20`, `class_weight="balanced"`.
- **Chosen parameters:** `learning_rate=0.05`, `max_iter=200`, `max_depth=2`, `min_samples_leaf=20`, `early_stopping=False`.
- **Best 5-fold Grouped CV ROC-AUC:** **`0.98961 ± 0.00106`** (folds: `0.98931, 0.99028, 0.99056, 0.98765, 0.99024`).

| Best Config per Depth (`min_samples_leaf=20`) | `learning_rate` | `max_iter` | `max_depth` | 5-Fold Grouped CV AUC |
|---|---:|---:|---:|---:|
| **Selected (shallow, pairwise interactions)** | **0.05** | **200** | **2** | **0.98961 ± 0.00106** |
| Runner-up depth 3 | 0.05 | 150 | 3 | 0.98936 ± 0.00112 |
| Runner-up depth 4 | 0.05 | 150 | 4 | 0.98889 ± 0.00144 |
| Baseline untuned depth 6 (`early_stopping="auto"`) | 0.05 | 200 | 6 | 0.98820 ± 0.00208 |

*Key takeaway:* Shallower trees (`max_depth=2`) consistently outperformed deeper trees on unseen engines because they prevent sequential boosting iterations from memorizing engine-specific sensor noise.

---

## 3. Verified Model Comparison (`artifacts/metrics/metrics.json`)

| Model | 5-Fold CV AUC | Val AUC | Val Recall | Test AUC | Test Precision | Test Recall | Test F1 | Test Last-Cycle AUC | Test Last-Cycle Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** *(Selected on Val AUC)* | 0.9890 ± 0.0020 | **0.9906** | 0.9355 | **0.9902** | **0.6397** | 0.7861 | **0.7054** | 0.9819 | 0.8000 |
| **Gradient Boosting (HistGB, tuned)** | 0.9896 ± 0.0011 | 0.9897 | **0.9613** | 0.9886 | 0.5358 | **0.8343** | 0.6525 | **0.9835** | **0.8800** |
| **Logistic Regression** | **0.9903 ± 0.0010** | 0.9897 | 0.9516 | 0.9872 | 0.5844 | 0.8133 | 0.6801 | 0.9760 | **0.8800** |

### Gradient Boosting Confusion Matrices (`threshold = 0.50`)

- **Validation (20 engines, 4,070 cycles):** `TN = 3,172`, `FP = 278`, `FN = 24`, `TP = 596`
- **Test — all cycles (100 engines, 13,096 cycles):** `TN = 12,524`, `FP = 240`, `FN = 55`, `TP = 277`
- **Test — last cycle (100 engines, 100 rows):** `TN = 70`, `FP = 5`, `FN = 3`, `TP = 22`
