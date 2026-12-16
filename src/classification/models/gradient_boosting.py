"""Gradient Boosting model and grouped-CV tuning (Omar Tarek)."""
from __future__ import annotations

from itertools import product

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import settings as S
from src.classification.evaluate import grouped_cv_auc

LEARNING_RATE_GRID = (0.03, 0.05, 0.1)
MAX_ITER_GRID = (150, 200, 300)
MAX_DEPTH_GRID = (4, 6, 8)


def build_model(
    learning_rate: float = 0.05,
    max_iter: int = 200,
    max_depth: int | None = 6,
    min_samples_leaf: int = 20,
) -> Pipeline:
    """Pipeline = StandardScaler + HistGradientBoostingClassifier (balanced weights)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=S.RANDOM_STATE,
        )),
    ])


def tune_gradient_boosting(
    X_train,
    y_train,
    engine_ids,
    lr_grid=LEARNING_RATE_GRID,
    iter_grid=MAX_ITER_GRID,
    depth_grid=MAX_DEPTH_GRID,
):
    """Grouped CV (by engine) over learning rate, iterations, and depth."""
    results = []
    for lr, n_iter, depth in product(lr_grid, iter_grid, depth_grid):
        cv = grouped_cv_auc(
            build_model(learning_rate=lr, max_iter=n_iter, max_depth=depth),
            X_train,
            y_train,
            engine_ids,
            n_splits=S.CV_FOLDS,
        )
        results.append({
            "learning_rate": lr,
            "max_iter": n_iter,
            "max_depth": depth,
            "auc_mean": cv["auc_mean"],
            "auc_std": cv["auc_std"],
        })
    best = max(results, key=lambda r: r["auc_mean"])
    return best, results
