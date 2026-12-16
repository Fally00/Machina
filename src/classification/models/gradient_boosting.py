"""Gradient Boosting model, grouped-CV tuning, and ROC evaluation (Omar Tarek).

Uses scikit-learn's HistGradientBoostingClassifier inside a StandardScaler
Pipeline with balanced class weights. Hyperparameters were selected via
5-fold GroupKFold cross-validation grouped by engine_id on the training split
only (zero engine leakage).
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import settings as S
from src.classification.evaluate import evaluate_model, grouped_cv_auc
from src.evaluation.metrics import classification_metrics, roc_points

# Grouped-CV hyperparameter search space (engine-level 5-fold GroupKFold).
LEARNING_RATE_GRID = (0.03, 0.05, 0.1)
MAX_ITER_GRID = (100, 150, 200, 300)
MAX_DEPTH_GRID = (2, 3, 4, 6)

# Tuned defaults selected on 5-fold grouped CV over the 80 training engines
# (CV ROC-AUC = 0.98961 +/- 0.00106; shallow trees prevent memorizing
# individual training engines' trajectories).
BEST_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_depth": 2,
    "min_samples_leaf": 20,
    "early_stopping": False,
}


def build_model(
    learning_rate: float = BEST_PARAMS["learning_rate"],
    max_iter: int = BEST_PARAMS["max_iter"],
    max_depth: int | None = BEST_PARAMS["max_depth"],
    min_samples_leaf: int = BEST_PARAMS["min_samples_leaf"],
    early_stopping: bool = BEST_PARAMS["early_stopping"],
) -> Pipeline:
    """Return a Pipeline of StandardScaler + HistGradientBoostingClassifier.

    ``early_stopping=False`` disables scikit-learn's internal random row-level
    10% validation split (triggered automatically when n_samples >= 10,000),
    keeping engine-level split integrity intact and making ``max_iter`` exact.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            early_stopping=early_stopping,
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
    min_samples_leaf: int = BEST_PARAMS["min_samples_leaf"],
):
    """Grouped CV (by engine) over learning rate, iterations, and depth.

    Runs strictly on training engines so validation and test engines are never
    seen during hyperparameter selection. Returns ``(best, all_results)``
    where ``all_results`` is sorted descending by ``auc_mean``.
    """
    results = []
    for lr, n_iter, depth in product(lr_grid, iter_grid, depth_grid):
        cv = grouped_cv_auc(
            build_model(
                learning_rate=lr,
                max_iter=n_iter,
                max_depth=depth,
                min_samples_leaf=min_samples_leaf,
            ),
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
            "folds": cv["folds"],
        })
    results.sort(key=lambda r: r["auc_mean"], reverse=True)
    return results[0], results


def fit_best(X_train, y_train, best: dict | None = None) -> Pipeline:
    """Fit a fresh Gradient Boosting Pipeline using tuned hyperparameters."""
    params = best or BEST_PARAMS
    model = build_model(
        learning_rate=params["learning_rate"],
        max_iter=params["max_iter"],
        max_depth=params["max_depth"],
        min_samples_leaf=params.get("min_samples_leaf", BEST_PARAMS["min_samples_leaf"]),
    )
    return model.fit(X_train, y_train)


def evaluate_gradient_boosting(
    model: Pipeline,
    X,
    y,
    threshold: float = S.DECISION_THRESHOLD,
) -> dict:
    """Evaluate a fitted Gradient Boosting model using Haneen's evaluate_model()."""
    return evaluate_model(model, X, y, threshold=threshold)


def plot_roc_curve(
    splits: dict[str, tuple],
    output_path: Path | str | None = None,
    title: str = "Gradient Boosting (HistGB) — ROC Curve (FD001)",
) -> Path:
    """Plot ROC curves using Remas's ``roc_points()`` and save to PNG.

    ``splits`` maps a split label (e.g. ``"Validation"``, ``"Test"``) to a
    ``(y_true, y_prob)`` tuple where ``y_prob`` is the positive-class
    (Approaching Maintenance) probability.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path) if output_path is not None else (
        S.FIGURES_DIR / "gradient_boosting_roc.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    colors = ("#4F46E5", "#DC2626", "#059669")
    for idx, (label, (y_true, y_prob)) in enumerate(splits.items()):
        roc = roc_points(y_true, y_prob)
        auc_score = classification_metrics(y_true, y_prob)["auc"]
        ax.plot(
            roc["fpr"],
            roc["tpr"],
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{label} (AUC = {auc_score:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.2, color="#9CA3AF", label="Random (AUC = 0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (False Alarms)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _positive_probs(model: Pipeline, X):
    pos_idx = list(model.classes_).index(S.LABEL_POSITIVE)
    return model.predict_proba(X)[:, pos_idx]


def run_gradient_boosting_experiment(
    tune: bool = True,
    figure_path: Path | str | None = None,
) -> dict:
    """Run leak-free tuning, evaluation, and ROC plotting for Gradient Boosting."""
    from src.classification.label_generator import (
        add_test_labels,
        add_train_labels,
        rul_to_label,
    )
    from src.data.feature_engineering import build_features, feature_columns
    from src.data.loader import load_raw
    from src.data.preprocessing import select_active_sensors, split_train_validation

    train_raw, test_raw, test_rul = load_raw()
    train_labeled = add_train_labels(train_raw, threshold=S.RUL_THRESHOLD)
    test_labeled = add_test_labels(test_raw, test_rul, threshold=S.RUL_THRESHOLD)

    train_df, val_df = split_train_validation(
        train_labeled,
        val_size=S.VALIDATION_SIZE,
        random_state=S.RANDOM_STATE,
    )
    kept_sensors, _ = select_active_sensors(train_df, S.SENSOR_COLUMNS)
    cols = feature_columns(kept_sensors, use_rolling=S.USE_ROLLING_FEATURES)

    train_f = build_features(train_df, kept_sensors, S.WINDOW, S.USE_ROLLING_FEATURES)
    val_f = build_features(val_df, kept_sensors, S.WINDOW, S.USE_ROLLING_FEATURES)
    test_f = build_features(test_labeled, kept_sensors, S.WINDOW, S.USE_ROLLING_FEATURES)
    last_idx = test_f.groupby(S.ENGINE_COLUMN)[S.CYCLE_COLUMN].idxmax()
    test_last = test_f.loc[last_idx].sort_values(S.ENGINE_COLUMN).reset_index(drop=True)

    X_tr = train_f[cols]
    y_tr = rul_to_label(train_f[S.RUL_COLUMN], threshold=S.RUL_THRESHOLD).astype(int).to_numpy()
    groups = train_f[S.GROUP_COLUMN].to_numpy()

    X_va = val_f[cols]
    y_va = rul_to_label(val_f[S.RUL_COLUMN], threshold=S.RUL_THRESHOLD).astype(int).to_numpy()
    X_te = test_f[cols]
    y_te = rul_to_label(test_f[S.RUL_COLUMN], threshold=S.RUL_THRESHOLD).astype(int).to_numpy()
    X_tl = test_last[cols]
    y_tl = rul_to_label(test_last[S.RUL_COLUMN], threshold=S.RUL_THRESHOLD).astype(int).to_numpy()

    if tune:
        best, cv_grid = tune_gradient_boosting(X_tr, y_tr, groups)
    else:
        cv = grouped_cv_auc(build_model(), X_tr, y_tr, groups, n_splits=S.CV_FOLDS)
        best = {**BEST_PARAMS, "auc_mean": cv["auc_mean"], "auc_std": cv["auc_std"], "folds": cv["folds"]}
        cv_grid = [best]

    model = fit_best(X_tr, y_tr, best)
    val_metrics = evaluate_gradient_boosting(model, X_va, y_va)
    test_metrics = evaluate_gradient_boosting(model, X_te, y_te)
    test_last_metrics = evaluate_gradient_boosting(model, X_tl, y_tl)

    roc_path = plot_roc_curve(
        {
            "Validation (20 engines)": (y_va, _positive_probs(model, X_va)),
            "Test — all cycles (100 engines)": (y_te, _positive_probs(model, X_te)),
            "Test — last cycle (100 engines)": (y_tl, _positive_probs(model, X_tl)),
        },
        output_path=figure_path,
    )

    return {
        "best_params": best,
        "cv_results": cv_grid,
        "validation": val_metrics,
        "test": test_metrics,
        "test_last_cycle": test_last_metrics,
        "roc_figure": str(roc_path),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tune, evaluate, and plot Gradient Boosting.")
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip grid search and evaluate the tuned BEST_PARAMS directly.",
    )
    args = parser.parse_args()

    out = run_gradient_boosting_experiment(tune=not args.no_tune)
    best = out["best_params"]
    print(
        f"Best grouped {S.CV_FOLDS}-fold CV params: "
        f"learning_rate={best['learning_rate']}, max_iter={best['max_iter']}, "
        f"max_depth={best['max_depth']} -> "
        f"CV AUC = {best['auc_mean']:.5f} +/- {best['auc_std']:.5f}"
    )
    for split in ("validation", "test", "test_last_cycle"):
        m = out[split]
        print(
            f"  {split:<16} AUC={m['auc']:.4f}  Prec={m['precision']:.4f}  "
            f"Rec={m['recall']:.4f}  F1={m['f1']:.4f}  Acc={m['accuracy']:.4f}  "
            f"CM={m['confusion']}"
        )
    print(f"ROC figure saved to: {out['roc_figure']}")
