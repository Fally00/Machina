"""Random Forest model, tuning, feature importance and ablation (Jomana)."""
from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import settings as S
from src.classification.evaluate import evaluate_model, grouped_cv_auc

N_TREES = 200
DEPTH_GRID = (6, 10, 15, None)
MIN_LEAF_GRID = (1, 5, 20)

# What each C-MAPSS sensor measures (one line each, for the report).
SENSOR_DESCRIPTIONS = {
    "s_1": "Total temperature at fan inlet",
    "s_2": "Total temperature at LPC outlet",
    "s_3": "Total temperature at HPC outlet",
    "s_4": "Total temperature at LPT outlet",
    "s_5": "Pressure at fan inlet",
    "s_6": "Total pressure in bypass duct",
    "s_7": "Total pressure at HPC outlet",
    "s_8": "Physical fan speed",
    "s_9": "Physical core speed",
    "s_10": "Engine pressure ratio",
    "s_11": "Static pressure at HPC outlet",
    "s_12": "Ratio of fuel flow to static pressure at HPC outlet",
    "s_13": "Corrected fan speed",
    "s_14": "Corrected core speed",
    "s_15": "Bypass ratio",
    "s_16": "Burner fuel-air ratio",
    "s_17": "Bleed enthalpy",
    "s_18": "Demanded fan speed",
    "s_19": "Demanded corrected fan speed",
    "s_20": "HPT coolant bleed",
    "s_21": "LPT coolant bleed",
    "cycle": "Operating cycle count of the engine",
}


def build_model(max_depth=None, min_samples_leaf=1):
    """Pipeline = StandardScaler + RandomForest (200 trees, balanced weights)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            n_jobs=-1,
            random_state=S.RANDOM_STATE,
        )),
    ])


def tune_random_forest(X_train, y_train, engine_ids,
                       depth_grid=DEPTH_GRID, leaf_grid=MIN_LEAF_GRID):
    """Grouped CV (by engine) over depth and min leaf size, on TRAINING data only.

    Returns (best, all_results). best holds the chosen values and their
    mean CV AUC: write these down for the report.
    """
    results = []
    for depth, leaf in product(depth_grid, leaf_grid):
        cv = grouped_cv_auc(build_model(depth, leaf), X_train, y_train,
                            engine_ids, n_splits=S.CV_FOLDS)
        results.append({
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "auc_mean": cv["auc_mean"],
            "auc_std": cv["auc_std"],
        })
    best = max(results, key=lambda r: r["auc_mean"])
    return best, results


def fit_best(X_train, y_train, best):
    """Fit the final Random Forest with the tuned values."""
    model = build_model(best["max_depth"], best["min_samples_leaf"])
    return model.fit(X_train, y_train)


def describe_feature(name):
    """'s_11_mean' -> 'Static pressure at HPC outlet (rolling mean)'."""
    base, kind = name, ""
    if name.endswith(S.ROLLING_MEAN_SUFFIX):
        base, kind = name[: -len(S.ROLLING_MEAN_SUFFIX)], " (rolling mean)"
    elif name.endswith(S.ROLLING_STD_SUFFIX):
        base, kind = name[: -len(S.ROLLING_STD_SUFFIX)], " (rolling std)"
    return SENSOR_DESCRIPTIONS.get(base, "Unknown feature") + kind


def top_features(model, feature_names, n=15):
    """Top-n features by importance, each with a one-line description."""
    rf = model.named_steps["rf"]
    df = pd.DataFrame({
        "feature": list(feature_names),
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).head(n)
    df["what_it_is"] = df["feature"].map(describe_feature)
    return df.reset_index(drop=True)


def ablation_experiment(raw_cols, all_cols, X_train, y_train, engine_ids,
                        X_val, y_val, best):
    """Raw sensors only vs raw + rolling features, same tuned RF, same split.

    raw_cols: columns of the raw-sensor feature set.
    all_cols: columns of raw + rolling mean/std.
    X_train / X_val: DataFrames that contain at least all_cols.
    Returns a DataFrame with grouped-CV AUC (train) and validation metrics.
    """
    rows = []
    for label, cols in (("raw sensors only", list(raw_cols)),
                        ("raw + rolling features", list(all_cols))):
        model = build_model(best["max_depth"], best["min_samples_leaf"])
        cv = grouped_cv_auc(model, X_train[cols], y_train, engine_ids,
                            n_splits=S.CV_FOLDS)
        fitted = build_model(best["max_depth"], best["min_samples_leaf"]) \
            .fit(X_train[cols], y_train)
        val = evaluate_model(fitted, X_val[cols], y_val)
        rows.append({
            "feature_set": label,
            "n_features": len(cols),
            "cv_auc_mean": cv["auc_mean"],
            "cv_auc_std": cv["auc_std"],
            "val_auc": val["auc"],
            "val_precision": val["precision"],
            "val_recall": val["recall"],
            "val_f1": val["f1"],
        })
    return pd.DataFrame(rows)
