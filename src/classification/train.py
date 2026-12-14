# src/classification/train.py - Rayan

import json

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

from config import settings as S
from src.classification.evaluate import evaluate_model, grouped_cv_auc
from src.classification.label_generator import add_rul, add_test_rul, make_label
from src.classification.models import get_model
from src.data.feature_engineering import build_features, constant_sensors, feature_columns
from src.data.loader import load_raw


def _xy(df, cols, rul_threshold):
    return df[cols], make_label(df["RUL"], rul_threshold).astype(int).to_numpy()


def _last_cycle(df):
    return df.loc[df.groupby("engine_id")["cycle"].idxmax()]


def _slim(result):
    return {k: v for k, v in result.items() if k != "roc"}


def _importance(model, X_val, y_val, cols):
    clf = model.steps[-1][1]

    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        values = np.abs(clf.coef_[0])
    else:
        n = min(2000, len(X_val))
        sample = np.random.RandomState(S.RANDOM_STATE).choice(
            len(X_val), n, replace=False
        )
        values = permutation_importance(
            model,
            X_val.iloc[sample],
            y_val[sample],
            scoring="roc_auc",
            n_repeats=3,
            random_state=S.RANDOM_STATE,
        ).importances_mean

    pairs = sorted(zip(cols, values), key=lambda p: p[1], reverse=True)
    return [{"feature": f, "importance": float(v)} for f, v in pairs[:15]]


def main():
    S.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    S.PREPROCESSORS_DIR.mkdir(parents=True, exist_ok=True)
    S.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw, test_rul = load_raw()
    train_raw = add_rul(train_raw)
    test_raw = add_test_rul(test_raw, test_rul)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=S.VAL_FRACTION,
        random_state=S.RANDOM_STATE,
    )
    tr_idx, va_idx = next(splitter.split(train_raw, groups=train_raw["engine_id"]))
    train_df, val_df = train_raw.iloc[tr_idx], train_raw.iloc[va_idx]

    sensors = [
        s for s in S.SENSOR_COLUMNS
        if s not in constant_sensors(train_df, S.SENSOR_COLUMNS)
    ]
    cols = feature_columns(sensors)

    train_f = build_features(train_df, sensors, S.WINDOW)
    val_f = build_features(val_df, sensors, S.WINDOW)
    test_f = build_features(test_raw, sensors, S.WINDOW)
    test_last = _last_cycle(test_f)

    X_tr, y_tr = _xy(train_f, cols, S.RUL_THRESHOLD)
    X_va, y_va = _xy(val_f, cols, S.RUL_THRESHOLD)
    X_te, y_te = _xy(test_f, cols, S.RUL_THRESHOLD)
    X_tl, y_tl = _xy(test_last, cols, S.RUL_THRESHOLD)
    groups = train_f["engine_id"].to_numpy()

    results = {}
    for name in S.MODEL_NAMES:
        print(f"training {name} ...")
        model = get_model(name).fit(X_tr, y_tr)
        joblib.dump(model, S.MODELS_DIR / f"{name}.joblib")
        results[name] = {
            "validation": evaluate_model(model, X_va, y_va),
            "test": evaluate_model(model, X_te, y_te),
            "test_last_cycle": evaluate_model(model, X_tl, y_tl),
            "cv": grouped_cv_auc(
                get_model(name), X_tr, y_tr, groups, n_splits=S.CV_FOLDS
            ),
            "feature_importance": _importance(model, X_va, y_va, cols),
        }

    best = max(results, key=lambda n: results[n]["validation"]["auc"])

    sensitivity = {}
    for thr in S.THRESHOLD_SENSITIVITY:
        Xa, ya = _xy(train_f, cols, thr)
        Xv, yv = _xy(val_f, cols, thr)
        Xt, yt = _xy(test_f, cols, thr)
        m = get_model(best).fit(Xa, ya)
        sensitivity[str(thr)] = {
            "validation": _slim(evaluate_model(m, Xv, yv)),
            "test": _slim(evaluate_model(m, Xt, yt)),
        }

    metrics = {
        "config": {
            "rul_threshold": S.RUL_THRESHOLD,
            "window": S.WINDOW,
            "sensors": sensors,
            "n_features": len(cols),
            "random_state": S.RANDOM_STATE,
        },
        "dataset": {
            "train_engines": int(train_df["engine_id"].nunique()),
            "val_engines": int(val_df["engine_id"].nunique()),
            "test_engines": int(test_raw["engine_id"].nunique()),
            "train_rows": int(len(train_f)),
            "val_rows": int(len(val_f)),
            "test_rows": int(len(test_f)),
        },
        "best_model": best,
        "models": results,
        "threshold_sensitivity": sensitivity,
    }

    with open(S.METRICS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(S.PREPROCESSORS_DIR / "feature_config.json", "w") as f:
        json.dump(
            {
                "sensors": sensors,
                "window": S.WINDOW,
                "columns": cols,
                "rul_threshold": S.RUL_THRESHOLD,
            },
            f,
            indent=2,
        )

    print(f"done. best model on validation: {best}")


if __name__ == "__main__":
    main()