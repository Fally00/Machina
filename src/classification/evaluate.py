# src/classification/evaluate.py - Haneen

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.evaluation.metrics import classification_metrics, roc_points


def _positive_probabilities(model, X):
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba.")

    classes = np.asarray(getattr(model, "classes_", [0, 1]))
    idx = np.where(classes == 1)[0]

    if len(idx) != 1:
        raise ValueError("Model must contain class 1.")

    probs = np.asarray(model.predict_proba(X), dtype=float)

    if probs.ndim != 2 or probs.shape[1] != len(classes):
        raise ValueError("predict_proba returned an unexpected shape.")

    return probs[:, idx[0]]


def evaluate_model(model, X, y, threshold=0.5):
    y_true = np.asarray(y).reshape(-1).astype(int)

    if len(X) != len(y_true):
        raise ValueError("X and y must have the same number of samples.")

    y_prob = _positive_probabilities(model, X)

    result = classification_metrics(y_true, y_prob, threshold=threshold)
    result["roc"] = roc_points(y_true, y_prob)
    return result


def grouped_cv_auc(model, X, y, groups, n_splits=5):
    y = np.asarray(y).reshape(-1).astype(int)
    groups = np.asarray(groups).reshape(-1)

    if not (len(X) == len(y) == len(groups)):
        raise ValueError("X, y, and groups must have the same length.")

    if n_splits < 2 or n_splits > len(np.unique(groups)):
        raise ValueError("n_splits must be >= 2 and <= number of unique groups.")

    take = (
        (lambda a, i: a.iloc[i])
        if hasattr(X, "iloc")
        else (lambda a, i: a[i])
    )

    scores = []
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = clone(model).fit(take(X, tr), y[tr])
        prob = _positive_probabilities(m, take(X, va))
        scores.append(float(roc_auc_score(y[va], prob)))

    return {
        "auc_mean": float(np.mean(scores)),
        "auc_std": float(np.std(scores)),
        "folds": scores,
    }