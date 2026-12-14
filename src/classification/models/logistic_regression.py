# src/classification/models/logistic_regression.py - Haneen

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import RANDOM_STATE


def build_model(C: float = 1.0, max_iter: int = 2000) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=max_iter,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )),
    ])