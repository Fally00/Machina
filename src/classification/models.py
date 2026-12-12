"""Model definitions. Every model is a Pipeline so the scaler is fitted on the
training fold only and automatically reused at inference."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import settings as S


def get_models(random_state: int = S.RANDOM_STATE) -> dict:
    # class_weight="balanced": "approaching maintenance" is the minority class,
    # and missing a failing engine is worse than a false alarm.
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=random_state)),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                           class_weight="balanced", n_jobs=-1,
                                           random_state=random_state)),
        ]),
        "gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                   max_depth=6, class_weight="balanced",
                                                   random_state=random_state)),
        ]),
    }
