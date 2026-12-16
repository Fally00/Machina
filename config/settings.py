"""Machina settings: the single source of truth for the label rule, the columns,
the features, the split, the model names and the paths.

Everyone imports these names (`from config import settings as S`) and nobody
hardcodes them. Plain constants only, no logic, and nothing here imports src/.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
# MACHINA_DATA_DIR replaces data/raw when the dataset lives somewhere else (README).
RAW_DIR = Path(os.environ.get("MACHINA_DATA_DIR") or DATA_DIR / "raw")
PROCESSED_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models" / "classification"  # one .joblib per model
PREPROCESSORS_DIR = ARTIFACTS_DIR / "preprocessors"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FEATURE_CONFIG_FILE = PREPROCESSORS_DIR / "feature_config.json"  # kept sensors + window
METRICS_FILE = METRICS_DIR / "metrics.json"  # what the API and the report read

FRONTEND_DIR = REPO_ROOT / "frontend"

REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

MODEL_FILE_PATTERN = "{model}.joblib"

# ----------------------------------------------------------------------- raw files
# NASA C-MAPSS FD001: space separated, no header, not committed.
DATASET = "FD001"
TRAIN_FILE = "train_FD001.txt"
TEST_FILE = "test_FD001.txt"
RUL_FILE = "RUL_FD001.txt"  # true remaining life at the last cycle of each test engine

TRAIN_PATH = RAW_DIR / TRAIN_FILE
TEST_PATH = RAW_DIR / TEST_FILE
RUL_PATH = RAW_DIR / RUL_FILE

# ------------------------------------------------------------------------- columns
ENGINE_COLUMN = "engine_id"
CYCLE_COLUMN = "cycle"
SETTING_COLUMNS = ("setting_1", "setting_2", "setting_3")
SENSOR_COLUMNS = (
    "s_1", "s_2", "s_3", "s_4", "s_5", "s_6", "s_7",
    "s_8", "s_9", "s_10", "s_11", "s_12", "s_13", "s_14",
    "s_15", "s_16", "s_17", "s_18", "s_19", "s_20", "s_21",
)
# The 26 names loader.py gives the raw files, in file order.
DATA_COLUMNS = (ENGINE_COLUMN, CYCLE_COLUMN) + SETTING_COLUMNS + SENSOR_COLUMNS

RUL_COLUMN = "rul"
LABEL_COLUMN = "label"

# -------------------------------------------------------------------------- labels
RUL_THRESHOLD = 30  # label 1 (Approaching Maintenance) when RUL <= 30 cycles
LABEL_NEGATIVE = 0
LABEL_POSITIVE = 1
LABEL_NAMES = {LABEL_NEGATIVE: "Normal", LABEL_POSITIVE: "Approaching Maintenance"}

# RUL cut-offs for the label-rule sensitivity experiment (docs/MODEL_EVALUATION.md).
RUL_THRESHOLD_SENSITIVITY = (20, 30, 50)
DECISION_THRESHOLD = 0.5  # probability cut-off that turns a risk score into a class

# ------------------------------------------------------------------------ features
WINDOW = 10  # rolling window, in cycles, inside one engine
USE_ROLLING_FEATURES = True  # False = raw sensors only (ablation experiment)
ROLLING_MEAN_SUFFIX = "_mean"
ROLLING_STD_SUFFIX = "_std"
# Per cycle the models get: kept sensors + their rolling mean/std over WINDOW + cycle.
# Scaling is not set here: every Pipeline in src/classification/models/ owns its
# StandardScaler, so it is fitted on training data only.
USE_OPERATING_SETTINGS = False  # setting_1..3 carry no signal in FD001

# A sensor is dropped when its std over the training engines is below this. The drop
# is always decided on the training engines; the list below is only what FD001 is
# expected to give, for a sanity check in preprocessing.
CONSTANT_SENSOR_STD_THRESHOLD = 1e-8
FD001_EXPECTED_CONSTANT_SENSORS = ("s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19")

# --------------------------------------------------------------------------- split
# Split by engine, never by row: all cycles of one engine stay together.
GROUP_COLUMN = ENGINE_COLUMN
TRAIN_SIZE = 0.8
VALIDATION_SIZE = 0.2  # train + validation = 1.0
RANDOM_STATE = 42
CV_FOLDS = 5  # GroupKFold over the training engines
PART_COUNT = 4  # data/processed/part_1..4.csv, 25 training engines each
PART_FILE_PATTERN = "part_{part}.csv"

# -------------------------------------------------------------------------- models
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
MODEL_NAMES = tuple(MODEL_DISPLAY_NAMES)  # dict order = the order shown in the UI
DEFAULT_MODEL = "random_forest"  # API default (docs/API_DOCUMENTATION.md)

# ------------------------------------------------------------------------- metrics
# The three views in metrics.json (docs/MODEL_EVALUATION.md). Choose on validation,
# report test once.
EVAL_SPLITS = ("validation", "test", "test_last_cycle")
