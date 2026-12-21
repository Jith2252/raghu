"""Data loading, schema validation and the sklearn preprocessing pipeline."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "master_dataset.csv"

KEY = ["code_module", "code_presentation", "id_student"]
TARGET = "risk_level"
POSITIVE_LABEL = "High Risk"  # the class the models predict (1)

CATEGORICAL = ["code_module", "code_presentation", "gender", "region", "highest_education",
               "imd_band", "age_band", "disability"]
NUMERIC = ["num_of_prev_attempts", "studied_credits", "avg_score", "max_score", "min_score",
           "score_std", "assessment_count", "weighted_score", "late_submission_count",
           "banked_assessment_count", "registration_days_before_start", "registration_missing",
           "total_clicks", "avg_clicks_per_event", "interaction_count", "active_days",
           "unique_sites", "first_activity_day", "last_activity_day", "activity_span_days",
           "has_assessment_data", "has_vle_data"]
# id_student is deliberately NOT a feature (identifier); final_result / date_unregistration
# were already removed upstream because they leak the outcome.
FEATURES = CATEGORICAL + NUMERIC

# Features that encode "did the student stay until the end" and are only knowable after the
# course; used for the ablation experiment in model_training.
LATE_KNOWLEDGE = ["has_assessment_data", "has_vle_data", "first_activity_day",
                  "last_activity_day", "activity_span_days"]


class SchemaError(ValueError):
    """Raised when an uploaded/input dataframe does not match the expected schema."""


def validate_dataframe(df: pd.DataFrame, features=None) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    features = features or FEATURES
    problems = []
    missing = [c for c in features if c not in df.columns]
    if missing:
        problems.append(f"Missing required columns: {missing}")
    for c in NUMERIC:
        if c in features and c in df.columns:
            bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
            if bad.any():
                problems.append(f"Column '{c}' has {int(bad.sum())} non-numeric value(s)")
    return problems


def require_valid(df: pd.DataFrame, features=None) -> None:
    problems = validate_dataframe(df, features)
    if problems:
        raise SchemaError("; ".join(problems))


def load_master(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    require_valid(df)
    return df


def make_target(df: pd.DataFrame):
    """1 = High Risk, 0 = Low Risk."""
    return (df[TARGET] == POSITIVE_LABEL).astype(int)


def build_preprocessor(features=None) -> ColumnTransformer:
    """Median-impute + scale numerics; mode-impute + one-hot categoricals.
    Fitted only on training data inside the pipeline, so no test information leaks."""
    features = features or FEATURES
    num = [c for c in NUMERIC if c in features]
    cat = [c for c in CATEGORICAL if c in features]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
