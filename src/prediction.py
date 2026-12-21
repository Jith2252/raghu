"""Load the trained pipeline and score students."""
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import FEATURES, ROOT, require_valid

BEST_MODEL_PATH = ROOT / "models" / "best_model.joblib"
THRESHOLD = 0.5


class ModelNotFoundError(FileNotFoundError):
    pass


def load_model(path: Path = BEST_MODEL_PATH):
    if not Path(path).exists():
        raise ModelNotFoundError(f"Model file not found: {path}. Run `python -m src.model_training`.")
    return joblib.load(path)


def predict(pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Return risk_probability (P(High Risk)) and predicted_risk for each row."""
    require_valid(df)
    proba = pipeline.predict_proba(df[FEATURES])[:, 1]
    out = pd.DataFrame({"risk_probability": proba}, index=df.index)
    out["predicted_risk"] = pd.Series(proba >= THRESHOLD, index=df.index).map(
        {True: "High Risk", False: "Low Risk"})
    return out


def find_student(df: pd.DataFrame, student_id) -> pd.DataFrame:
    """All enrollments (module/presentation) for a student; ids can repeat across courses."""
    try:
        sid = int(student_id)
    except (TypeError, ValueError):
        return df.iloc[0:0]
    return df[df["id_student"] == sid]
