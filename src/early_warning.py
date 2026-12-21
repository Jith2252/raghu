"""Early-warning experiment: models using only data up to day 30 / 60 / 90, compared fairly with the
full-course baseline. Run: python -m src.early_warning   (after python -m src.model_training)

Fairness design
- Same student-grouped split as the baseline (GroupShuffleSplit, seed 42): the held-out *students*
  are identical, so no student is in both train and test.
- Students who had already unregistered by the cutoff are excluded (outcome already known).
- The full-course baseline is evaluated on exactly the same held-out enrolments as each early model.
- No model selection is done on the test set; all models are reported side by side.
"""
import json
import logging
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.early_features import CATEGORICAL, CUTOFFS, FEATURES, KEY, NUMERIC
from src.model_training import REPORTS_DIR, SEED, evaluate, get_models
from src.preprocessing import FEATURES as FULL_FEATURES
from src.preprocessing import ROOT, load_master, make_target

log = logging.getLogger("early_warning")
KEEP = ["accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"]


def _pipeline(model) -> Pipeline:
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def _slim(d: dict) -> dict:
    return {k: d[k] for k in KEEP}


def test_students() -> set:
    """Held-out students of the baseline split (identical split => fair comparison)."""
    master = load_master()
    _, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                 .split(master[FULL_FEATURES], make_target(master), master["id_student"]))
    return set(master["id_student"].iloc[te])


def run_cutoff(day: int, held_out: set, master: pd.DataFrame, baseline) -> dict:
    df = pd.read_csv(ROOT / "data" / "processed" / f"early_features_day{day}.csv")
    y = (df["risk_level"] == "High Risk").astype(int)
    is_test = df["id_student"].isin(held_out)
    X_tr, X_te, y_tr, y_te = df.loc[~is_test, FEATURES], df.loc[is_test, FEATURES], y[~is_test], y[is_test]
    assert not set(df.loc[~is_test, "id_student"]) & set(df.loc[is_test, "id_student"])

    models = {}
    for name, model in get_models().items():
        pipe = _pipeline(model).fit(X_tr, y_tr)
        models[name] = _slim(evaluate(pipe, X_te, y_te))
        log.info("day %d %s: AUC=%.4f F1=%.4f", day, name, models[name]["roc_auc"], models[name]["f1"])

    # Full-course baseline on exactly the same held-out enrolments.
    same = master.merge(df.loc[is_test, KEY], on=KEY, how="inner")
    base = _slim(evaluate(baseline, same[FULL_FEATURES], make_target(same)))
    log.info("day %d full-course baseline on same rows: AUC=%.4f F1=%.4f", day, base["roc_auc"], base["f1"])
    return {"day": day, "n_enrolments": len(df), "n_train": int((~is_test).sum()), "n_test": int(is_test.sum()),
            "high_risk_rate_test": float(y_te.mean()), "models": models, "full_course_baseline": base}


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore")
    held_out, master = test_students(), load_master()
    baseline = joblib.load(ROOT / "models" / "best_model.joblib")
    results = [run_cutoff(d, held_out, master, baseline) for d in CUTOFFS]
    out = {"seed": SEED, "cutoffs": results,
           "design": ["Same student-grouped train/test split as the full-course baseline.",
                      "Features use only records dated on or before the cutoff day.",
                      "Students already unregistered by the cutoff are excluded (outcome already known).",
                      "Baseline is evaluated on the same held-out enrolments as each early model.",
                      "No model selection on the test set: all models are reported."]}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "early_warning.json").write_text(json.dumps(out, indent=2))
    rows = [{"cutoff_day": r["day"], "model": n, **{k: m[k] for k in KEEP[:5]}} for r in results
            for n, m in {**r["models"], "Full-course baseline (same rows)": r["full_course_baseline"]}.items()]
    pd.DataFrame(rows).round(4).to_csv(REPORTS_DIR / "early_warning_comparison.csv", index=False)
    log.info("\n%s", pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
