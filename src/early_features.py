"""Time-windowed (early-warning) features: only information available up to a cutoff day.

Pure pandas (no scikit-learn) so it can run anywhere. Every feature is computed from records
dated <= cutoff; students who had already unregistered by the cutoff are excluded because their
outcome is already known at that point (predicting them would be leakage, not early warning).

Run:  python -m src.early_features --raw data/raw --out data/processed
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["code_module", "code_presentation", "id_student"]
CUTOFFS = (30, 60, 90)
RISK_MAP = {"Pass": "Low Risk", "Distinction": "Low Risk", "Fail": "High Risk", "Withdrawn": "High Risk"}

CATEGORICAL = ["code_module", "code_presentation", "gender", "region", "highest_education",
               "imd_band", "age_band", "disability"]
STATIC_NUMERIC = ["num_of_prev_attempts", "studied_credits", "registration_days_before_start",
                  "registration_missing"]
VLE_NUMERIC = ["total_clicks", "interaction_count", "active_days", "unique_sites",
               "avg_clicks_per_event", "clicks_last_14_days", "clicks_prev_14_days"]
ASSESSMENT_NUMERIC = ["assessments_due", "assessments_submitted", "submitted_on_time_window",
                      "submission_rate", "avg_score", "min_score", "weighted_score",
                      "late_submission_count", "has_submissions"]
NUMERIC = STATIC_NUMERIC + VLE_NUMERIC + ASSESSMENT_NUMERIC
FEATURES = CATEGORICAL + NUMERIC


def vle_features(vle: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Click-stream aggregates using only events with date <= cutoff (pre-start days included)."""
    v = vle[vle["date"] <= cutoff]
    out = v.groupby(KEY).agg(total_clicks=("sum_click", "sum"), interaction_count=("sum_click", "size"),
                             active_days=("date", "nunique"), unique_sites=("id_site", "nunique"))
    out["avg_clicks_per_event"] = out["total_clicks"] / out["interaction_count"]
    # Engagement trend: last two weeks before the cutoff vs the two weeks before that.
    last = v[v["date"] > cutoff - 14].groupby(KEY)["sum_click"].sum().rename("clicks_last_14_days")
    prev = v[(v["date"] > cutoff - 28) & (v["date"] <= cutoff - 14)].groupby(KEY)["sum_click"].sum() \
        .rename("clicks_prev_14_days")
    return out.join(last).join(prev).fillna(0).reset_index()


def assessment_features(assessments: pd.DataFrame, student_assessment: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Assessment aggregates using only submissions with date_submitted <= cutoff."""
    assessments = assessments.assign(date=pd.to_numeric(assessments["date"], errors="coerce"))
    detail = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "date", "weight"]],
        on="id_assessment", how="left", validate="many_to_one")
    # Raw OULAD has a few non-numeric placeholders (e.g. '?' scores): treat them as missing.
    for c in ("score", "date_submitted", "date", "weight"):
        detail[c] = pd.to_numeric(detail[c], errors="coerce")
    sub = detail[detail["date_submitted"] <= cutoff].copy()
    sub["weighted_part"] = sub["score"] * sub["weight"] / 100
    sub["late"] = (sub["date_submitted"] > sub["date"]).astype("int8")
    sub["due_by_cutoff"] = (sub["date"] <= cutoff).astype("int8")  # NaN due date (exams) -> 0
    out = sub.groupby(KEY).agg(assessments_submitted=("id_assessment", "count"),
                               submitted_on_time_window=("due_by_cutoff", "sum"),
                               avg_score=("score", "mean"), min_score=("score", "min"),
                               weighted_score=("weighted_part", "sum"),
                               late_submission_count=("late", "sum")).reset_index()
    return out


def assessments_due(assessments: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """How many assessments were already due by the cutoff, per module presentation."""
    due = assessments.assign(date=pd.to_numeric(assessments["date"], errors="coerce"))
    due = due[due["date"] <= cutoff]  # final exams have no due date ('?') -> NaN -> not counted
    return due.groupby(["code_module", "code_presentation"]).size().rename("assessments_due").reset_index()


def build_dataset(student_info: pd.DataFrame, registration: pd.DataFrame, vle_feat: pd.DataFrame,
                  assess_feat: pd.DataFrame, due: pd.DataFrame, cutoff: int):
    """Merge everything for one cutoff. Returns (dataframe, stats)."""
    info = student_info.copy()
    info["imd_band"] = info["imd_band"].fillna("Unknown")
    info["risk_level"] = info["final_result"].map(RISK_MAP)
    info = info.drop(columns=["final_result"])

    reg = registration[KEY + ["date_registration", "date_unregistration"]].copy()
    for c in ("date_registration", "date_unregistration"):  # raw files use '?' / blanks for missing
        reg[c] = pd.to_numeric(reg[c], errors="coerce")
    reg["registration_missing"] = reg["date_registration"].isna().astype("int8")
    reg["registration_days_before_start"] = reg["date_registration"].fillna(reg["date_registration"].median())
    gone = reg["date_unregistration"].notna() & (reg["date_unregistration"] <= cutoff)

    df = (info.merge(reg.drop(columns=["date_registration"]), on=KEY, how="left", validate="one_to_one")
          .merge(vle_feat, on=KEY, how="left", validate="one_to_one")
          .merge(assess_feat, on=KEY, how="left", validate="one_to_one")
          .merge(due, on=["code_module", "code_presentation"], how="left"))
    n_all = len(df)
    df["_gone"] = df.set_index(KEY).index.isin(reg.loc[gone].set_index(KEY).index)
    n_gone = int(df["_gone"].sum())
    df = df[~df["_gone"]].drop(columns=["_gone", "date_unregistration"])

    # Missing = no recorded activity yet (not an "average" student), so zero-fill + flag.
    for c in VLE_NUMERIC + ["assessments_submitted", "submitted_on_time_window", "weighted_score",
                            "late_submission_count", "assessments_due"]:
        df[c] = df[c].fillna(0)
    df["has_submissions"] = (df["assessments_submitted"] > 0).astype("int8")
    for c in ("avg_score", "min_score"):
        df[c] = df[c].fillna(0)
    df["submission_rate"] = np.where(df["assessments_due"] > 0,
                                     df["submitted_on_time_window"] / df["assessments_due"].clip(lower=1), 0.0)
    stats = {"cutoff_day": cutoff, "enrolments_total": n_all, "excluded_unregistered_by_cutoff": n_gone,
             "enrolments_kept": len(df)}
    return df[KEY + CATEGORICAL[2:] + NUMERIC + ["risk_level"]], stats


def load_raw(raw: Path, max_cutoff: int = max(CUTOFFS)) -> dict:
    """Read the raw OULAD tables. studentVle (450 MB) is filtered to date <= max_cutoff while reading."""
    raw = Path(raw)
    chunks = []
    for ch in pd.read_csv(raw / "studentVle.csv", chunksize=2_000_000,
                          usecols=KEY + ["id_site", "date", "sum_click"],
                          dtype={"id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"}):
        chunks.append(ch[ch["date"] <= max_cutoff])
    return {"vle": pd.concat(chunks, ignore_index=True),
            "assessments": pd.read_csv(raw / "assessments.csv"),
            "student_assessment": pd.read_csv(raw / "studentAssessment.csv"),
            "registration": pd.read_csv(raw / "studentRegistration.csv"),
            "student_info": pd.read_csv(raw / "studentInfo.csv")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    t = load_raw(Path(a.raw))
    for cutoff in CUTOFFS:
        df, stats = build_dataset(t["student_info"], t["registration"], vle_features(t["vle"], cutoff),
                                  assessment_features(t["assessments"], t["student_assessment"], cutoff),
                                  assessments_due(t["assessments"], cutoff), cutoff)
        path = Path(a.out) / f"early_features_day{cutoff}.csv"
        df.round(4).to_csv(path, index=False)
        print(stats, "->", path, f"({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
