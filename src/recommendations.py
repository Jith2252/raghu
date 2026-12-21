"""Rule-based support recommendations tied to the student's actual feature values.

Thresholds are percentiles of the reference dataset (not magic numbers). Each recommendation
is additionally marked as "model-supported" when the SHAP explanation shows that the related
feature really pushed this student's predicted risk up. These are study-support suggestions,
not diagnoses of any medical or psychological condition.
"""
import pandas as pd

DISCLAIMER = ("These suggestions are generated from learning-activity data to support study "
              "planning. They are not a diagnosis, and a high-risk prediction is not a certainty. "
              "Please discuss concerns with an academic advisor.")

# area -> (features whose SHAP contribution supports the rule, recommendation text)
RULES = {
    "Assessment performance": (["avg_score", "min_score", "weighted_score", "max_score"],
        "Schedule extra revision time and work through practice assessments or past questions; "
        "ask your tutor for feedback on the lowest-scoring assessments."),
    "Late submissions": (["late_submission_count"],
        "Plan assignments backwards from each deadline, set personal milestones a few days early "
        "and use a calendar or reminders."),
    "Missing assessment submissions": (["has_assessment_data", "assessment_count"],
        "Few or no assessments have been submitted. Check the assessment calendar and contact your "
        "tutor to agree on a plan to catch up."),
    "Learning platform (VLE) engagement": (["total_clicks", "interaction_count", "unique_sites",
                                            "avg_clicks_per_event", "has_vle_data"],
        "Log in to the learning platform regularly and work through the core materials, forums "
        "and activities each week."),
    "Study consistency": (["active_days", "activity_span_days", "last_activity_day",
                           "first_activity_day"],
        "Build a consistent weekly study schedule with short, regular sessions rather than "
        "occasional long ones."),
    "Workload": (["studied_credits"],
        "The registered credit load is high. Review your time commitments and talk to an advisor "
        "about pacing if it is hard to keep up."),
    "Repeat attempt": (["num_of_prev_attempts"],
        "As this is a repeat attempt, review what limited progress previously and use tutor or "
        "peer-study support early in the course."),
}


def _rule_hits(row: pd.Series, ref: pd.DataFrame) -> dict[str, str]:
    """Return {area: evidence string} for rules triggered by this student's real values."""
    q = lambda c, p: float(ref[c].quantile(p))
    hits = {}
    if row["has_assessment_data"] == 1 and row["avg_score"] < max(q("avg_score", 0.25), 0):
        hits["Assessment performance"] = (f"Average score {row['avg_score']:.1f} is in the lowest "
                                          f"quarter of students (below {q('avg_score', .25):.1f}).")
    if row["late_submission_count"] > 0 and row["late_submission_count"] >= q("late_submission_count", 0.75):
        hits["Late submissions"] = f"{int(row['late_submission_count'])} late submission(s) recorded."
    if row["has_assessment_data"] == 0:
        hits["Missing assessment submissions"] = "No assessment submissions recorded."
    if row["total_clicks"] <= q("total_clicks", 0.25):
        hits["Learning platform (VLE) engagement"] = (f"{int(row['total_clicks'])} total clicks is in the "
                                                      f"lowest quarter (<= {q('total_clicks', .25):.0f}).")
    if row["active_days"] <= q("active_days", 0.25):
        hits["Study consistency"] = (f"Active on {int(row['active_days'])} day(s), in the lowest quarter "
                                     f"(<= {q('active_days', .25):.0f}).")
    if row["studied_credits"] >= q("studied_credits", 0.9) and row["studied_credits"] > 60:
        hits["Workload"] = f"{int(row['studied_credits'])} credits studied concurrently."
    if row["num_of_prev_attempts"] > 0:
        hits["Repeat attempt"] = f"{int(row['num_of_prev_attempts'])} previous attempt(s)."
    return hits


def generate_recommendations(row: pd.Series, reference: pd.DataFrame,
                             explanation: pd.DataFrame | None = None) -> list[dict]:
    """explanation: output of explainability.explain_row (optional). Returns list of dicts
    with area, evidence, recommendation, model_supported, ordered with model-supported first."""
    shap_map = dict(zip(explanation["feature"], explanation["shap_value"])) if explanation is not None else {}
    recs = []
    for area, evidence in _rule_hits(row, reference).items():
        feats, text = RULES[area]
        supported = sum(shap_map.get(f, 0.0) for f in feats) > 0
        recs.append({"area": area, "evidence": evidence, "recommendation": text,
                     "model_supported": bool(supported)})
    recs.sort(key=lambda r: not r["model_supported"])
    if not recs:
        recs.append({"area": "General", "evidence": "No individual indicator is in a concerning range.",
                     "recommendation": "Keep up your current study routine and engage with the "
                                       "course materials regularly.", "model_supported": False})
    return recs
