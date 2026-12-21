"""Leakage tests for the time-windowed features (pandas only)."""
import numpy as np
import pandas as pd
import pytest

from src import early_features as ef

K = ["code_module", "code_presentation", "id_student"]


def _vle(rows):
    return pd.DataFrame([{"code_module": "AAA", "code_presentation": "2013J", "id_student": 1,
                          "id_site": s, "date": d, "sum_click": c} for d, c, s in rows])


def test_vle_features_ignore_events_after_cutoff():
    out = ef.vle_features(_vle([(10, 5, 1), (29, 3, 2), (31, 100, 3), (200, 999, 4)]), cutoff=30)
    r = out.iloc[0]
    assert r.total_clicks == 8 and r.interaction_count == 2 and r.active_days == 2 and r.unique_sites == 2


def test_vle_features_include_pre_course_days():
    out = ef.vle_features(_vle([(-5, 4, 1), (10, 1, 1)]), cutoff=30)
    assert out.iloc[0].total_clicks == 5


def test_vle_trend_windows():
    out = ef.vle_features(_vle([(5, 7, 1), (20, 2, 1), (29, 3, 1)]), cutoff=30)
    r = out.iloc[0]
    # last window = days 17..30 -> events on 20 and 29 (2+3); previous = days 3..16 -> event on 5 (7)
    assert r.clicks_last_14_days == 5 and r.clicks_prev_14_days == 7


def _assess():
    return pd.DataFrame({"id_assessment": [1, 2], "code_module": "AAA", "code_presentation": "2013J",
                         "date": ["20", "?"], "weight": [20.0, 50.0]})


def _sa(rows):
    return pd.DataFrame([{"id_assessment": a, "id_student": 1, "date_submitted": d, "is_banked": 0, "score": s}
                         for a, d, s in rows])


def test_assessment_features_ignore_submissions_after_cutoff():
    sa = _sa([(1, 18, "80"), (2, 40, "90")])
    out = ef.assessment_features(_assess(), sa, cutoff=30)
    r = out.iloc[0]
    assert r.assessments_submitted == 1 and r.avg_score == 80 and r.weighted_score == pytest.approx(16)
    assert r.late_submission_count == 0


def test_late_submission_and_placeholder_scores():
    sa = _sa([(1, 25, "?")])  # '?' is a raw-data placeholder -> treated as missing, not a crash
    out = ef.assessment_features(_assess(), sa, cutoff=30)
    assert out.iloc[0].late_submission_count == 1 and np.isnan(out.iloc[0].avg_score)


def test_assessments_due_counts_only_dated_and_due_assessments():
    due = ef.assessments_due(_assess(), cutoff=30)
    assert due.iloc[0].assessments_due == 1  # exam ('?') has no due date
    assert ef.assessments_due(_assess(), cutoff=10).empty


def _info(ids):
    return pd.DataFrame({"code_module": "AAA", "code_presentation": "2013J", "id_student": ids,
                         "gender": "M", "region": "X", "highest_education": "HE", "imd_band": [None] * len(ids),
                         "age_band": "0-35", "num_of_prev_attempts": 0, "studied_credits": 60, "disability": "N",
                         "final_result": ["Pass", "Withdrawn", "Fail"][:len(ids)]})


def test_students_unregistered_by_cutoff_are_excluded_but_later_ones_kept():
    reg = pd.DataFrame({"code_module": "AAA", "code_presentation": "2013J", "id_student": [1, 2, 3],
                        "date_registration": [-10, -5, "?"], "date_unregistration": [None, "25", "50"]})
    vle = ef.vle_features(_vle([(5, 1, 1)]), 30)
    assess = ef.assessment_features(_assess(), _sa([(1, 18, "80")]), 30)  # only student 1 submitted
    assess["code_module"], assess["code_presentation"] = "AAA", "2013J"
    df, stats = ef.build_dataset(_info([1, 2, 3]), reg, vle, assess, ef.assessments_due(_assess(), 30), 30)
    assert sorted(df.id_student) == [1, 3] and stats["excluded_unregistered_by_cutoff"] == 1
    assert "final_result" not in df.columns and "date_unregistration" not in df.columns
    assert df.isna().sum().sum() == 0 and set(df.risk_level) <= {"Low Risk", "High Risk"}


def test_feature_lists_have_no_outcome_columns():
    for bad in ("final_result", "risk_level", "id_student", "date_unregistration"):
        assert bad not in ef.FEATURES
