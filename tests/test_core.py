"""Tests for preprocessing, validation, prediction, model loading and recommendations.
Tests needing scikit-learn are skipped automatically if it cannot be imported."""
import pytest

pytest.importorskip("sklearn.preprocessing", exc_type=ImportError)
pytest.importorskip("sklearn.pipeline", exc_type=ImportError)
pytest.importorskip("sklearn.linear_model", exc_type=ImportError)
import pandas as pd  # noqa: E402

from src import prediction, recommendations  # noqa: E402
from src.preprocessing import (FEATURES, NUMERIC, SchemaError, build_preprocessor,  # noqa: E402
                               load_master, make_target, require_valid, validate_dataframe)


@pytest.fixture(scope="module")
def master():
    return load_master()


def test_no_leaky_or_identifier_columns_in_features():
    for bad in ("final_result", "risk_level", "id_student", "date_unregistration"):
        assert bad not in FEATURES


def test_master_dataset_shape_and_target(master):
    assert master.duplicated(["code_module", "code_presentation", "id_student"]).sum() == 0
    assert set(master["risk_level"]) == {"High Risk", "Low Risk"}
    assert set(make_target(master)) == {0, 1}


def test_validation_detects_missing_columns(master):
    problems = validate_dataframe(master.drop(columns=["avg_score", "gender"]))
    assert problems and "avg_score" in problems[0]
    with pytest.raises(SchemaError):
        require_valid(master.drop(columns=["avg_score"]))


def test_validation_detects_non_numeric_values(master):
    bad = master.head(5).copy()
    bad["avg_score"] = bad["avg_score"].astype(object)
    bad.iloc[0, bad.columns.get_loc("avg_score")] = "abc"
    assert any("non-numeric" in p for p in validate_dataframe(bad))


def test_valid_dataframe_has_no_problems(master):
    assert validate_dataframe(master.head(10)) == []


def test_preprocessor_handles_missing_and_unseen_categories(master):
    prep = build_preprocessor()
    prep.fit(master[FEATURES].head(2000))
    new = master[FEATURES].head(5).copy()
    new.loc[new.index[0], "avg_score"] = None
    new.loc[new.index[1], "region"] = "Atlantis"  # unseen category must not crash
    out = prep.transform(new)
    assert out.shape[0] == 5 and not pd.isna(out).any()


def test_model_loading_missing_file_raises(tmp_path):
    with pytest.raises(prediction.ModelNotFoundError):
        prediction.load_model(tmp_path / "nope.joblib")


def test_predict_returns_probabilities(master):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    sample = master.sample(1500, random_state=0)
    pipe = Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression(max_iter=500))])
    pipe.fit(sample[FEATURES], make_target(sample))
    out = prediction.predict(pipe, sample.head(10))
    assert out["risk_probability"].between(0, 1).all()
    assert set(out["predicted_risk"]) <= {"High Risk", "Low Risk"}
    with pytest.raises(SchemaError):
        prediction.predict(pipe, sample.drop(columns=["total_clicks"]))


def test_trained_model_artifact_loads_if_present(master):
    if not prediction.BEST_MODEL_PATH.exists():
        pytest.skip("model not trained in this environment")
    out = prediction.predict(prediction.load_model(), master.head(20))
    assert len(out) == 20


def test_find_student(master):
    sid = master["id_student"].iloc[0]
    assert not prediction.find_student(master, sid).empty
    assert prediction.find_student(master, "not-an-id").empty
    assert prediction.find_student(master, -1).empty


def test_recommendations_follow_actual_values(master):
    row = master.iloc[0].copy()
    row["late_submission_count"] = master["late_submission_count"].max()
    row["total_clicks"] = 0
    areas = {r["area"] for r in recommendations.generate_recommendations(row, master)}
    assert "Late submissions" in areas and "Learning platform (VLE) engagement" in areas


def test_recommendation_marked_model_supported_only_with_positive_shap(master):
    row = master.iloc[0].copy()
    row["total_clicks"] = 0
    exp = pd.DataFrame({"feature": ["total_clicks"], "shap_value": [0.4]})
    recs = recommendations.generate_recommendations(row, master, exp)
    vle = next(r for r in recs if r["area"].startswith("Learning platform"))
    assert vle["model_supported"] is True
    exp["shap_value"] = -0.4
    vle = next(r for r in recommendations.generate_recommendations(row, master, exp)
               if r["area"].startswith("Learning platform"))
    assert vle["model_supported"] is False
