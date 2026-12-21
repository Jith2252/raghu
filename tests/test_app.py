"""Web application validation using Flask's test client."""
import io

import pytest

pytest.importorskip("sklearn.preprocessing", exc_type=ImportError)
pytest.importorskip("sklearn.pipeline", exc_type=ImportError)
pytest.importorskip("flask")

import app as webapp  # noqa: E402
from src import prediction  # noqa: E402

needs_model = pytest.mark.skipif(not prediction.BEST_MODEL_PATH.exists(), reason="model not trained here")


@pytest.fixture()
def client():
    return webapp.app.test_client()


@pytest.mark.parametrize("path", ["/", "/dashboard", "/predict", "/models", "/explainability",
                                  "/assistant", "/upload", "/about", "/healthz", "/early-warning"])
def test_pages_render(client, path):
    assert client.get(path).status_code == 200


def test_static_assets_served(client):
    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200


def test_overview_api(client):
    d = client.get("/api/overview").get_json()
    assert d["records"] > 30000 and d["high"] + d["low"] == d["records"]


def test_dashboard_api_and_filters(client):
    full = client.get("/api/dashboard").get_json()
    sub = client.get("/api/dashboard?module=AAA").get_json()
    assert 0 < sub["records"] < full["records"]
    assert client.get("/api/dashboard?module=NOPE").get_json()["empty"] is True


def test_student_lookup_errors(client):
    assert client.get("/api/student/1").status_code == 404
    assert client.get("/api/predict?id=abc").status_code == 400


@needs_model
def test_predict_api(client):
    d = client.get("/api/predict?id=11391").get_json()
    assert 0 <= d["probability"] <= 1 and d["predicted"] in ("High Risk", "Low Risk")
    assert d["explanation"] and d["recommendations"]


@needs_model
def test_models_api(client):
    d = client.get("/api/models").get_json()
    assert d["metrics"]["best_model"] in d["metrics"]["models"]


def test_chat_api(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 400
    d = client.post("/api/chat", json={"question": "How is CGPA calculated?"}).get_json()
    assert d["mode"] in ("extractive", "llm") and d["sources"]


def test_reports_serves_only_png(client):
    assert client.get("/reports/metrics.json").status_code == 404


def _csv(df_text):
    return {"file": (io.BytesIO(df_text.encode()), "x.csv")}


def test_upload_disabled_without_password_config(client, monkeypatch):
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    assert client.post("/api/upload", data={"password": "x", **_csv("a\n1")}).status_code == 403


def test_upload_wrong_password(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    assert client.post("/api/upload", data={"password": "nope", **_csv("a\n1")}).status_code == 403


def test_upload_invalid_columns_reported(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    r = client.post("/api/upload", data={"password": "secret", **_csv("a,b\n1,2")},
                    content_type="multipart/form-data")
    assert r.status_code == 422 and "Missing required columns" in r.get_json()["problems"][0]


@needs_model
def test_upload_valid_file_scored(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    csv_text = webapp.data().head(20).to_csv(index=False)
    r = client.post("/api/upload", data={"password": "secret", **_csv(csv_text)},
                    content_type="multipart/form-data")
    d = r.get_json()
    assert r.status_code == 200 and d["rows"] == 20 and d["high"] + d["low"] == 20


def test_widget_present_except_on_assistant_page(client):
    assert b"cw-fab" in client.get("/dashboard").data
    assert b"cw-fab" not in client.get("/assistant").data


def test_sample_files_served_and_csv_only(client):
    assert client.get("/samples/sample_valid_students.csv").status_code == 200
    assert client.get("/samples/../app.py").status_code == 404
    assert client.get("/samples/x.txt").status_code == 404


def test_sample_valid_file_passes_validation_and_broken_ones_fail():
    import pandas as pd
    from src.preprocessing import ROOT, validate_dataframe
    d = ROOT / "data" / "samples"
    assert validate_dataframe(pd.read_csv(d / "sample_valid_students.csv")) == []
    assert validate_dataframe(pd.read_csv(d / "sample_missing_columns.csv"))
    assert validate_dataframe(pd.read_csv(d / "sample_non_numeric_values.csv"))


def test_early_warning_api(client):
    r = client.get("/api/early-warning")
    if r.status_code == 503:
        pytest.skip("early-warning report not generated in this environment")
    d = r.get_json()
    assert [c["day"] for c in d["cutoffs"]] == [30, 60, 90]
    for c in d["cutoffs"]:
        assert c["models"] and 0.5 <= c["full_course_baseline"]["roc_auc"] <= 1
        for m in c["models"].values():
            assert all(0 <= m[k] <= 1 for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))
