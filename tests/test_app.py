"""Basic application validation using Streamlit's AppTest harness."""
import pytest

pytest.importorskip("sklearn.preprocessing", exc_type=ImportError)
pytest.importorskip("sklearn.pipeline", exc_type=ImportError)
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import prediction  # noqa: E402
from src.preprocessing import ROOT  # noqa: E402

APP = str(ROOT / "app.py")  # absolute path: tests may run from any working directory


def test_overview_is_default_page():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Enrolment records" in m.label for m in at.metric)


def test_dashboard_renders_without_exception():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Dashboard").run()
    assert not at.exception
    assert any("Total enrollment" in m.label for m in at.metric)


def test_chatbot_page_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Academic Support Chatbot").run()
    assert not at.exception


def test_prediction_page_with_trained_model():
    if not prediction.BEST_MODEL_PATH.exists():
        pytest.skip("model not trained in this environment")
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Student Risk Prediction").run()
    at.text_input[0].set_value("11391").run()
    assert not at.exception
