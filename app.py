"""Flask web application: pages (Jinja templates) + JSON API over the ML/RAG modules in src/.

Run locally:  python -m src.model_training && flask --app app run
Production:   gunicorn app:app   (see Procfile)
"""
import hmac
import io
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

from src import prediction, rag_assistant, recommendations
from src.preprocessing import FEATURES, ROOT, load_master, validate_dataframe

REPORTS = ROOT / "reports"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # upload limit


def _json_default(o):
    """Make numpy scalars/arrays JSON serialisable."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not serialisable: {type(o)}")


app.json.default = _json_default
app.json.sort_keys = False  # keep our intended ordering of API keys/rows


# ---------- lazy singletons (heavy objects are built once, on first use) ----------
@lru_cache(maxsize=1)
def data() -> pd.DataFrame:
    return load_master()


@lru_cache(maxsize=1)
def model():
    return prediction.load_model()


@lru_cache(maxsize=1)
def explainer():
    from src.explainability import _make_explainer  # imports shap lazily (memory)
    return _make_explainer(model(), data().sample(500, random_state=42))


@lru_cache(maxsize=1)
def knowledge_base():
    return rag_assistant.KnowledgeBase()


def metrics():
    p = REPORTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---------- pages ----------
PAGES = [("home", "/", "Home"), ("dashboard", "/dashboard", "Dashboard"),
         ("predict", "/predict", "Risk Prediction"), ("models", "/models", "Model Performance"),
         ("early", "/early-warning", "Early Warning"),
         ("explain", "/explainability", "Explainability"), ("assistant", "/assistant", "Assistant"),
         ("upload", "/upload", "Upload"), ("about", "/about", "About")]


@app.context_processor
def inject_nav():
    return {"pages": PAGES}


def _page(name, **ctx):
    return render_template(f"{name}.html", active=name, **ctx)


@app.get("/")
def home():
    return _page("home")


@app.get("/dashboard")
def dashboard():
    return _page("dashboard")


@app.get("/predict")
def predict_page():
    return _page("predict")


@app.get("/models")
def models_page():
    return _page("models")


@app.get("/early-warning")
def early_page():
    return _page("early")


@app.get("/explainability")
def explain_page():
    return _page("explain")


@app.get("/assistant")
def assistant_page():
    return _page("assistant")


@app.get("/upload")
def upload_page():
    return _page("upload", features=FEATURES)


@app.get("/about")
def about_page():
    return _page("about")


@app.get("/healthz")
def healthz():
    return jsonify(status="ok")


@app.get("/reports/<path:name>")
def report_file(name):
    """Serve generated report images (PNG only)."""
    if not name.lower().endswith(".png"):
        abort(404)
    return send_from_directory(REPORTS, name)


@app.get("/samples/<path:name>")
def sample_file(name):
    """Serve the sample CSVs used to demo the Upload page (CSV only)."""
    if not name.lower().endswith(".csv"):
        abort(404)
    return send_from_directory(ROOT / "data" / "samples", name, as_attachment=True)


@app.errorhandler(prediction.ModelNotFoundError)
def model_missing(exc):
    return jsonify(error=str(exc)), 503


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (limit 25 MB)."), 413


# ---------- API ----------
@app.get("/api/overview")
def api_overview():
    df, m = data(), metrics()
    out = {"records": len(df), "students": int(df.id_student.nunique()),
           "high": int((df.risk_level == "High Risk").sum()),
           "low": int((df.risk_level == "Low Risk").sum()), "modules": int(df.code_module.nunique())}
    if m:
        best = m["models"][m["best_model"]]
        out.update(best_model=m["best_model"], roc_auc=best["roc_auc"], accuracy=best["accuracy"],
                   f1=best["f1"], n_test=m["n_test"])
    return jsonify(out)


def _filtered():
    df = data()
    for arg, col in (("module", "code_module"), ("presentation", "code_presentation"), ("gender", "gender")):
        vals = [v for v in request.args.get(arg, "").split(",") if v]
        if vals:
            df = df[df[col].isin(vals)]
    return df


@app.get("/api/dashboard")
def api_dashboard():
    full, df = data(), _filtered()
    opts = {"module": sorted(full.code_module.unique()), "presentation": sorted(full.code_presentation.unique()),
            "gender": sorted(full.gender.unique())}
    if df.empty:
        return jsonify(empty=True, options=opts)
    risk = df.risk_level.value_counts()
    by_module = (df.groupby(["code_module", "risk_level"]).size().unstack(fill_value=0)
                 .reindex(columns=["High Risk", "Low Risk"], fill_value=0))

    def rate(col, order=None):
        r = df.groupby(col).risk_level.apply(lambda s: (s == "High Risk").mean())
        r = r.reindex(order).dropna() if order else r
        return [{"label": str(k), "rate": float(v)} for k, v in r.items()]

    scored = df[df.has_assessment_data == 1]
    edges = np.linspace(0, 100, 21)
    hist = {lvl: np.histogram(scored[scored.risk_level == lvl].avg_score, bins=edges)[0]
            for lvl in ("High Risk", "Low Risk")}
    eng = ["total_clicks", "active_days", "unique_sites", "interaction_count"]
    ass = ["avg_score", "weighted_score", "assessment_count", "late_submission_count"]
    return jsonify(
        options=opts, empty=False, records=len(df), students=int(df.id_student.nunique()),
        high=int(risk.get("High Risk", 0)), low=int(risk.get("Low Risk", 0)),
        by_module={"labels": list(by_module.index), "high": by_module["High Risk"].tolist(),
                   "low": by_module["Low Risk"].tolist()},
        by_age=rate("age_band"),
        by_education=rate("highest_education"),
        hist={"labels": [f"{int(a)}-{int(b)}" for a, b in zip(edges[:-1], edges[1:])],
              "high": hist["High Risk"].tolist(), "low": hist["Low Risk"].tolist()},
        engagement=df.groupby("risk_level")[eng].mean().round(1).to_dict(),
        assessment=df[ass].describe().loc[["mean", "std", "min", "50%", "max"]].round(2).to_dict())


@app.get("/api/student/<int:sid>")
def api_student(sid):
    rows = prediction.find_student(data(), sid)
    if rows.empty:
        return jsonify(error=f"No student found with ID {sid}."), 404
    return jsonify(enrolments=[{"index": i, "module": r.code_module, "presentation": r.code_presentation}
                               for i, r in enumerate(rows.itertuples())])


INFO = ["id_student", "code_module", "code_presentation", "gender", "region", "highest_education",
        "imd_band", "age_band", "disability", "num_of_prev_attempts", "studied_credits"]
ACADEMIC = ["avg_score", "weighted_score", "assessment_count", "late_submission_count",
            "total_clicks", "active_days", "unique_sites", "interaction_count"]


@app.get("/api/predict")
def api_predict():
    try:
        sid, idx = int(request.args.get("id", "")), int(request.args.get("i", 0))
    except ValueError:
        return jsonify(error="Enter a numeric student ID."), 400
    rows = prediction.find_student(data(), sid)
    if rows.empty:
        return jsonify(error=f"No student found with ID {sid}."), 404
    if not 0 <= idx < len(rows):
        return jsonify(error="Invalid enrolment index."), 400
    row = rows.iloc[[idx]]
    res = prediction.predict(model(), row).iloc[0]
    from src.explainability import explain_row
    exp = explain_row(model(), row, explainer=explainer())
    recs = recommendations.generate_recommendations(row.iloc[0], data(), exp)
    s = row.iloc[0]
    return jsonify(
        enrolments=[{"index": i, "module": r.code_module, "presentation": r.code_presentation}
                    for i, r in enumerate(rows.itertuples())], selected=idx,
        info={k: s[k] for k in INFO}, academic={k: s[k] for k in ACADEMIC},
        probability=float(res["risk_probability"]), predicted=res["predicted_risk"],
        actual=s["risk_level"],
        explanation=exp.head(15).to_dict(orient="records"),
        recommendations=recs, disclaimer=recommendations.DISCLAIMER)


@app.get("/api/models")
def api_models():
    m = metrics()
    if not m:
        return jsonify(error="No evaluation report found. Run python -m src.model_training."), 503
    imp = REPORTS / "shap_importance.csv"
    importance = pd.read_csv(imp).head(15).to_dict(orient="records") if imp.exists() else []
    return jsonify(metrics=m, importance=importance,
                   images={n: (REPORTS / n).exists() for n in ("shap_summary.png", "feature_importance.png")})


@app.get("/api/early-warning")
def api_early_warning():
    p = REPORTS / "early_warning.json"
    if not p.exists():
        return jsonify(error="Early-warning report not generated yet (run python -m src.early_warning)."), 503
    return jsonify(json.loads(p.read_text()))


@app.post("/api/chat")
def api_chat():
    q = ((request.get_json(silent=True) or {}).get("question") or "").strip()
    if not q:
        return jsonify(error="Please type a question."), 400
    kb = knowledge_base()
    res = rag_assistant.answer(kb, q[:500])
    res["documents"] = len(sorted({c.source for c in kb.chunks}))
    return jsonify(res)


@app.get("/api/knowledge-base")
def api_kb():
    kb = knowledge_base()
    return jsonify(documents=sorted({c.source for c in kb.chunks}), passages=len(kb.chunks))


@app.post("/api/upload")
def api_upload():
    """Admin-only: validate an uploaded CSV, score it, return a preview (or a CSV download)."""
    pw = os.environ.get("ADMIN_PASSWORD")
    if not pw:
        return jsonify(error="Uploads are disabled: no ADMIN_PASSWORD is configured on the server."), 403
    if not hmac.compare_digest(request.form.get("password", "").encode(), pw.encode()):
        return jsonify(error="Incorrect admin password."), 403
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="Choose a CSV file."), 400
    try:
        up = pd.read_csv(f)
    except Exception as exc:
        return jsonify(error=f"Could not read CSV: {exc}"), 400
    problems = validate_dataframe(up)
    if problems:
        return jsonify(ok=False, problems=problems, required=FEATURES), 422
    out = pd.concat([up, prediction.predict(model(), up)], axis=1)
    if request.args.get("download"):
        buf = io.StringIO()
        out.to_csv(buf, index=False)
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=predictions.csv"})
    cols = [c for c in ("id_student", "code_module", "code_presentation") if c in out] + \
           ["risk_probability", "predicted_risk"]
    return jsonify(ok=True, rows=len(out), high=int((out.predicted_risk == "High Risk").sum()),
                   low=int((out.predicted_risk == "Low Risk").sum()),
                   preview=json.loads(out[cols].head(100).round(4).to_json(orient="records")))


if __name__ == "__main__":
    app.run(debug=True)
