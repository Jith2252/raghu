"""Intelligent Academic Risk Prediction and Student Support Assistant (Streamlit)."""
import hmac
import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import prediction, rag_assistant, recommendations
from src.preprocessing import DATA_PATH, FEATURES, ROOT, load_master, validate_dataframe

REPORTS = ROOT / "reports"
RISK_COLORS = {"High Risk": "#c0392b", "Low Risk": "#2e8b57"}

st.set_page_config(page_title="Academic Risk Prediction", page_icon="🎓", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#12365a 0%,#1f4e79 55%,#2f78b5 100%);color:#fff;
  padding:1.2rem 1.5rem;border-radius:12px;margin-bottom:1rem}
.hero h1{color:#fff;font-size:1.55rem;margin:0 0 .25rem 0;padding:0}
.hero p{margin:0;opacity:.9;font-size:.95rem}
div[data-testid="stMetric"]{background:#f0f4f8;border-left:4px solid #1f4e79;padding:.6rem .9rem;
  border-radius:8px;box-shadow:0 1px 2px rgba(0,0,0,.06)}
div[data-testid="stMetric"] *{color:#1b2a3a !important}
h2,h3{color:#1f4e79}
.card{border:1px solid #d9e2ec;border-radius:10px;padding:.9rem 1.1rem;background:#fff;height:100%}
.card h4{margin:.1rem 0 .4rem 0;color:#1f4e79}
.pill{display:inline-block;padding:.15rem .6rem;border-radius:999px;font-size:.8rem;color:#fff}
@media (max-width:640px){.hero h1{font-size:1.2rem}.block-container{padding:.6rem}}
</style>""", unsafe_allow_html=True)


# ---------- cached loaders ----------
@st.cache_data
def get_data() -> pd.DataFrame:
    return load_master()


@st.cache_resource
def get_model():
    return prediction.load_model()


@st.cache_resource
def get_explainer():
    """SHAP explainer built once from a background sample of the training-style data."""
    from src.explainability import _make_explainer
    return _make_explainer(get_model(), get_data().sample(500, random_state=42))


@st.cache_resource
def get_kb():
    return rag_assistant.KnowledgeBase()


def load_metrics():
    p = REPORTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def pick_student(df: pd.DataFrame, key: str):
    """Student-ID search + enrollment picker. Returns a single-row DataFrame or None."""
    sid = st.text_input("Student ID", key=f"sid_{key}", placeholder="e.g. 11391")
    if not sid:
        st.info("Enter a student ID from the dataset to begin.")
        return None
    rows = prediction.find_student(df, sid)
    if rows.empty:
        st.error(f"No student found with ID '{sid}'.")
        return None
    labels = [f"{r.code_module} / {r.code_presentation}" for r in rows.itertuples()]
    choice = st.selectbox("Module / presentation", labels, key=f"enr_{key}") if len(rows) > 1 else labels[0]
    return rows.iloc[[labels.index(choice)]]


def explanation_for(row: pd.DataFrame):
    from src.explainability import explain_row
    return explain_row(get_model(), row, explainer=get_explainer())


def risk_badge(label: str, prob: float):
    """Gauge of P(High Risk) with 0-33 / 33-66 / 66-100 colour bands, plus a label pill."""
    color = RISK_COLORS[label]
    g, t = st.columns([1, 1])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Probability of High Risk"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, 33], "color": "#d5efe0"}, {"range": [33, 66], "color": "#fbeccb"},
                         {"range": [66, 100], "color": "#f5d0cc"}],
               "threshold": {"line": {"color": "#1b2a3a", "width": 3}, "value": 50}}))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    g.plotly_chart(fig, use_container_width=True)
    t.markdown(f"<div style='padding-top:2.2rem'><span class='pill' style='background:{color};"
               f"font-size:1.1rem;padding:.35rem 1rem'>{label}</span>"
               f"<p style='margin-top:.8rem'>The model estimates a <b>{prob:.1%}</b> probability that this "
               f"enrolment ends in Fail or Withdrawn. The black line marks the 50% decision threshold.</p></div>",
               unsafe_allow_html=True)


def render_recommendations(row: pd.DataFrame, df: pd.DataFrame, exp: pd.DataFrame):
    recs = recommendations.generate_recommendations(row.iloc[0], df, exp)
    for r in recs:
        tag = "supported by model explanation" if r["model_supported"] else "based on feature thresholds"
        with st.expander(f"{r['area']}  -  {tag}", expanded=True):
            st.markdown(f"**Evidence:** {r['evidence']}")
            st.markdown(f"**Suggestion:** {r['recommendation']}")
    st.caption(recommendations.DISCLAIMER)


def page_overview(df):
    st.header("Overview")
    st.write("This application classifies student enrolments as **High Risk** (Fail/Withdrawn) or "
             "**Low Risk** (Pass/Distinction) from the Open University Learning Analytics Dataset, explains "
             "each prediction with SHAP, suggests study support, and answers questions from the "
             "institution's documents.")
    m = load_metrics()
    c = st.columns(4)
    c[0].metric("Enrolment records", f"{len(df):,}")
    c[1].metric("Distinct students", f"{df['id_student'].nunique():,}")
    if m:
        best = m["models"][m["best_model"]]
        c[2].metric("Best model", m["best_model"])
        c[3].metric("Held-out ROC-AUC", f"{best['roc_auc']:.3f}")
    st.subheader("How it works")
    cards = [("1. Data", "OULAD tables cleaned and merged into one row per enrolment."),
             ("2. Models", "Logistic Regression, Random Forest and XGBoost compared on held-out students."),
             ("3. Explain", "SHAP shows which factors raise or lower each student's risk."),
             ("4. Support", "Recommendations are tied to the student's measured activity."),
             ("5. Assistant", "A document-grounded chatbot answers academic questions with sources.")]
    for col, (title, text) in zip(st.columns(len(cards)), cards):
        col.markdown(f"<div class='card'><h4>{title}</h4>{text}</div>", unsafe_allow_html=True)
    st.info("**Scope:** features are full-course aggregates, so this is academic risk classification, "
            "not a genuine early-warning system. Use the sidebar to explore each section.")


# ---------- pages ----------
def page_dashboard(df):
    st.header("Dashboard")
    with st.expander("Filters", expanded=False):
        f1, f2, f3 = st.columns(3)
        mods = f1.multiselect("Module", sorted(df.code_module.unique()))
        pres = f2.multiselect("Presentation", sorted(df.code_presentation.unique()))
        gen = f3.multiselect("Gender", sorted(df.gender.unique()))
    for col, sel in (("code_module", mods), ("code_presentation", pres), ("gender", gen)):
        if sel:
            df = df[df[col].isin(sel)]
    if df.empty:
        st.warning("No records match the selected filters.")
        return
    counts = df["risk_level"].value_counts()
    c = st.columns(4)
    c[0].metric("Total enrollment records", f"{len(df):,}")
    c[1].metric("Distinct students", f"{df['id_student'].nunique():,}")
    c[2].metric("High Risk", f"{counts.get('High Risk', 0):,}")
    c[3].metric("Low Risk", f"{counts.get('Low Risk', 0):,}")
    st.caption("Risk label derived from final result: Pass/Distinction = Low Risk, Fail/Withdrawn = High Risk.")
    l, r = st.columns(2)
    l.plotly_chart(px.pie(values=counts.values, names=counts.index, color=counts.index, hole=0.45,
                          color_discrete_map=RISK_COLORS, title="Risk distribution"), use_container_width=True)
    mod = df.groupby(["code_module", "risk_level"]).size().reset_index(name="students")
    r.plotly_chart(px.bar(mod, x="code_module", y="students", color="risk_level", barmode="group",
                          color_discrete_map=RISK_COLORS, title="Risk by module"), use_container_width=True)
    st.subheader("Engagement statistics (VLE)")
    eng = ["total_clicks", "active_days", "unique_sites", "interaction_count"]
    st.dataframe(df.groupby("risk_level")[eng].mean().round(1).T.rename_axis("mean by risk level"))
    st.subheader("Assessment statistics")
    ass = ["avg_score", "weighted_score", "assessment_count", "late_submission_count"]
    st.dataframe(df[ass].describe().round(2))
    st.plotly_chart(px.histogram(df[df.has_assessment_data == 1], x="avg_score", color="risk_level", nbins=40,
                                 barmode="overlay", opacity=.7, color_discrete_map=RISK_COLORS,
                                 title="Average assessment score (students with submissions)"),
                    use_container_width=True)
    st.info("`weighted_score` = sum of (score x assessment weight / 100) over submitted assessments. "
            "It is a weighted partial score, not the student's final course grade.")


def page_prediction(df):
    st.header("Student Risk Prediction")
    st.warning("Model scope: **academic risk classification using full-course aggregate features**. "
               "It is not a genuine early-warning predictor, because assessment and VLE aggregates "
               "include activity from the whole course.")
    row = pick_student(df, "pred")
    if row is None:
        return
    info = row.iloc[0]
    a, b = st.columns(2)
    a.subheader("Student information")
    a.table(info[["id_student", "code_module", "code_presentation", "gender", "region", "highest_education",
                  "imd_band", "age_band", "disability", "num_of_prev_attempts", "studied_credits"]].astype(str)
            .rename("value").to_frame())
    b.subheader("Academic and engagement features")
    b.table(info[["avg_score", "weighted_score", "assessment_count", "late_submission_count", "total_clicks",
                  "active_days", "unique_sites", "interaction_count"]].astype(float).round(2).rename("value").to_frame())
    res = prediction.predict(get_model(), row).iloc[0]
    risk_badge(res["predicted_risk"], res["risk_probability"])
    st.caption(f"Actual recorded outcome in dataset: {info['risk_level']}")
    exp = explanation_for(row)
    st.subheader("Why this prediction? (SHAP)")
    show_explanation(exp)
    st.subheader("Suggested support")
    render_recommendations(row, df, exp)


def show_explanation(exp: pd.DataFrame, n: int = 10):
    top = exp.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["shap_value"], y=[f"{f} = {v}" for f, v in zip(top.feature, top.value)],
                           orientation="h",
                           marker_color=["#c0392b" if v > 0 else "#2e8b57" for v in top["shap_value"]]))
    fig.update_layout(title="Red pushes toward High Risk, green toward Low Risk",
                      xaxis_title="SHAP contribution", height=420)
    st.plotly_chart(fig, use_container_width=True)
    up, down = exp[exp.shap_value > 0].head(3), exp[exp.shap_value < 0].head(3)
    st.markdown("**Top factors increasing risk:** " + (", ".join(f"`{f}` ({v})" for f, v in zip(up.feature, up.value)) or "none"))
    st.markdown("**Top factors decreasing risk:** " + (", ".join(f"`{f}` ({v})" for f, v in zip(down.feature, down.value)) or "none"))


def page_performance():
    st.header("Model Performance")
    m = load_metrics()
    if not m:
        st.error("No evaluation report found. Run `python -m src.model_training`.")
        return
    st.caption(f"Evaluated on {m['n_test']:,} held-out enrollments from students never seen in training "
               f"(grouped split, seed {m['seed']}). Positive class: {m['positive_class']}. "
               f"Best model chosen by {m['selection_rule']}: **{m['best_model']}**.")
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "cv_roc_auc_mean"]
    st.dataframe(pd.DataFrame({n: {c: r[c] for c in cols} for n, r in m["models"].items()}).T.round(4),
                 use_container_width=True)
    name = st.selectbox("Model details", list(m["models"]), index=list(m["models"]).index(m["best_model"]))
    r = m["models"][name]
    a, b = st.columns(2)
    cm = r["confusion_matrix"]
    a.plotly_chart(px.imshow(cm, text_auto=True, x=["Low Risk", "High Risk"], y=["Low Risk", "High Risk"],
                             labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues",
                             title=f"Confusion matrix - {name}"), use_container_width=True)
    fig = go.Figure()
    for n, rr in m["models"].items():
        fig.add_scatter(x=rr["roc_curve"]["fpr"], y=rr["roc_curve"]["tpr"], name=f"{n} (AUC {rr['roc_auc']:.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), showlegend=False)
    fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
    b.plotly_chart(fig, use_container_width=True)
    st.text(r["classification_report"])
    st.subheader("Feature importance")
    imp = REPORTS / "shap_importance.csv"
    if imp.exists():
        d = pd.read_csv(imp).head(15).iloc[::-1]
        st.plotly_chart(px.bar(d, x="mean_abs_shap", y="feature", orientation="h",
                               title="Mean |SHAP| (best model)"), use_container_width=True)
    ab = m["ablation_without_late_knowledge_features"]
    st.subheader("Ablation: removing course-completion/timing features")
    st.write(f"{ab['model']} without {', '.join(ab['removed_features'])}: "
             f"accuracy {ab['accuracy']:.3f}, F1 {ab['f1']:.3f}, ROC-AUC {ab['roc_auc']:.3f}. "
             "This shows how much of the performance depends on information only known late in the course.")


def page_shap(df):
    st.header("SHAP Explainability")
    st.subheader("Global explanation")
    imp = REPORTS / "shap_importance.csv"
    if imp.exists():
        d = pd.read_csv(imp).head(15).iloc[::-1]
        st.plotly_chart(px.bar(d, x="mean_abs_shap", y="feature", orientation="h",
                               title="Global feature importance (mean |SHAP|)"), use_container_width=True)
    if (REPORTS / "shap_summary.png").exists():
        st.image(str(REPORTS / "shap_summary.png"), caption="SHAP summary plot (held-out sample)")
    else:
        st.info("SHAP reports not generated yet.")
    st.subheader("Individual explanation")
    row = pick_student(df, "shap")
    if row is not None:
        show_explanation(explanation_for(row), n=15)


def page_recommendations(df):
    st.header("Student Support Recommendations")
    row = pick_student(df, "rec")
    if row is None:
        return
    res = prediction.predict(get_model(), row).iloc[0]
    risk_badge(res["predicted_risk"], res["risk_probability"])
    render_recommendations(row, df, explanation_for(row))


def page_chatbot():
    st.header("Academic Support Chatbot")
    kb = get_kb()
    if kb.is_empty:
        st.warning(rag_assistant.NO_KB)
    else:
        st.caption(f"{len(kb.chunks)} passages indexed. Answers come only from your documents.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    suggestions = ["What is the minimum attendance required?", "How is CGPA calculated?",
                   "What is the penalty for malpractice in examination?",
                   "What is the penalty for late assignment submission?",
                   "How can I plan my study time?"]
    st.caption("Try a question:")
    picked = None
    for col, s in zip(st.columns(len(suggestions)), suggestions):
        if col.button(s, key=f"sugg_{s}", use_container_width=True):
            picked = s
    top = st.columns([6, 1])[1]
    if top.button("Clear chat") and st.session_state.chat:
        st.session_state.chat = []
        st.rerun()
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                names = ", ".join(sorted({s["source"] for s in m["sources"]}))
                st.caption(f"Sources: {names}")
            for s in m.get("sources", []):
                with st.expander(f"Passage from {s['source']} (relevance {s['score']})"):
                    st.write(s["text"])
    q = st.chat_input("Ask about regulations, assignments, exams, support...") or picked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        res = rag_assistant.answer(kb, q)
        st.session_state.chat.append({"role": "assistant", "content": res["answer"], "sources": res["sources"]})
        st.rerun()


def admin_ok() -> bool:
    pw = os.environ.get("ADMIN_PASSWORD")
    if not pw:
        st.warning("Uploads are disabled: no ADMIN_PASSWORD is configured on the server.")
        return False
    entered = st.text_input("Admin password", type="password")
    return bool(entered) and hmac.compare_digest(entered.encode(), pw.encode())


def page_upload():
    st.header("Dataset Upload")
    st.write("Upload a CSV with the same columns as `master_dataset.csv` to validate it and score "
             "the students. Uploaded data is processed in memory only and is not stored.")
    if not admin_ok():
        return
    f = st.file_uploader("CSV file", type="csv")
    if f is None:
        st.caption("Required columns: " + ", ".join(FEATURES))
        return
    try:
        up = pd.read_csv(f)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return
    problems = validate_dataframe(up)
    if problems:
        st.error("Validation failed:")
        for p in problems:
            st.write("- " + p)
        return
    st.success(f"Valid: {len(up):,} rows.")
    out = pd.concat([up, prediction.predict(get_model(), up)], axis=1)
    st.dataframe(out.head(200))
    st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")


# ---------- main ----------
def main():
    st.markdown("<div class='hero'><h1>🎓 Intelligent Academic Risk Prediction and Student Support "
                "Assistant</h1><p>Machine learning, SHAP explainability and a RAG assistant "
                "- M.Tech project</p></div>", unsafe_allow_html=True)
    try:
        df = get_data()
    except FileNotFoundError:
        st.error(f"Dataset not found at {DATA_PATH}")
        return
    pages = ["Overview", "Dashboard", "Student Risk Prediction", "Model Performance", "SHAP Explainability",
             "Support Recommendations", "Academic Support Chatbot", "Dataset Upload"]
    page = st.sidebar.radio("Navigation", pages)
    st.sidebar.caption("OULAD-based project. Model: full-course aggregate risk classification.")
    needs_model = page in ("Student Risk Prediction", "SHAP Explainability", "Support Recommendations",
                           "Dataset Upload")
    if needs_model:
        try:
            get_model()
        except prediction.ModelNotFoundError as exc:
            st.error(str(exc))
            return
    if page == "Overview":
        page_overview(df)
    elif page == "Dashboard":
        page_dashboard(df)
    elif page == "Student Risk Prediction":
        page_prediction(df)
    elif page == "Model Performance":
        page_performance()
    elif page == "SHAP Explainability":
        page_shap(df)
    elif page == "Support Recommendations":
        page_recommendations(df)
    elif page == "Academic Support Chatbot":
        page_chatbot()
    else:
        page_upload()


main()
