# Intelligent Academic Risk Prediction and Student Support Assistant

M.Tech project: machine-learning risk classification, SHAP explanations, rule-based support
recommendations and a RAG assistant, delivered as a multi-page Flask website deployable on Heroku.

> **Scope statement.** The model performs **academic risk classification using full-course
> aggregate features**. It is *not* a genuine early-warning system, because assessment and VLE
> aggregates include activity from the whole course. See [Methodology](#methodology-and-limitations).

## 1. Problem statement
Students who fail or withdraw are often identified too late. This project builds a tool that
classifies enrolments as **High Risk** (Fail/Withdrawn) or **Low Risk** (Pass/Distinction),
explains *why*, and suggests study-support actions.

## 2. Objectives
1. Build and compare Logistic Regression, Random Forest and XGBoost classifiers.
2. Explain predictions globally and per student with SHAP.
3. Turn the explained risk factors into support recommendations.
4. Answer student questions from institutional documents (RAG), without inventing policy.
5. Provide an interactive dashboard and deploy it on Heroku.

## 3. Dataset
[Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset).
One row = one **enrolment** (`code_module` + `code_presentation` + `id_student`), 32,593 rows,
28,785 distinct students (students can enrol more than once). Target `risk_level` is derived from
`final_result` (Pass/Distinction -> Low Risk, Fail/Withdrawn -> High Risk).
Processed files are in `data/processed/`; the raw OULAD tables are not included.

## 4. Architecture
```mermaid
flowchart LR
  A[OULAD raw tables] --> B[Notebooks 01-04: cleaning, features, merge]
  B --> C[(master_dataset.csv)]
  C --> D[model_training.py: grouped split, 3 models, CV, evaluation]
  D --> E[models/best_model.joblib + reports/]
  E --> F[Flask app.py + templates + JS]
  C --> F
  F --> G[prediction.py]
  F --> H[explainability.py - SHAP]
  H --> I[recommendations.py]
  J[knowledge_base/ documents] --> K[rag_assistant.py - BM25 retrieval] --> F
```

## 5. Technology stack
Python 3.12, pandas, scikit-learn, XGBoost (optional), SHAP, Flask, Gunicorn, Chart.js (HTML/CSS/JS front end), Matplotlib,
pypdf, joblib, pytest. Heroku (Python buildpack).

## 6. Data preprocessing
Notebook 02 keeps the enrolment grain, fills `imd_band` with `Unknown` and drops `final_result`.
Inside the model pipeline (fitted on training data only): median imputation + standard scaling
for numeric columns, most-frequent imputation + one-hot encoding (unseen categories ignored)
for categorical columns. `id_student` is never a feature.

## 7. Feature engineering
Notebook 03/04: assessment (average/max/min/std score, count, `weighted_score`, late and banked
counts), registration (`registration_days_before_start`, missing flag) and VLE engagement
(clicks, interactions, active days, unique sites, first/last activity day, span). Missing
assessment/VLE data means *no recorded activity*, so counts are 0 and availability flags are added.
`date_unregistration` is excluded because it would leak the outcome.

## 8. Machine learning algorithms
Logistic Regression (baseline), Random Forest, XGBoost (skipped automatically if its native
library cannot load). Class imbalance (about 53% High / 47% Low) is handled with balanced class weights.
Train/test split is a **grouped split by `id_student`** (seed 42, 80/20) so no student appears in both.
Model selection uses 3-fold grouped CV ROC-AUC on the training set only.

## 9. Model evaluation
Accuracy, precision, recall, F1, ROC-AUC, confusion matrix and classification report are computed
on held-out students by `python -m src.model_training` and written to `reports/`
(`metrics.json`, `model_comparison.csv`, plots). **No figures are quoted here; open the app's
Model Performance page or `reports/` for the values produced by the actual run.**

## Methodology and limitations
- `weighted_score` = sum of `score x assessment weight / 100` over *submitted* assessments. It is a
  partial weighted score (can exceed 100), **not** the final course grade.
- `has_assessment_data` / `has_vle_data` / `first_activity_day` / `last_activity_day` /
  `activity_span_days` mostly reveal whether a student stayed in the course, which is known only
  late. An **ablation** (same model without these features) is reported next to the main results.
- **Early-warning experiment (implemented):** `src/early_features.py` rebuilds features from the raw tables using only
  records dated on or before day 30/60/90, and `src/early_warning.py` compares models on those features with the
  full-course model on the *same held-out enrolments*. See the next section.

## Early-warning experiment (day 30 / 60 / 90)
Features use only records dated on or before the cutoff (clicks, active days, submissions, scores, late submissions,
assessments due vs submitted, 14-day engagement trend, registration timing, demographics). Students who had
already unregistered by the cutoff are excluded because their outcome is already known. The split is the same
student-grouped split as the baseline, and no model is selected on the test set.

| Cutoff | Enrolments kept* | Best early model (XGBoost) ROC-AUC / F1 / accuracy | Full-course model on the same held-out enrolments ROC-AUC / F1 / accuracy |
|---|---|---|---|
| Day 30 | 27,466 | 0.790 / 0.661 / 0.724 | 0.983 / 0.933 / 0.944 |
| Day 60 | 26,361 | 0.836 / 0.701 / 0.772 | 0.981 / 0.927 / 0.942 |
| Day 90 | 25,562 | 0.866 / 0.723 / 0.799 | 0.979 / 0.921 / 0.940 |

\*Enrolments still registered at the cutoff (32,593 in total). Values come from `reports/early_warning.json`, produced
by the Heroku build. **Reading:** a real early-warning model is clearly useful but much weaker (ROC-AUC 0.79 at day 30,
0.87 at day 90) than the full-course model (about 0.98), so most of the headline accuracy depends on activity that
happens after the point where anyone could act. Results are from one split of one dataset.

Rebuilding the early features needs the raw OULAD tables (not in the repo, 450 MB `studentVle.csv`):
download them from the [UCI mirror](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
into `data/raw/`, then run `python -m src.early_features --raw data/raw --out data/processed`.
The resulting `data/processed/early_features_day*.csv` files are committed, so Heroku does not need the raw data.

## 10. SHAP explainability
`src/explainability.py` computes SHAP values from the saved model (TreeExplainer / LinearExplainer),
aggregates one-hot columns back to the original feature, and reports which features push a
student's P(High Risk) up or down. Global plots are in `reports/`.

## 11. Recommendation engine
`src/recommendations.py` maps *measured* weaknesses (percentile-based thresholds on the real data)
to study-support actions (practice assessments, planning, regular VLE use, consistent schedule,
workload). A suggestion is tagged "supported by model explanation" when the related feature has a
positive SHAP contribution for that student. Suggestions are not diagnoses.

## 12. RAG assistant
`src/rag_assistant.py`: ingest `.txt/.md/.pdf` from `knowledge_base/`, chunk (120 words, 30 overlap),
BM25 retrieval, extractive answer with sources. If `ANTHROPIC_API_KEY` is set, the passages are
sent to an LLM instructed to answer only from them. Unanswerable questions return
"not found"; an empty folder is reported as an empty knowledge base. The documents in `knowledge_base/` (regulations, examination rules, student-support guidelines, study skills) are the only source the assistant answers from; edit or add files there to match your institution.

## 13. Screenshots
Captured from the deployed application (https://raghu-iarp-9b81296506b4.herokuapp.com/).

| | |
|---|---|
| **Home** ![Home](docs/screenshots/01-home.png) | **Dashboard** ![Dashboard](docs/screenshots/02-dashboard.png) |
| **Risk prediction with SHAP and support plan** ![Risk prediction](docs/screenshots/03-risk-prediction.png) | **Model performance** ![Model performance](docs/screenshots/04-model-performance.png) |
| **Early-warning experiment** ![Early warning](docs/screenshots/05-early-warning.png) | **Explainability** ![Explainability](docs/screenshots/06-explainability.png) |
| **Support assistant** ![Assistant](docs/screenshots/07-assistant.png) | **Dataset upload** ![Upload](docs/screenshots/08-upload.png) |
| **About and methodology** ![About](docs/screenshots/09-about.png) | **Mobile layout** ![Mobile](docs/screenshots/10-mobile-prediction.png) |

## 14. Local installation
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.model_training        # trains models, writes models/ and reports/
flask --app app run
python -m pytest tests
```

## 15. Heroku deployment
```bash
heroku login
heroku create <app-name>
heroku config:set ADMIN_PASSWORD=<choose>        # optional: ANTHROPIC_API_KEY=<key>
git push heroku main
heroku logs --tail
```
- `.python-version` pins Python 3.12 (the `runtime.txt` file is deprecated).
- `Procfile` runs Gunicorn, which binds to Heroku's `$PORT` automatically.
- `bin/post_compile` trains the models during the build, so artifacts exist at runtime
  (the dyno filesystem is ephemeral; Heroku has no free dynos, so check current pricing).

## 16. Future enhancements
Richer early-warning models (sequence/trend features, more cutoffs such as day 15 and 120, repeated
splits for confidence intervals); probability calibration; fairness analysis across demographic groups;
vector-embedding retrieval; persistent storage for uploads/knowledge base; user authentication.

## Documentation
- [System walkthrough for supervisor](docs/SYSTEM_EXPLAINED.md)
- [Methodology and results](docs/METHODOLOGY_AND_RESULTS.md)
- [Data dictionary](docs/DATA_DICTIONARY.md)
- [User guide](docs/USER_GUIDE.md)
- [Deployment](docs/DEPLOYMENT.md)
