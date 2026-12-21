# How the system works (supervisor walkthrough)

## 1. One-paragraph summary
We take the OULAD dataset, build one row per student enrolment with demographic, registration,
assessment and VLE-engagement features, train classifiers to label the enrolment High/Low Risk,
explain each prediction with SHAP, convert the explained factors into support suggestions, and
offer a document-grounded chatbot - all in one multi-page Flask website (HTML, CSS, JavaScript front end) deployed on Heroku.

## 2. Workflow
1. **Data preparation (notebooks 01-04).** Explore OULAD, build the target `risk_level`
   (Pass/Distinction = Low, Fail/Withdrawn = High), aggregate assessments/registration/VLE per
   enrolment, merge into `master_dataset.csv` (32,593 rows).
2. **Training (`src/model_training.py`).** Split by student ID (no student in both train and test),
   fit Logistic Regression, Random Forest, XGBoost; choose by grouped cross-validation on the
   training set; evaluate once on the held-out students; save everything to `models/` and `reports/`.
3. **Prediction (`src/prediction.py`).** The saved pipeline (preprocessing + model) outputs
   P(High Risk) for a student.
4. **Explanation (`src/explainability.py`).** SHAP values show how much each feature raised or
   lowered that student's risk.
5. **Recommendations (`src/recommendations.py`).** Rules compare the student's values with the
   cohort (lowest-quarter engagement, late submissions...) and attach study advice; advice backed
   by a positive SHAP contribution is flagged.
6. **Chatbot (`src/rag_assistant.py`).** Question -> BM25 search over document chunks -> answer
   from the best passages with sources; refuses when nothing relevant exists.
7. **Website (`app.py`, `templates/`, `static/`).** Flask serves eight pages (Home, Dashboard, Risk Prediction, Model Performance, Explainability, Assistant, Upload, About) and a JSON API; Chart.js draws the charts.
   Recommendations, Chatbot, Dataset Upload (password protected, validates columns).

## 3. Points to state honestly (these strengthen the thesis)
- Features are **full-course aggregates**, so this is *risk classification*, not early warning.
- Some features (no-activity flags, last activity day) essentially reveal withdrawal; an ablation
  without them is reported to show the dependence.
- `weighted_score` is a weighted partial score, not the final grade.
- Student-grouped splitting prevents the same person leaking between train and test.
- All metrics are produced by running the code (`reports/metrics.json`); none are typed in.
- The chatbot answers only from the documents in `knowledge_base/`; it says "not found" otherwise.

## 4. Likely questions
- *Why ROC-AUC for selection?* Threshold-independent, robust to mild imbalance.
- *Why class weights, not SMOTE?* Classes are roughly balanced (53/47).
- *Why BM25 not embeddings?* Lightweight, no GPU/paid API, fits a small Heroku dyno.
- *Is it early warning?* The main model is not. The Early Warning page rebuilds features from the raw tables using
  only data up to day 30/60/90 and compares them with the full-course model on the same held-out students:
  ROC-AUC 0.79 / 0.84 / 0.87 (best early model) vs about 0.98 (full course).
