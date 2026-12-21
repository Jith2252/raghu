# Methodology and Results

All values below were produced by `python -m src.model_training` during the Heroku build
(run on 2026-12-22) and are stored in `reports/` on the deployed app. They are not hand-entered.
Re-running training can change them slightly if the data or code changes.

## Experimental setup
- Data: `master_dataset.csv`, target High Risk = 1.
- Split: 80/20 `GroupShuffleSplit` on `id_student` (seed 42); no student in both sets (asserted in code).
- Preprocessing inside the pipeline, fitted on training data only.
- Imbalance: classes are about 53% High / 47% Low; `class_weight="balanced"` for LR/RF.
- Model selection: 3-fold `GroupKFold` ROC-AUC on the training set; test set used once for reporting.

## Results (held-out students)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9419 | 0.9746 | 0.9132 | 0.9429 | 0.9835 | 0.9860 |
| Random Forest | 0.9410 | 0.9824 | 0.9038 | 0.9414 | 0.9850 | 0.9857 |
| XGBoost (selected) | 0.9529 | 0.9781 | 0.9311 | 0.9540 | 0.9878 | 0.9882 |
| XGBoost, ablation* | 0.9461 | 0.9718 | 0.9241 | 0.9474 | 0.9857 | - |

\*Ablation removes `has_assessment_data`, `has_vle_data`, `first_activity_day`, `last_activity_day`,
`activity_span_days`. Confusion matrices, ROC curves, classification reports and SHAP plots are
in `reports/` and on the app's Model Performance and SHAP pages.

## Interpretation and threats to validity
1. **Full-course aggregates.** Scores, clicks and active days summarise the entire course, so a
   student who withdrew early naturally has little activity. High performance therefore partly
   reflects *outcome-correlated activity*, not advance warning.
2. **Ablation shows limited drop** (AUC 0.9878 -> 0.9857) because other aggregates
   (`total_clicks`, `weighted_score`, `assessment_count`) carry the same information.
3. **Not early warning.** The main model uses full-course aggregates. The separate early-warning experiment below
   rebuilds features using only data up to day 30/60/90 and compares them on the same held-out students.
4. **Generalisation.** One dataset (OULAD), one random grouped split; no fairness audit or
   probability calibration yet.
5. `weighted_score` is a partial weighted score, not a grade.

## Recommendation engine validity
Thresholds are cohort percentiles (e.g. lowest quarter of clicks). Recommendations are study-support
suggestions and have not been validated for their effect on student outcomes.

## Early-warning experiment (time-windowed features)
Implemented in `src/early_features.py` (pandas only) and `src/early_warning.py`. All features use records dated
<= cutoff; students unregistered by the cutoff are excluded (5,127 / 6,232 / 7,031 of 32,593 at day 30 / 60 / 90).
Same student-grouped split (seed 42); the full-course model is evaluated on exactly the same held-out enrolments.

| Cutoff | Enrolments kept* | Best early model (XGBoost) ROC-AUC / F1 / accuracy | Full-course model on the same held-out enrolments ROC-AUC / F1 / accuracy |
|---|---|---|---|
| Day 30 | 27,466 | 0.790 / 0.661 / 0.724 | 0.983 / 0.933 / 0.944 |
| Day 60 | 26,361 | 0.836 / 0.701 / 0.772 | 0.981 / 0.927 / 0.942 |
| Day 90 | 25,562 | 0.866 / 0.723 / 0.799 | 0.979 / 0.921 / 0.940 |

Per-model results (ROC-AUC, held-out students): day 30 LR 0.777, RF 0.785, XGB 0.790; day 60 LR 0.826, RF 0.834,
XGB 0.836; day 90 LR 0.852, RF 0.865, XGB 0.866. Full details: `reports/early_warning.json` and the Early Warning page.

**Interpretation.** Performance rises with more observed days but stays well below the full-course model, which
means the full-course accuracy partly reflects outcome-correlated activity that occurs later. Leakage checks
(unit tests plus an independent recomputation of one student's day-30 clicks from the raw file: 591 clicks by day 30
vs 1,492 full course) confirm no post-cutoff data is used. Limits: one dataset, one split, no calibration or fairness audit.
