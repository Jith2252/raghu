# Data Dictionary - `data/processed/master_dataset.csv`

One row = one enrolment (`code_module` + `code_presentation` + `id_student`). 32,593 rows,
28,785 distinct students, no missing values, no duplicate enrolments.

| Column | Type | Source | Meaning |
|---|---|---|---|
| code_module, code_presentation | categorical | studentInfo | Course module and presentation (e.g. AAA / 2013J) |
| id_student | identifier | studentInfo | Student ID. **Not a model feature**; used only to group the train/test split |
| gender, region, highest_education, imd_band, age_band, disability | categorical | studentInfo | Demographics (`imd_band` missing values filled with `Unknown`) |
| num_of_prev_attempts | numeric | studentInfo | Previous attempts at this module |
| studied_credits | numeric | studentInfo | Credits studied concurrently |
| risk_level | **target** | derived | Pass/Distinction = Low Risk; Fail/Withdrawn = High Risk |
| avg_score, max_score, min_score, score_std | numeric | assessments | Statistics of submitted assessment scores (0-100) |
| assessment_count | numeric | assessments | Number of submitted assessments |
| weighted_score | numeric | assessments | Sum of score x weight / 100 over submitted assessments. A partial weighted score (max seen 200), **not the final grade** |
| late_submission_count | numeric | assessments | Submissions after the assessment due date |
| banked_assessment_count | numeric | assessments | Banked (transferred) assessments |
| registration_days_before_start | numeric | registration | Registration day relative to course start (median-filled) |
| registration_missing | flag | registration | 1 if registration date was missing |
| total_clicks, avg_clicks_per_event, interaction_count | numeric | VLE | Click totals / mean / number of events |
| active_days, unique_sites | numeric | VLE | Distinct days active / distinct resources visited |
| first_activity_day, last_activity_day, activity_span_days | numeric | VLE | Timing of first/last activity (full course) |
| has_assessment_data, has_vle_data | flag | derived | 1 if any assessment / VLE record exists. Missing = no activity, filled with 0 |

## Excluded on purpose
- `final_result` - defines the target (leakage).
- `date_unregistration` - reveals withdrawal (leakage).
- `id_student` - identifier.

## Known caveat
All assessment and VLE columns aggregate the **whole course**, so predictions are risk
classification, not early warning.

## Early-warning files - `data/processed/early_features_day{30,60,90}.csv`
Same enrolment grain and target, but every activity/assessment column uses only records dated on or before the cutoff day.
Enrolments already unregistered by the cutoff are removed. Extra columns: `clicks_last_14_days`, `clicks_prev_14_days`
(engagement trend), `assessments_due` (assessments with a due date <= cutoff in that module presentation),
`assessments_submitted`, `submitted_on_time_window`, `submission_rate`, `has_submissions`.
Built by `python -m src.early_features` from the raw OULAD tables (`data/raw/`, not committed).
