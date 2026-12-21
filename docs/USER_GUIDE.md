# User Guide

Live app: https://raghu-iarp-9b81296506b4.herokuapp.com/ (the first load after idle can take a few seconds).

| Page | What to do |
|---|---|
| Dashboard | Overview: record counts, risk distribution, risk by module, engagement and assessment statistics |
| Student Risk Prediction | Enter a student ID (e.g. `11391`); pick module/presentation if the student has several; see P(High Risk), the recorded outcome and the SHAP explanation |
| Model Performance | Compare models, view confusion matrix, ROC curves, classification report, feature importance and the ablation |
| SHAP Explainability | Global importance and summary plot; individual explanation for a chosen student |
| Support Recommendations | Study-support suggestions tied to the student's measured values; tagged when the SHAP explanation supports them |
| Academic Support Chatbot | Ask questions; answers come only from documents in `knowledge_base/` and cite sources |
| Dataset Upload | Enter the admin password, upload a CSV with the `master_dataset.csv` columns; invalid files list the missing/non-numeric columns; valid files get predictions you can download. Nothing is stored |

## Reading a SHAP chart
Red bars push the predicted probability of High Risk **up**; green bars push it **down**. The
label shows the feature and the student's value. Contributions are model-based associations,
not proof of cause.

## Adding knowledge-base documents
Put `.txt`, `.md` or `.pdf` files in `knowledge_base/`, commit and deploy
(`git push origin main && git push heroku main`). Use your institution's real documents;
the files shipped there are generic study-skills guides, not institutional policy.

## Troubleshooting
- "Model file not found": run `python -m src.model_training` locally, or redeploy (Heroku trains at build).
- Upload disabled: set `ADMIN_PASSWORD` with `heroku config:set ADMIN_PASSWORD=... -a raghu-iarp`.
- Check logs: `heroku logs --tail -a raghu-iarp`.
