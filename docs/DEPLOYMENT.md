# Deployment (Heroku)

- App: `raghu-iarp` (team jcb7, region eu, stack heroku-24), Basic dyno.
- Python pinned by `.python-version` (3.12); `runtime.txt` is deprecated by Heroku.
- `Procfile`: `gunicorn app:app --workers 1 --threads 4 --timeout 120 --preload` (Gunicorn binds to `$PORT`)
- `bin/post_compile`: trains the models, then runs the tests (non-fatal) during the build, so
  `models/` and `reports/` exist in the slug. The dyno filesystem is ephemeral; anything written at
  runtime (uploads, extra knowledge-base files) is lost on restart.
- Slug size about 264 MB (limit 500 MB). Basic dyno has 512 MB RAM; SHAP is imported lazily.

## Config Vars
| Name | Purpose |
|---|---|
| ADMIN_PASSWORD | Unlocks Dataset Upload (set) |
| ANTHROPIC_API_KEY | Optional LLM-written chatbot answers |
| LLM_MODEL | Optional model override |

## Redeploy
```bash
git push origin main      # GitHub
git push heroku main      # build + deploy (retrains models)
heroku logs --tail -a raghu-iarp
```
Never commit `.env`; it is git-ignored.
