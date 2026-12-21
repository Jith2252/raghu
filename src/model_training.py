"""Train, compare and persist the risk models. Run: python -m src.model_training

All numbers written to reports/ come from actually running this script on
data/processed/master_dataset.csv - nothing is hardcoded.
"""
import json
import logging
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline

from src.preprocessing import (FEATURES, LATE_KNOWLEDGE, ROOT, TARGET, build_preprocessor,
                               load_master, make_target)

log = logging.getLogger("training")
MODELS_DIR, REPORTS_DIR = ROOT / "models", ROOT / "reports"
SEED = 42


def get_models() -> dict:
    """Class balance is ~53/47, so class_weight='balanced' is sufficient."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=1, random_state=SEED),
    }
    try:  # XGBoost is optional: skipped if the native library cannot be loaded
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                          subsample=0.8, colsample_bytree=0.8, n_jobs=1,
                                          eval_metric="logloss", random_state=SEED)
    except Exception as exc:  # ImportError / XGBoostError
        log.warning("XGBoost unavailable, skipping: %s", str(exc)[:120])
    return models


def make_pipeline(model, features=None) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(features)), ("model", model)])


def evaluate(pipe, X, y) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, proba)
    step = max(1, len(fpr) // 200)  # thin the curve for compact JSON
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "classification_report": classification_report(y, pred, target_names=["Low Risk", "High Risk"]),
        "roc_curve": {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()},
    }


def plot_confusion(cm, name, path):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(np.array(cm)):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["Low Risk", "High Risk"])
    ax.set_yticks([0, 1], ["Low Risk", "High Risk"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix - {name}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore")
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_master()
    X, y, groups = df[FEATURES], make_target(df), df["id_student"]

    # Split by student so the same id_student never appears in both train and test.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    assert not set(groups.iloc[tr]) & set(groups.iloc[te]), "student overlap between train/test"
    log.info("train=%d test=%d (no shared students)", len(tr), len(te))

    results, fitted = {}, {}
    cv = GroupKFold(n_splits=3)
    for name, model in get_models().items():
        pipe = make_pipeline(model)
        # Model selection uses grouped CV on the TRAIN set only; the test set stays untouched.
        cv_auc = cross_val_score(pipe, X_tr, y_tr, groups=groups.iloc[tr], cv=cv,
                                 scoring="roc_auc", n_jobs=1)
        pipe.fit(X_tr, y_tr)
        results[name] = {"cv_roc_auc_mean": float(cv_auc.mean()), "cv_roc_auc_std": float(cv_auc.std()),
                         **evaluate(pipe, X_te, y_te)}
        fitted[name] = pipe
        slug = name.lower().replace(" ", "_")
        joblib.dump(pipe, MODELS_DIR / f"{slug}.joblib")
        (REPORTS_DIR / f"classification_report_{slug}.txt").write_text(results[name]["classification_report"])
        log.info("%s: test AUC=%.4f F1=%.4f (CV AUC %.4f)", name, results[name]["roc_auc"],
                 results[name]["f1"], cv_auc.mean())

    best = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    joblib.dump(fitted[best], MODELS_DIR / "best_model.joblib")
    plot_confusion(results[best]["confusion_matrix"], best, REPORTS_DIR / "confusion_matrix_best.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    for n, r in results.items():
        ax.plot(r["roc_curve"]["fpr"], r["roc_curve"]["tpr"], label=f"{n} (AUC={r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(); ax.set_title("ROC curves (held-out students)")
    fig.tight_layout(); fig.savefig(REPORTS_DIR / "roc_curves.png", dpi=130); plt.close(fig)

    # Ablation: same best model type WITHOUT features that reveal course completion/timing.
    # Shows how much performance depends on information only known late in the course.
    keep = [f for f in FEATURES if f not in LATE_KNOWLEDGE]
    abl = make_pipeline(get_models()[best], keep).fit(X_tr[keep], y_tr)
    ablation = {"model": best, "removed_features": LATE_KNOWLEDGE, **evaluate(abl, X_te[keep], y_te)}

    metrics = {"best_model": best, "selection_rule": "highest mean grouped-CV ROC-AUC on train set",
               "n_train": len(tr), "n_test": len(te), "seed": SEED, "positive_class": "High Risk",
               "models": results, "ablation_without_late_knowledge_features": ablation}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "cv_roc_auc_mean"]
    comp = pd.DataFrame({n: {c: r[c] for c in cols} for n, r in results.items()}).T.round(4)
    comp.loc[f"{best} (ablation)"] = [ablation[c] for c in cols[:-1]] + [np.nan]
    comp.round(4).to_csv(REPORTS_DIR / "model_comparison.csv")
    log.info("\n%s\nBest model: %s", comp, best)

    # Held-out rows double as the SHAP background / reproducibility record.
    X_te.assign(**{TARGET: df[TARGET].iloc[te]}).to_csv(REPORTS_DIR / "test_split.csv", index=False)

    try:  # SHAP artifacts; a failure here must not break the build
        from src.explainability import generate_global_reports
        generate_global_reports(fitted[best], X_te, REPORTS_DIR)
    except Exception as exc:
        log.warning("SHAP report generation failed: %s", exc)


if __name__ == "__main__":
    main()
