"""SHAP explanations computed from the trained pipeline (nothing hardcoded)."""
import numpy as np
import pandas as pd

from src.preprocessing import CATEGORICAL, FEATURES


def _clean(names):
    return [n.split("__", 1)[1] if "__" in n else n for n in names]


def _make_explainer(pipe, background: pd.DataFrame):
    import shap
    model = pipe.named_steps["model"]
    Xb = pipe.named_steps["prep"].transform(background[FEATURES])
    if hasattr(model, "coef_"):
        return shap.LinearExplainer(model, Xb)
    return shap.TreeExplainer(model)


def _high_risk_values(sv):
    """Normalise SHAP output shapes to (n_rows, n_features) for the High Risk class."""
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    return sv[:, :, -1] if sv.ndim == 3 else sv


def shap_values(pipe, X: pd.DataFrame, explainer=None, background=None):
    prep = pipe.named_steps["prep"]
    Xt = prep.transform(X[FEATURES])
    explainer = explainer or _make_explainer(pipe, background if background is not None else X)
    return _high_risk_values(explainer.shap_values(Xt)), Xt, _clean(prep.get_feature_names_out())


def to_original_feature(name: str) -> str:
    """Map a one-hot column like 'gender_M' back to its source column 'gender'."""
    for c in CATEGORICAL:
        if name == c or name.startswith(c + "_"):
            return c
    return name


def explain_row(pipe, row: pd.DataFrame, explainer=None, background=None) -> pd.DataFrame:
    """Per-original-feature SHAP contribution to P(High Risk) for one student.
    Positive = pushes toward High Risk, negative = pushes toward Low Risk."""
    sv, _, names = shap_values(pipe, row, explainer, background)
    s = pd.Series(sv[0], index=[to_original_feature(n) for n in names]).groupby(level=0).sum()
    out = pd.DataFrame({"feature": s.index, "shap_value": s.values})
    out["value"] = [row.iloc[0][f] for f in out["feature"]]
    out["direction"] = np.where(out["shap_value"] > 0, "increases risk", "decreases risk")
    return out.reindex(out["shap_value"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def global_importance(pipe, X: pd.DataFrame, n: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Mean |SHAP| per original feature on a sample of rows."""
    sample = X.sample(min(n, len(X)), random_state=seed)
    sv, _, names = shap_values(pipe, sample, background=sample)
    df = pd.DataFrame(np.abs(sv), columns=[to_original_feature(c) for c in names])
    imp = df.T.groupby(level=0).sum().T.mean().sort_values(ascending=False)
    return imp.rename("mean_abs_shap").rename_axis("feature").reset_index()


def generate_global_reports(pipe, X_test: pd.DataFrame, out_dir) -> None:
    """Write SHAP summary + importance PNGs and a CSV into reports/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    sample = X_test.sample(min(1500, len(X_test)), random_state=42)
    sv, Xt, names = shap_values(pipe, sample, background=sample)
    shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()

    imp = global_importance(pipe, X_test)
    imp.to_csv(out_dir / "shap_importance.csv", index=False)
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#1f4e79")
    ax.set_xlabel("Mean |SHAP value|"); ax.set_title("Global feature importance")
    fig.tight_layout(); fig.savefig(out_dir / "feature_importance.png", dpi=130); plt.close(fig)
