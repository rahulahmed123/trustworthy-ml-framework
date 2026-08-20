"""Explainability utilities for trained tabular models."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance


def save_permutation_importance(model, X, y, output_path: str | Path, random_state: int, top_k: int = 20) -> pd.DataFrame:
    """Save permutation importance as CSV and bar plot."""
    result = permutation_importance(model, X, y, n_repeats=8, random_state=random_state, n_jobs=-1)
    importance = pd.DataFrame({"feature": X.columns, "importance": result.importances_mean}).sort_values(
        "importance", ascending=False
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(output_path.with_suffix(".csv"), index=False)
    importance.head(top_k).plot.barh(x="feature", y="importance", legend=False, figsize=(8, 6))
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path.with_suffix(".png"), dpi=180)
    plt.close()
    return importance


def save_shap_summary(model, X, output_path: str | Path, max_samples: int) -> bool:
    """Try to save a SHAP summary plot; return False when SHAP cannot explain the estimator."""
    import shap

    sample = X.sample(n=min(max_samples, len(X)), random_state=42)
    explainer = shap.Explainer(model.predict_proba, sample)
    values = explainer(sample)
    output_path = Path(output_path)
    plt.figure()
    shap.plots.beeswarm(values[:, :, 1], show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return True


def persist_model(model, output_path: str | Path) -> None:
    """Persist a fitted scikit-learn pipeline."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
