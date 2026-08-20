"""Classical machine-learning baselines."""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from trustworthy_ml.data import make_pipeline


def build_classical_models(random_state: int, names: list[str] | None = None):
    """Create configured classical ML pipelines."""
    catalog = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=random_state, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
        "svm": SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced", random_state=random_state),
    }
    selected = names or list(catalog)
    return {name: make_pipeline(catalog[name]) for name in selected}
