"""Uncertainty-aware decision helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score


def confidence_from_probabilities(probabilities) -> np.ndarray:
    """Return max-class confidence for binary probabilities."""
    probabilities = np.asarray(probabilities)
    return np.maximum(probabilities, 1.0 - probabilities)


def coverage_risk_curve(y_true, probabilities, thresholds: list[float]) -> list[dict[str, float]]:
    """Evaluate selective prediction by abstaining below confidence thresholds."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    confidence = confidence_from_probabilities(probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    rows = []
    for threshold in thresholds:
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        risk = float(1.0 - accuracy_score(y_true[accepted], predictions[accepted])) if accepted.any() else 0.0
        rows.append({"threshold": float(threshold), "coverage": coverage, "risk": risk, "abstained": float(1.0 - coverage)})
    return rows
