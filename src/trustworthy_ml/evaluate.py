"""Evaluation metrics for classification and calibration."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score


def expected_calibration_error(y_true, probabilities, bins: int = 10) -> float:
    """Compute binary expected calibration error."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    confidences = np.maximum(probabilities, 1.0 - probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidences >= lower) & (confidences < upper if upper < 1.0 else confidences <= upper)
        if mask.any():
            bin_accuracy = accuracy_score(y_true[mask], predictions[mask])
            bin_confidence = confidences[mask].mean()
            ece += mask.mean() * abs(bin_accuracy - bin_confidence)
    return float(ece)


def classification_metrics(y_true, probabilities) -> dict[str, float]:
    """Return standard classification and uncertainty-sensitive metrics."""
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "expected_calibration_error": expected_calibration_error(y_true, probabilities),
    }
