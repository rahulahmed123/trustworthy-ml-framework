import numpy as np
import pandas as pd

from trustworthy_ml.data import ADULT_COLUMNS, load_adult_dataset, split_dataset
from trustworthy_ml.evaluate import classification_metrics, expected_calibration_error
from trustworthy_ml.uncertainty import coverage_risk_curve


def test_metrics_are_bounded():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.8, 0.9])
    metrics = classification_metrics(y_true, probabilities)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= expected_calibration_error(y_true, probabilities) <= 1


def test_coverage_risk_curve_has_expected_shape():
    rows = coverage_risk_curve([0, 1, 1], [0.2, 0.6, 0.95], [0.5, 0.8])
    assert [row["threshold"] for row in rows] == [0.5, 0.8]
    assert rows[1]["coverage"] < rows[0]["coverage"]


def test_adult_loader_and_split(tmp_path):
    data = "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K\n"
    path = tmp_path / "adult.data"
    path.write_text(data * 20, encoding="utf-8")
    frame = load_adult_dataset(path)
    assert list(frame.columns) == ADULT_COLUMNS
    assert set(frame["income"]) == {0}
