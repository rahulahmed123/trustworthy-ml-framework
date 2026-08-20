"""End-to-end experiment orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from trustworthy_ml.classical_ml import build_classical_models
from trustworthy_ml.config import ensure_directories, load_config
from trustworthy_ml.data import download_dataset, load_adult_dataset, split_dataset
from trustworthy_ml.deep_learning import train_dropout_mlp
from trustworthy_ml.evaluate import classification_metrics
from trustworthy_ml.explainability import persist_model, save_permutation_importance, save_shap_summary
from trustworthy_ml.uncertainty import coverage_risk_curve


def prepare_data(config):
    """Download, load, and split configured data."""
    download_dataset(config["data"]["url"], config["data"]["local_path"])
    frame = load_adult_dataset(config["data"]["local_path"], config["data"].get("sample_limit"))
    return split_dataset(frame, config["data"]["test_size"], config["data"]["validation_size"], config["project"]["random_state"])


def run_classical(config, split) -> dict[str, dict[str, float]]:
    """Train and evaluate classical models."""
    output_dir = Path(config["project"]["output_dir"])
    model_dir = Path(config["project"]["model_dir"])
    metrics = {}
    for name, model in build_classical_models(config["project"]["random_state"], config["classical_ml"].get("models")).items():
        model.fit(split.X_train, split.y_train)
        probabilities = model.predict_proba(split.X_test)[:, 1]
        metrics[name] = classification_metrics(split.y_test, probabilities)
        pd.DataFrame(coverage_risk_curve(split.y_test, probabilities, config["uncertainty"]["confidence_thresholds"])).to_csv(
            output_dir / f"{name}_coverage_risk.csv", index=False
        )
        persist_model(model, model_dir / f"{name}.joblib")
    return metrics


def run_deep_learning(config, split) -> dict[str, float] | None:
    """Train and evaluate the neural model when enabled."""
    if not config["deep_learning"].get("enabled", True):
        return None
    preprocessor = split.preprocessor.fit(split.X_train)
    X_train = preprocessor.transform(split.X_train)
    X_valid = preprocessor.transform(split.X_valid)
    X_test = preprocessor.transform(split.X_test)
    result = train_dropout_mlp(X_train, split.y_train, X_valid, split.y_valid, X_test, config["deep_learning"], config["project"]["random_state"])
    metrics = classification_metrics(split.y_test, result.test_probabilities)
    output_dir = Path(config["project"]["output_dir"])
    pd.DataFrame({"probability": result.test_probabilities, "epistemic_uncertainty": result.epistemic_uncertainty}).to_csv(
        output_dir / "deep_learning_predictions.csv", index=False
    )
    pd.DataFrame(coverage_risk_curve(split.y_test, result.test_probabilities, config["uncertainty"]["confidence_thresholds"])).to_csv(
        output_dir / "deep_learning_coverage_risk.csv", index=False
    )
    return metrics


def run_explainability(config, split) -> None:
    """Generate XAI artifacts for the random forest model."""
    if not config["xai"].get("enabled", True):
        return
    output_dir = Path(config["project"]["output_dir"])
    model = build_classical_models(config["project"]["random_state"], ["random_forest"])["random_forest"]
    model.fit(split.X_train, split.y_train)
    save_permutation_importance(model, split.X_test, split.y_test, output_dir / "permutation_importance", config["project"]["random_state"])
    try:
        save_shap_summary(model, split.X_test, output_dir / "shap_summary.png", config["xai"]["max_explanation_samples"])
    except Exception as exc:  # third-party explainers may not support every runtime combination
        (output_dir / "shap_warning.txt").write_text(f"SHAP explanation skipped: {exc}\n", encoding="utf-8")


def run_all(config_path: str) -> dict[str, object]:
    """Run the complete project workflow."""
    config = load_config(config_path)
    ensure_directories(config)
    split = prepare_data(config)
    metrics = {"classical": run_classical(config, split)}
    deep_metrics = run_deep_learning(config, split)
    if deep_metrics is not None:
        metrics["deep_learning"] = deep_metrics
    run_explainability(config, split)
    metrics_path = Path(config["project"]["output_dir"]) / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
