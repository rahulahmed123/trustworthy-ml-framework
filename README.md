# Uncertainty-Aware Explainable Machine Learning for Reliable Decision-Making

A complete, reproducible project for building reliable decision-making models on the UCI Adult Income dataset. The project includes:

- **Data ingestion** from the UCI Adult dataset URL
- **Classical machine learning** baselines
- **Deep learning** with Monte Carlo dropout uncertainty
- **Uncertainty-aware decisions** through abstention based on prediction confidence
- **Explainable AI (XAI)** with SHAP, permutation importance, and optional LIME explanations
- **Experiment orchestration** through a single command-line entry point

Dataset: <https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data>

## Project layout

```text
trustworthy-ml-framework/
├── configs/
│   └── default.yaml
├── data/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── src/
│   └── trustworthy_ml/
│       ├── cli.py
│       ├── config.py
│       ├── data.py
│       ├── deep_learning.py
│       ├── evaluate.py
│       ├── explainability.py
│       ├── classical_ml.py
│       ├── pipeline.py
│       └── uncertainty.py
├── tests/
│   └── test_core.py
├── requirements.txt
└── pyproject.toml
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m trustworthy_ml.cli run --config configs/default.yaml
```

The default pipeline downloads the Adult dataset if it is not already present, trains classical and neural models, evaluates uncertainty-aware abstention behavior, and saves metrics and plots under `reports/`.

## Main commands

```bash
# Run the full workflow
python -m trustworthy_ml.cli run --config configs/default.yaml

# Download only
python -m trustworthy_ml.cli download --config configs/default.yaml

# Train classical models only
python -m trustworthy_ml.cli classical --config configs/default.yaml

# Train deep learning model only
python -m trustworthy_ml.cli deep --config configs/default.yaml

# Generate XAI outputs from trained models
python -m trustworthy_ml.cli explain --config configs/default.yaml
```

If running directly from a source checkout without installing the package, use:

```bash
PYTHONPATH=src python -m trustworthy_ml.cli run --config configs/default.yaml
```

## Methodology

1. Load and clean the UCI Adult dataset.
2. Build a preprocessing pipeline for categorical one-hot encoding and numeric scaling.
3. Train classical models: logistic regression, random forest, gradient boosting, and calibrated SVM.
4. Train a neural network with dropout and estimate uncertainty using repeated stochastic forward passes.
5. Report accuracy, precision, recall, F1, ROC-AUC, Brier score, expected calibration error, and coverage-risk curves.
6. Generate model explanations using SHAP when installed, plus permutation importance fallback outputs.

## Notes

The Adult dataset contains demographic attributes. Results must be interpreted cautiously because historical census records encode social and economic bias. This project is intended for responsible ML experimentation and teaching, not automated high-stakes decision-making.
