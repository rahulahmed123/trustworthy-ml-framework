"""Dataset download, loading, cleaning, and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]

NUMERIC_FEATURES = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL_FEATURES = [c for c in ADULT_COLUMNS if c not in NUMERIC_FEATURES + ["income"]]


@dataclass(frozen=True)
class DatasetSplit:
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer


def download_dataset(url: str, destination: str | Path) -> Path:
    """Download the Adult dataset when it is missing."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(url, path)
    return path


def load_adult_dataset(path: str | Path, sample_limit: int | None = None) -> pd.DataFrame:
    """Load and clean the UCI Adult dataset."""
    frame = pd.read_csv(path, names=ADULT_COLUMNS, na_values="?", skipinitialspace=True)
    frame = frame.dropna().reset_index(drop=True)
    frame["income"] = frame["income"].str.replace(".", "", regex=False).map({"<=50K": 0, ">50K": 1})
    if sample_limit:
        frame = frame.sample(n=min(sample_limit, len(frame)), random_state=42)
    return frame


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing for numeric and categorical Adult features."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def split_dataset(frame: pd.DataFrame, test_size: float, validation_size: float, random_state: int) -> DatasetSplit:
    """Create train/validation/test splits and a reusable preprocessor."""
    X = frame.drop(columns=["income"])
    y = frame["income"].astype(int)
    X_train_valid, X_test, y_train_valid, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    relative_valid_size = validation_size / (1.0 - test_size)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_valid, y_train_valid, test_size=relative_valid_size, stratify=y_train_valid, random_state=random_state
    )
    return DatasetSplit(X_train, X_valid, X_test, y_train, y_valid, y_test, build_preprocessor())


def make_pipeline(model) -> Pipeline:
    """Attach preprocessing to a scikit-learn estimator."""
    return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
