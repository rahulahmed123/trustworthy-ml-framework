"""PyTorch neural network with Monte Carlo dropout uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DropoutMLP(nn.Module):
    """Small tabular MLP that keeps dropout available for uncertainty sampling."""

    def __init__(self, input_dim: int, hidden_layers: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_layers:
            layers.extend([nn.Linear(previous, width), nn.ReLU(), nn.BatchNorm1d(width), nn.Dropout(dropout)])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


@dataclass
class DeepLearningResult:
    model: DropoutMLP
    valid_probabilities: np.ndarray
    test_probabilities: np.ndarray
    epistemic_uncertainty: np.ndarray


def _tensorize(X, y=None):
    x_tensor = torch.tensor(np.asarray(X), dtype=torch.float32)
    if y is None:
        return x_tensor
    return TensorDataset(x_tensor, torch.tensor(np.asarray(y), dtype=torch.float32))


def train_dropout_mlp(X_train, y_train, X_valid, y_valid, X_test, config: dict, seed: int) -> DeepLearningResult:
    """Train an MLP and return MC-dropout predictive means and uncertainty."""
    torch.manual_seed(seed)
    model = DropoutMLP(X_train.shape[1], config["hidden_layers"], config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(_tensorize(X_train, y_train), batch_size=config["batch_size"], shuffle=True)
    best_state = None
    best_loss = float("inf")
    stale_epochs = 0
    valid_x = _tensorize(X_valid)
    valid_y = torch.tensor(np.asarray(y_valid), dtype=torch.float32)

    for _ in range(config["epochs"]):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid_loss = loss_fn(model(valid_x), valid_y).item()
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config["patience"]:
                break
    if best_state:
        model.load_state_dict(best_state)
    valid_prob, _ = mc_dropout_predict(model, X_valid, config["mc_samples"])
    test_prob, epistemic = mc_dropout_predict(model, X_test, config["mc_samples"])
    return DeepLearningResult(model, valid_prob, test_prob, epistemic)


def mc_dropout_predict(model: DropoutMLP, X, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Estimate predictive mean and epistemic uncertainty with MC dropout."""
    model.train()
    x_tensor = _tensorize(X)
    draws = []
    with torch.no_grad():
        for _ in range(samples):
            draws.append(torch.sigmoid(model(x_tensor)).cpu().numpy())
    stacked = np.vstack(draws)
    return stacked.mean(axis=0), stacked.var(axis=0)
