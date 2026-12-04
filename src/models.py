"""Model classes: feature builder, baselines, gradient boosting, PGNN, calibration.

Every predictive model exposes the same small interface::

    model.fit(X, y) -> model
    model.predict_proba(X) -> 1-D array of P(corrosion_risk = 1)
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import RobustScaler

import features as fe

try:  # PyTorch is only needed for the PGNN.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except (ImportError, OSError):  # pragma: no cover - depends on the environment
    torch = None


SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def torch_device_name() -> str:
    if torch is None:
        return "unavailable"
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Feature builder (fitted on training aircraft only)
# --------------------------------------------------------------------------- #

@dataclass
class HistoryFeatureBuilder:
    """Turns raw monthly histories into model features.

    ``fit`` learns fill values, clipping bounds and pollutant scales on the
    training aircraft; ``transform`` applies them to any aircraft.
    """

    h0: float = 65.0           # relative humidity (%) where the surface gets wet
    tau_h: float = 10.0        # steepness of the humidity sigmoid
    tau_t: float = 5.0         # steepness of the temperature sigmoid (centred at 0 degC)
    salt_lambda: float = 0.5   # diminishing return of salt (0.5 = square root)
    rolling_windows: tuple[int, ...] = ()  # e.g. (12, 24) to add rolling exposure
    medians: pd.Series | None = None
    lower: pd.Series | None = None
    upper: pd.Series | None = None
    pollutant_scales: dict[str, float] | None = None

    def fit(self, history: pd.DataFrame) -> "HistoryFeatureBuilder":
        prepared = fe.forward_fill_by_aircraft(history)
        self.medians = fe.compute_fill_values(prepared)
        filled = prepared[fe.ENV_NUMERIC_COLUMNS].fillna(self.medians)
        self.lower, self.upper = fe.compute_clip_bounds(filled)
        clipped = filled.clip(self.lower, self.upper, axis=1)
        self.pollutant_scales = fe.compute_pollutant_scales(clipped)
        return self

    def transform(self, history: pd.DataFrame, delivery: pd.DataFrame) -> pd.DataFrame:
        if any(
            value is None
            for value in [self.medians, self.lower, self.upper, self.pollutant_scales]
        ):
            raise RuntimeError("HistoryFeatureBuilder must be fitted first.")

        data = fe.forward_fill_by_aircraft(history)
        data = fe.impute_and_clip(data, self.medians, self.lower, self.upper)
        data = fe.add_calendar_features(data)
        data = fe.add_parking_fraction(data)
        data = fe.add_wetness(data, self.h0, self.tau_h, self.tau_t)
        data = fe.add_salt_index(data, self.pollutant_scales)
        data = fe.add_stress_features(data, self.pollutant_scales, self.salt_lambda)
        data = fe.add_cumulative_features(data)
        if self.rolling_windows:
            data = fe.add_rolling_features(data, self.rolling_windows)
        data = fe.add_history_coverage(data)
        data = fe.add_aircraft_age(data, delivery)
        fe.check_finite(data)
        return data

    def fit_transform(self, history: pd.DataFrame, delivery: pd.DataFrame) -> pd.DataFrame:
        return self.fit(history).transform(history, delivery)


# --------------------------------------------------------------------------- #
# Classical models
# --------------------------------------------------------------------------- #

class ConstantPrevalenceModel:
    """Always predicts the share of positives seen in training."""

    def fit(self, X: pd.DataFrame | None, y: np.ndarray) -> "ConstantPrevalenceModel":
        self.probability_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.probability_, dtype=float)


class LogisticRegressionModel:
    """Robust scaling followed by a strongly regularised logistic regression."""

    def __init__(self, C: float = 0.1, max_iter: int = 3000, random_state: int = SEED) -> None:
        self.scaler = RobustScaler()
        self.model = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogisticRegressionModel":
        self.model.fit(self.scaler.fit_transform(X), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]


class GradientBoostingModel:
    """Histogram gradient boosting with the hyper-parameters used in the challenge."""

    def __init__(
        self,
        max_iter: int = 250,
        learning_rate: float = 0.04,
        max_leaf_nodes: int = 15,
        l2_regularization: float = 2.0,
        random_state: int = SEED,
    ) -> None:
        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            random_state=random_state,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "GradientBoostingModel":
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

class ProbabilityShrinker:
    """Pulls probabilities towards 0.5: ``p' = 0.5 + s * (p - 0.5)``.

    ``s`` is chosen on out-of-fold predictions to minimise the Brier score.
    """

    def __init__(self, grid: np.ndarray | None = None) -> None:
        self.grid = np.linspace(0.2, 1.0, 81) if grid is None else grid
        self.shrink_: float = 1.0

    def fit(self, probabilities: np.ndarray, y: np.ndarray) -> "ProbabilityShrinker":
        scores = [brier_score_loss(y, self._apply(probabilities, s)) for s in self.grid]
        self.shrink_ = float(self.grid[int(np.argmin(scores))])
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        return self._apply(probabilities, self.shrink_)

    @staticmethod
    def _apply(probabilities: np.ndarray, shrink: float) -> np.ndarray:
        return 0.5 + shrink * (np.asarray(probabilities) - 0.5)


# --------------------------------------------------------------------------- #
# Physics-guided neural network
# --------------------------------------------------------------------------- #

if torch is not None:

    class PhysicsGuidedNet(nn.Module):
        """Monotone physics score + small bounded residual MLP.

        logit = intercept + sum(softplus(w) * physics) + 0.25 * sigmoid(r) * MLP(x)
        The softplus keeps every physics weight positive (more dose -> more risk).
        """

        def __init__(self, n_features: int, physics_indices: list[int]) -> None:
            super().__init__()
            self.register_buffer(
                "physics_indices", torch.tensor(physics_indices, dtype=torch.long)
            )
            self.physics_weights_raw = nn.Parameter(
                torch.full((len(physics_indices),), -1.0)
            )
            self.intercept = nn.Parameter(torch.tensor(0.0))
            self.residual_scale_raw = nn.Parameter(torch.tensor(-2.0))
            self.residual = nn.Sequential(
                nn.Linear(n_features, 16),
                nn.Tanh(),
                nn.Dropout(0.1),
                nn.Linear(16, 1),
            )

        def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            physics = features.index_select(1, self.physics_indices)
            physics_score = (physics * F.softplus(self.physics_weights_raw)).sum(dim=1)
            residual = self.residual(features).squeeze(1)
            residual_scale = 0.25 * torch.sigmoid(self.residual_scale_raw)
            logits = self.intercept + physics_score + residual_scale * residual
            return torch.sigmoid(logits), residual_scale * residual


class PGNNModel:
    """Trains ``PhysicsGuidedNet`` with Brier loss + pair constraints.

    Loss = Brier
         + residual_weight  * mean(residual^2)
         + monotonic_weight * penalty if P(recent) < P(old)
         + ranking_weight   * penalty if P(recent) - P(old) < margin

    Early stopping keeps the epoch with the best Brier on ``(X_val, y_val)``.
    """

    def __init__(
        self,
        feature_columns: list[str],
        physics_columns: list[str],
        seed: int = SEED,
        lr: float = 0.003,
        weight_decay: float = 1e-4,
        max_epochs: int = 300,
        patience: int = 35,
        residual_weight: float = 0.01,
        monotonic_weight: float = 0.5,
        ranking_weight: float = 0.1,
        margin: float = 0.15,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for PGNNModel.")
        self.feature_columns = feature_columns
        self.physics_columns = physics_columns
        self.seed = seed
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.residual_weight = residual_weight
        self.monotonic_weight = monotonic_weight
        self.ranking_weight = ranking_weight
        self.margin = margin
        self.device = torch.device(torch_device_name())
        self.scaler = RobustScaler()
        self.net: PhysicsGuidedNet | None = None
        self.best_val_brier_: float = float("inf")

    def _tensor(self, values: np.ndarray, dtype=None) -> "torch.Tensor":
        return torch.tensor(values, dtype=dtype or torch.float32, device=self.device)

    def fit(
        self,
        train_frame: pd.DataFrame,
        val_frame: pd.DataFrame,
        target: str = "corrosion_risk",
    ) -> "PGNNModel":
        """``train_frame`` / ``val_frame`` are labeled rows (features + target)."""
        set_seed(self.seed)
        x_train = self._tensor(self.scaler.fit_transform(train_frame[self.feature_columns]))
        x_val = self._tensor(self.scaler.transform(val_frame[self.feature_columns]))
        y_train = self._tensor(train_frame[target].to_numpy(dtype=np.float32))
        y_val = self._tensor(val_frame[target].to_numpy(dtype=np.float32))

        physics_indices = [self.feature_columns.index(c) for c in self.physics_columns]
        self.net = PhysicsGuidedNet(len(self.feature_columns), physics_indices).to(self.device)
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        old_idx, recent_idx = fe.pair_indices(train_frame)
        old_t = self._tensor(old_idx, torch.long)
        recent_t = self._tensor(recent_idx, torch.long)

        best_state = None
        stale = 0
        for _ in range(self.max_epochs):
            self.net.train()
            optimizer.zero_grad()
            probabilities, residual = self.net(x_train)
            loss = self._loss(probabilities, residual, y_train, old_t, recent_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            optimizer.step()

            self.net.eval()
            with torch.no_grad():
                val_probabilities, _ = self.net(x_val)
                val_brier = float(torch.mean((val_probabilities - y_val) ** 2).item())
            if val_brier < self.best_val_brier_ - 1e-6:
                self.best_val_brier_ = val_brier
                best_state = copy.deepcopy(self.net.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is None:
            raise RuntimeError("PGNN training did not produce a checkpoint.")
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def _loss(self, probabilities, residual, y, old_t, recent_t):
        brier = torch.mean((probabilities - y) ** 2)
        residual_penalty = torch.mean(residual**2)
        if len(old_t):
            pair_margin = probabilities[recent_t] - probabilities[old_t]
            monotonic_penalty = torch.mean(F.relu(-pair_margin) ** 2)
            ranking_penalty = torch.mean(F.relu(self.margin - pair_margin) ** 2)
        else:
            monotonic_penalty = torch.tensor(0.0, device=self.device)
            ranking_penalty = torch.tensor(0.0, device=self.device)
        return (
            brier
            + self.residual_weight * residual_penalty
            + self.monotonic_weight * monotonic_penalty
            + self.ranking_weight * ranking_penalty
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("PGNNModel must be fitted first.")
        x = self._tensor(self.scaler.transform(X[self.feature_columns]))
        with torch.no_grad():
            probabilities, _ = self.net(x)
        return probabilities.cpu().numpy()
