"""Shared model interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np

EIGEN_FLOOR = 1e-10


class RiskModel(ABC):
    """Joint model of daily asset returns."""

    fallback_assets: tuple[int, ...] = ()  # assets whose main fit failed

    @abstractmethod
    def fit(self, returns: np.ndarray) -> Self:
        """Estimate parameters from a (days, assets) window."""

    @abstractmethod
    def simulate(self, n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Return daily asset returns with shape (n, horizon, assets)."""

    def sample_size(self, n: int, horizon: int) -> int:
        """Number of paths that `simulate` returns when asked for n."""
        return n

    def update(self, returns: np.ndarray) -> Self:
        """Move to a new window; models with costly fits may keep their parameters."""
        return self.fit(returns)

    def closed_form(
        self, weights: np.ndarray, confidence: float, horizon: int
    ) -> tuple[float, float] | None:
        """Exact VaR and ES as fractions, or None if only simulation is available."""
        return None


def covariance(returns: np.ndarray, mean: float = 0.0) -> np.ndarray:
    """Covariance around the assumed (not the estimated) mean."""
    centered = returns - mean
    return centered.T @ centered / len(centered)


def nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Repair a correlation matrix to positive definite by eigenvalue clipping."""
    values, vectors = np.linalg.eigh(matrix)
    if values.min() > EIGEN_FLOOR:
        return matrix
    repaired = (vectors * np.maximum(values, EIGEN_FLOOR)) @ vectors.T
    scale = np.sqrt(np.diag(repaired))
    return repaired / np.outer(scale, scale)
