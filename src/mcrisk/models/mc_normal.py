"""Monte Carlo with normal shocks."""

from __future__ import annotations

from typing import Self

import numpy as np

from mcrisk.models.base import RiskModel, covariance


class MonteCarloNormal(RiskModel):
    """Correlated normal returns, r = L z."""

    def __init__(self, mean: float = 0.0) -> None:
        self.mean = mean

    def fit(self, returns: np.ndarray) -> Self:
        """Estimate the covariance matrix."""
        return self.set_covariance(covariance(returns, self.mean))

    def set_covariance(self, cov: np.ndarray) -> Self:
        """Use a given daily covariance matrix."""
        self.cov = cov
        self.cholesky = np.linalg.cholesky(cov)
        return self

    def simulate(self, n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Draw independent daily returns."""
        z = rng.standard_normal((n, horizon, len(self.cov)))
        return self.mean + z @ self.cholesky.T
