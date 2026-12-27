"""Closed-form normal model."""

from __future__ import annotations

import numpy as np

from mcrisk.models.mc_normal import MonteCarloNormal
from mcrisk.risk.measures import normal_var_es


class ParametricNormal(MonteCarloNormal):
    """Variance-covariance VaR and ES with square-root-of-time scaling."""

    def closed_form(
        self, weights: np.ndarray, confidence: float, horizon: int
    ) -> tuple[float, float]:
        """Exact normal VaR and ES as fractions of portfolio value."""
        sigma = np.sqrt(weights @ self.cov @ weights * horizon)
        var, es = normal_var_es(sigma, confidence)
        drift = self.mean * weights.sum() * horizon
        return var - drift, es - drift
