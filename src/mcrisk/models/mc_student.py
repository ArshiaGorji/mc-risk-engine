"""Monte Carlo with multivariate Student-t shocks."""

from __future__ import annotations

from typing import Self

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from mcrisk.models.base import RiskModel, covariance


def student_log_likelihood(distances: np.ndarray, dof: float, assets: int) -> float:
    """Multivariate t log-likelihood up to terms that do not depend on dof.

    `distances` are squared Mahalanobis distances under the covariance matrix.
    """
    constant = (
        gammaln((dof + assets) / 2) - gammaln(dof / 2) - assets / 2 * np.log(np.pi * (dof - 2))
    )
    kernel = (dof + assets) / 2 * np.log1p(distances / (dof - 2))
    return float(len(distances) * constant - kernel.sum())


def fit_dof(returns: np.ndarray, cov: np.ndarray, bounds: tuple[float, float]) -> float:
    """Maximum-likelihood degrees of freedom for a fixed covariance matrix."""
    distances = np.einsum("ij,ij->i", returns, np.linalg.solve(cov, returns.T).T)
    result = minimize_scalar(
        lambda dof: -student_log_likelihood(distances, dof, returns.shape[1]),
        bounds=bounds,
        method="bounded",
    )
    return float(result.x)


class MonteCarloStudent(RiskModel):
    """Multivariate t returns with the same covariance as the normal model."""

    def __init__(self, dof_bounds: tuple[float, float], mean: float = 0.0) -> None:
        self.dof_bounds = dof_bounds
        self.mean = mean

    def fit(self, returns: np.ndarray) -> Self:
        """Estimate covariance and degrees of freedom."""
        cov = covariance(returns, self.mean)
        return self.set_parameters(cov, fit_dof(returns - self.mean, cov, self.dof_bounds))

    def set_parameters(self, cov: np.ndarray, dof: float) -> Self:
        """Use a given covariance matrix and degrees of freedom."""
        self.cov = cov
        self.dof = dof
        # Scale matrix chosen so that the variance equals `cov`.
        self.cholesky = np.linalg.cholesky(cov * (dof - 2) / dof)
        return self

    def simulate(self, n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Draw independent daily returns; assets share one chi-square per day."""
        z = rng.standard_normal((n, horizon, len(self.cov)))
        mixing = np.sqrt(self.dof / rng.chisquare(self.dof, (n, horizon, 1)))
        return self.mean + (z @ self.cholesky.T) * mixing
