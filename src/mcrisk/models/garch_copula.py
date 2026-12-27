"""GARCH(1,1) volatility with Student-t errors, joined by a t-copula."""

from __future__ import annotations

import logging
import warnings
from typing import NamedTuple, Self

import numpy as np
from arch import arch_model
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import kendalltau, rankdata, t

from mcrisk.models.base import RiskModel, nearest_correlation
from mcrisk.models.mc_student import fit_dof

logger = logging.getLogger(__name__)

PERCENT = 100.0  # GARCH optimizers need returns in percent
BACKCAST_DAYS = 75
BACKCAST_DECAY = 0.94
MAX_PERSISTENCE = 0.9999
GRID_POINTS = 4001
GRID_LIMIT = 1e6


class VolatilityParameters(NamedTuple):
    """Variance recursion h' = omega + alpha r^2 + beta h (percent units)."""

    omega: float
    alpha: float
    beta: float
    dof: float


def backcast(returns: np.ndarray) -> float:
    """Exponentially weighted start value for the variance recursion."""
    head = returns[:BACKCAST_DAYS] ** 2
    weights = BACKCAST_DECAY ** np.arange(len(head))
    return float(head @ weights / weights.sum())


def filter_variance(returns: np.ndarray, params: VolatilityParameters) -> np.ndarray:
    """Conditional variances for each day plus the next-day forecast."""
    start = backcast(returns)
    squares = np.concatenate([[start], returns**2])
    drive = params.omega + params.alpha * squares
    variance, _ = lfilter([1.0], [1.0, -params.beta], drive, zi=[params.beta * start])
    return variance


def fit_ewma(
    returns: np.ndarray, decay: float, bounds: tuple[float, float]
) -> VolatilityParameters:
    """EWMA volatility written as a GARCH recursion, with fitted t errors."""
    draft = VolatilityParameters(0.0, 1 - decay, decay, bounds[1])
    residuals = returns / np.sqrt(filter_variance(returns, draft)[:-1])
    dof = fit_dof(residuals[:, None], np.array([[np.mean(residuals**2)]]), bounds)
    return draft._replace(dof=dof)


def fit_garch(returns: np.ndarray, bounds: tuple[float, float]) -> VolatilityParameters:
    """Fit GARCH(1,1) with Student-t errors; raise ValueError if the fit is unusable."""
    model = arch_model(returns, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(disp="off", show_warning=False, backcast=backcast(returns))
    omega, alpha, beta, dof = result.params.to_numpy()
    if result.convergence_flag != 0 or not np.isfinite([omega, alpha, beta, dof]).all():
        raise ValueError(f"optimizer flag {result.convergence_flag}")
    if alpha + beta > MAX_PERSISTENCE:
        raise ValueError(f"persistence {alpha + beta:.4f} is not stationary")
    return VolatilityParameters(omega, alpha, beta, float(np.clip(dof, *bounds)))


def kendall_correlation(data: np.ndarray) -> np.ndarray:
    """Copula correlation from Kendall's tau, repaired to positive definite."""
    assets = data.shape[1]
    corr = np.eye(assets)
    for i in range(assets):
        for j in range(i):
            tau = kendalltau(data[:, i], data[:, j]).statistic
            corr[i, j] = corr[j, i] = np.sin(np.pi / 2 * tau)
    return nearest_correlation(corr)


def fit_copula_dof(uniforms: np.ndarray, corr: np.ndarray, bounds: tuple[float, float]) -> float:
    """Maximum-likelihood t-copula degrees of freedom for a fixed correlation."""
    n, assets = uniforms.shape
    inverse = np.linalg.inv(corr)

    def negative_log_likelihood(dof: float) -> float:
        x = t.ppf(uniforms, dof)
        distances = np.einsum("ij,jk,ik->i", x, inverse, x)
        joint = -(dof + assets) / 2 * np.log1p(distances / dof).sum()
        margins = -(dof + 1) / 2 * np.log1p(x**2 / dof).sum()
        constant = (
            gammaln((dof + assets) / 2)
            + (assets - 1) * gammaln(dof / 2)
            - assets * gammaln((dof + 1) / 2)
        )
        return -(n * constant + joint - margins)

    return float(minimize_scalar(negative_log_likelihood, bounds=bounds, method="bounded").x)


def margin_table(copula_dof: float, dof: float) -> tuple[np.ndarray, np.ndarray]:
    """Lookup table from |t-copula draw| to |unit-variance t error|.

    Much faster than exact quantiles for millions of draws; both tails are symmetric.
    """
    grid = np.sinh(np.linspace(0, np.arcsinh(GRID_LIMIT), GRID_POINTS))
    errors = -t.ppf(t.cdf(-grid, copula_dof), dof) * np.sqrt((dof - 2) / dof)
    return grid, errors


class GarchCopula(RiskModel):
    """Time-varying volatility per asset with joint tail dependence."""

    def __init__(
        self, dof_bounds: tuple[float, float], ewma_lambda: float, mean: float = 0.0
    ) -> None:
        self.dof_bounds = dof_bounds
        self.ewma_lambda = ewma_lambda
        self.mean = mean

    def fit(self, returns: np.ndarray) -> Self:
        """Fit volatilities, then the copula on standardized residuals."""
        percent = (returns - self.mean) * PERCENT
        self.fallback_assets = ()
        self.params = [self._fit_asset(column, i) for i, column in enumerate(percent.T)]
        self.update(returns)
        residuals = percent / np.sqrt(self.variances[:-1])
        self.corr = kendall_correlation(residuals)
        uniforms = rankdata(residuals, axis=0) / (len(residuals) + 1)
        self.copula_dof = fit_copula_dof(uniforms, self.corr, self.dof_bounds)
        self.cholesky = np.linalg.cholesky(self.corr)
        self.tables = [margin_table(self.copula_dof, p.dof) for p in self.params]
        return self

    def update(self, returns: np.ndarray) -> Self:
        """Update volatilities only; GARCH and copula parameters stay fixed."""
        percent = (returns - self.mean) * PERCENT
        self.variances = np.column_stack(
            [filter_variance(column, p) for column, p in zip(percent.T, self.params, strict=True)]
        )
        return self

    def _fit_asset(self, returns: np.ndarray, position: int) -> VolatilityParameters:
        try:
            return fit_garch(returns, self.dof_bounds)
        except (ValueError, np.linalg.LinAlgError) as error:
            logger.warning("GARCH failed for asset %d (%s), using EWMA", position, error)
            self.fallback_assets += (position,)
            return fit_ewma(returns, self.ewma_lambda, self.dof_bounds)

    def _errors(self, n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Unit-variance errors with t margins and t-copula dependence."""
        z = rng.standard_normal((n, horizon, len(self.corr)))
        mixing = np.sqrt(self.copula_dof / rng.chisquare(self.copula_dof, (n, horizon, 1)))
        draws = (z @ self.cholesky.T) * mixing
        for i, (grid, errors) in enumerate(self.tables):
            column = draws[:, :, i]
            draws[:, :, i] = np.sign(column) * np.interp(np.abs(column), grid, errors)
        return draws

    def simulate(self, n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Simulate paths with the volatility recursion."""
        omega, alpha, beta, _ = np.array(self.params).T
        paths = self._errors(n, horizon, rng)
        variance = np.broadcast_to(self.variances[-1], (n, len(self.corr)))
        for day in range(horizon):
            paths[:, day] *= np.sqrt(variance)
            variance = omega + alpha * paths[:, day] ** 2 + beta * variance
        return self.mean + paths / PERCENT
