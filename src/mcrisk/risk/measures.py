"""VaR, ES and their simulation errors. Losses are positive."""

from __future__ import annotations

from typing import NamedTuple, Protocol

import numpy as np
from scipy.stats import norm, t

MAX_ASSET_LOSS = -1.0


class Simulator(Protocol):
    """Anything that simulates daily asset returns."""

    def sample_size(self, n: int, horizon: int) -> int:
        """Number of paths that `simulate` returns when asked for n."""

    def simulate(self, n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Return daily asset returns with shape (n, horizon, assets)."""


class SimulatedLosses(NamedTuple):
    """Portfolio losses and their split by asset, as fractions of value."""

    total: np.ndarray  # (n,)
    by_asset: np.ndarray  # (n, assets)


def normal_var_es(sigma: float, confidence: float) -> tuple[float, float]:
    """Zero-mean normal VaR and ES."""
    z = norm.ppf(confidence)
    return float(sigma * z), float(sigma * norm.pdf(z) / (1 - confidence))


def student_var_es(sigma: float, dof: float, confidence: float) -> tuple[float, float]:
    """Zero-mean Student-t VaR and ES for standard deviation `sigma`."""
    scale = sigma * np.sqrt((dof - 2) / dof)
    q = t.ppf(confidence, dof)
    es = t.pdf(q, dof) / (1 - confidence) * (dof + q**2) / (dof - 1)
    return float(scale * q), float(scale * es)


def var_es(losses: np.ndarray, confidence: float) -> tuple[float, float]:
    """Empirical loss quantile and mean loss at or beyond it."""
    var = np.quantile(losses, confidence)
    return float(var), float(losses[losses >= var].mean())


def standard_errors(losses: np.ndarray, confidence: float) -> tuple[float, float]:
    """Monte Carlo standard errors of VaR and ES for independent draws."""
    n = len(losses)
    step = np.sqrt(confidence * (1 - confidence) / n)
    # Quantile spread avoids estimating the density at the VaR.
    levels = np.clip([confidence - step, confidence + step], 0, 1)
    low, high = np.quantile(losses, levels)
    var, es = var_es(losses, confidence)
    tail_variance = losses[losses >= var].var()
    es_variance = (tail_variance + confidence * (es - var) ** 2) / (n * (1 - confidence))
    return float((high - low) / 2), float(np.sqrt(es_variance))


def compound_losses(paths: np.ndarray, weights: np.ndarray) -> SimulatedLosses:
    """Compound daily returns with weights reset daily; asset parts sum to the total."""
    parts = np.maximum(paths, MAX_ASSET_LOSS) * weights
    daily = parts.sum(axis=2)
    growth = np.cumprod(1 + daily, axis=1)
    opening = np.concatenate([np.ones((len(paths), 1)), growth[:, :-1]], axis=1)
    by_asset = -np.einsum("nh,nha->na", opening, parts)
    return SimulatedLosses(1 - growth[:, -1], by_asset)


def simulate_losses(
    model: Simulator,
    weights: np.ndarray,
    n: int,
    horizon: int,
    rng: np.random.Generator,
    batch_size: int,
) -> SimulatedLosses:
    """Simulate portfolio losses in batches to limit memory."""
    total = model.sample_size(n, horizon)
    sizes = [min(batch_size, total - start) for start in range(0, total, batch_size)]
    batches = [compound_losses(model.simulate(size, horizon, rng), weights) for size in sizes]
    return SimulatedLosses(*(np.concatenate(part) for part in zip(*batches, strict=True)))
