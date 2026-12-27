"""Equal risk contribution portfolio."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

TOLERANCE = 1e-12
MAX_ITERATIONS = 500


def risk_shares(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance per asset."""
    marginal = cov @ weights
    return weights * marginal / (weights @ marginal)


def risk_parity_weights(cov: np.ndarray, max_weight: float) -> np.ndarray:
    """Equal risk contributions, or the closest feasible weights if the cap binds."""
    weights = _uncapped(cov)
    return weights if weights.max() <= max_weight else _capped(weights, cov, max_weight)


def _uncapped(cov: np.ndarray) -> np.ndarray:
    """Solve the convex log-barrier form (Spinu, 2013)."""
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    budget = 1 / len(cov)
    result = minimize(
        lambda x: x @ corr @ x / 2 - budget * np.log(x).sum(),
        np.full(len(cov), np.sqrt(budget)),
        jac=lambda x: corr @ x - budget / x,
        bounds=[(TOLERANCE, None)] * len(cov),
        method="L-BFGS-B",
        options={"ftol": TOLERANCE, "gtol": TOLERANCE},
    )
    weights = result.x / scale
    return weights / weights.sum()


def _capped(start: np.ndarray, cov: np.ndarray, max_weight: float) -> np.ndarray:
    """Minimize squared deviations from equal risk shares under the weight cap."""
    assets = len(cov)
    # A blend with equal weights gives a feasible start (max_weight >= 1 / assets).
    blend = (start.max() - max_weight) / (start.max() - 1 / assets)
    feasible = (1 - blend) * start + blend / assets
    result = minimize(
        lambda w: ((risk_shares(w, cov) - 1 / assets) ** 2).sum(),
        feasible,
        bounds=[(0, max_weight)] * assets,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        method="SLSQP",
        options={"ftol": TOLERANCE, "maxiter": MAX_ITERATIONS},
    )
    if not result.success:
        raise RuntimeError(f"risk parity optimization failed: {result.message}")
    weights = np.clip(result.x, 0, max_weight)
    return weights / weights.sum()
