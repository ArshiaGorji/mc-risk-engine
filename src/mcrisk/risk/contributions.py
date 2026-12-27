"""Risk contributions and diversification."""

from __future__ import annotations

import numpy as np

from mcrisk.risk.measures import SimulatedLosses, normal_var_es, var_es


def component_var(
    weights: np.ndarray, cov: np.ndarray, confidence: float, horizon: int = 1
) -> np.ndarray:
    """Euler contributions to normal VaR; they sum to the portfolio VaR."""
    sigma = np.sqrt(weights @ cov @ weights)
    var, _ = normal_var_es(sigma * np.sqrt(horizon), confidence)
    return var * weights * (cov @ weights) / sigma**2


def component_es(losses: SimulatedLosses, confidence: float) -> np.ndarray:
    """Mean asset loss in the portfolio tail; the parts sum to the portfolio ES."""
    var, _ = var_es(losses.total, confidence)
    return losses.by_asset[losses.total >= var].mean(axis=0)


def diversification_benefit(losses: SimulatedLosses, confidence: float) -> float:
    """Share of the summed standalone VaR removed by diversification."""
    var, _ = var_es(losses.total, confidence)
    standalone = np.quantile(losses.by_asset, confidence, axis=0).sum()
    return float(1 - var / standalone)
