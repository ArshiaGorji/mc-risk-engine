"""Minimum-CVaR portfolio (Rockafellar and Uryasev, 2000)."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def min_cvar_weights(returns: np.ndarray, confidence: float, max_weight: float) -> np.ndarray:
    """Long-only weights that minimize historical CVaR.

    Variables: asset weights, VaR level, and one tail excess per day.
    """
    days, assets = returns.shape
    tail_cost = np.full(days, 1 / ((1 - confidence) * days))
    cost = np.concatenate([np.zeros(assets), [1.0], tail_cost])
    excess = sparse.hstack(
        [sparse.csr_array(-returns), -np.ones((days, 1)), -sparse.eye_array(days)], format="csr"
    )
    budget = np.concatenate([np.ones(assets), np.zeros(days + 1)])[None, :]
    bounds = [(0, max_weight)] * assets + [(None, None)] + [(0, None)] * days
    result = linprog(
        cost, A_ub=excess, b_ub=np.zeros(days), A_eq=budget, b_eq=[1], bounds=bounds, method="highs"
    )
    if not result.success:
        raise RuntimeError(f"minimum-CVaR optimization failed: {result.message}")
    weights = np.clip(result.x[:assets], 0, max_weight)
    return weights / weights.sum()
