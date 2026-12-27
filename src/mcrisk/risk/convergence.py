"""Monte Carlo convergence study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mcrisk.config import ConvergenceSettings
from mcrisk.risk.measures import SimulatedLosses, Simulator, simulate_losses, var_es


def convergence_study(
    model: Simulator,
    weights: np.ndarray,
    exact: tuple[float, float],
    settings: ConvergenceSettings,
    batch_size: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Repeat 1-day estimates per sample size and compare them with exact values."""
    rows = []
    for size in settings.sizes:
        runs = [
            _estimate(simulate_losses(model, weights, size, 1, rng, batch_size), settings)
            for _ in range(settings.repeats)
        ]
        estimates = np.array(runs)
        errors = np.sqrt(((estimates / np.array(exact) - 1) ** 2).mean(axis=0))
        rows.append([size, *estimates.mean(axis=0), *estimates.std(axis=0, ddof=1), *errors])
    columns = ["simulations", "var", "es", "var_std", "es_std", "var_rmse", "es_rmse"]
    table = pd.DataFrame(rows, columns=columns)
    table["var_exact"], table["es_exact"] = exact
    return table


def convergence_rate(table: pd.DataFrame, column: str) -> float:
    """Log-log slope of the error; theory says -0.5."""
    return float(np.polyfit(np.log(table["simulations"]), np.log(table[column]), 1)[0])


def _estimate(losses: SimulatedLosses, settings: ConvergenceSettings) -> tuple[float, float]:
    return var_es(losses.total, settings.confidence)
