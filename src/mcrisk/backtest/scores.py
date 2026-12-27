"""Forecast scores and Diebold-Mariano comparison. Lower scores are better."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.stats import norm


class Comparison(NamedTuple):
    """Mean score difference with test statistic and two-sided p-value."""

    difference: float
    statistic: float
    p_value: float


def quantile_loss(losses: np.ndarray, var: np.ndarray, confidence: float) -> np.ndarray:
    """Pinball loss of the VaR forecast."""
    return (confidence - (losses < var)) * (losses - var)


def fz0_score(losses: np.ndarray, var: np.ndarray, es: np.ndarray, confidence: float) -> np.ndarray:
    """Fissler-Ziegel FZ0 score for VaR and ES jointly; needs ES > 0."""
    excess = np.maximum(losses - var, 0) / ((1 - confidence) * es)
    return excess + var / es + np.log(es) - 1


def diebold_mariano(score: np.ndarray, benchmark: np.ndarray) -> Comparison:
    """Compare two score series with a Newey-West variance; negative favours `score`."""
    difference = score - benchmark
    n = len(difference)
    mean = difference.mean()
    centered = difference - mean
    lags = int(4 * (n / 100) ** (2 / 9))  # Newey-West rule of thumb
    variance = centered @ centered / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * (centered[lag:] @ centered[:-lag]) / n
    if variance <= 0:
        return Comparison(float(mean), 0.0, 1.0)
    statistic = mean / np.sqrt(variance / n)
    return Comparison(float(mean), float(statistic), float(2 * norm.sf(abs(statistic))))
