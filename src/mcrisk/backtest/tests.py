"""Statistical tests of VaR and ES forecasts."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2

from mcrisk.config import BacktestSettings


class TestResult(NamedTuple):
    """Test statistic and p-value."""

    __test__ = False  # not a pytest class

    statistic: float
    p_value: float


def _bernoulli_log_likelihood(hits: float, misses: float, probability: float) -> float:
    return float(xlogy(hits, probability) + xlog1py(misses, -probability))


def _likelihood_ratio(null: float, alternative: float, dof: int) -> TestResult:
    statistic = max(2 * (alternative - null), 0.0)
    return TestResult(statistic, float(chi2.sf(statistic, dof)))


def kupiec(breaches: int, days: int, confidence: float) -> TestResult:
    """Unconditional coverage: is the breach rate as expected?"""
    misses = days - breaches
    null = _bernoulli_log_likelihood(breaches, misses, 1 - confidence)
    alternative = _bernoulli_log_likelihood(breaches, misses, breaches / days)
    return _likelihood_ratio(null, alternative, 1)


def christoffersen_independence(hits: np.ndarray) -> TestResult:
    """Independence: does a breach make a breach on the next day more likely?"""
    before, after = hits[:-1].astype(bool), hits[1:].astype(bool)
    n00, n01 = np.sum(~before & ~after), np.sum(~before & after)
    n10, n11 = np.sum(before & ~after), np.sum(before & after)
    pooled = (n01 + n11) / len(after)
    calm = n01 / max(n00 + n01, 1)
    stressed = n11 / max(n10 + n11, 1)
    null = _bernoulli_log_likelihood(n01 + n11, n00 + n10, pooled)
    alternative = _bernoulli_log_likelihood(n01, n00, calm) + _bernoulli_log_likelihood(
        n11, n10, stressed
    )
    return _likelihood_ratio(null, alternative, 1)


def conditional_coverage(hits: np.ndarray, confidence: float) -> TestResult:
    """Joint test of coverage and independence."""
    statistic = (
        kupiec(int(hits.sum()), len(hits), confidence).statistic
        + christoffersen_independence(hits).statistic
    )
    return TestResult(statistic, float(chi2.sf(statistic, 2)))


def acerbi_szekely_z2(
    losses: np.ndarray,
    var: np.ndarray,
    es: np.ndarray,
    confidence: float,
    simulated_exceedance: np.ndarray,
) -> TestResult:
    """Z2 test; negative values mean that ES is too low (one-sided p-value).

    `simulated_exceedance` holds the sum of L*I/ES per run under the forecast model.
    """
    expected = len(losses) * (1 - confidence)
    observed = 1 - np.sum(losses * (losses > var) / es) / expected
    simulated = 1 - simulated_exceedance / expected
    p_value = (1 + np.sum(simulated <= observed)) / (1 + len(simulated))
    return TestResult(float(observed), float(p_value))


def traffic_light(hits: pd.Series, settings: BacktestSettings) -> pd.DataFrame:
    """Basel zone per day from breaches in the rolling window."""
    count = hits.astype(int).rolling(settings.traffic_light_window).sum().dropna().astype(int)
    edges = [-1, settings.yellow_from - 1, settings.red_from - 1, settings.traffic_light_window]
    zone = pd.cut(count, edges, labels=["green", "yellow", "red"]).astype(str)
    return pd.DataFrame({"breaches": count, "zone": zone})
