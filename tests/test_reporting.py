"""Findings, storage checks and an offline end-to-end run."""

import numpy as np
import pandas as pd
import pytest

from mcrisk import pipeline
from mcrisk.config import Settings
from mcrisk.data.loader import cache_path
from mcrisk.data.quality import expected_sessions
from mcrisk.reporting.findings import best_model, complexity_verdict, step_result
from mcrisk.reporting.storage import ResultStore
from mcrisk.reporting.style import eur, level_name, p_value

LEVEL = 0.99


def coverage(best):
    models = ["historical", "mc_student", "garch_copula"]
    return pd.DataFrame(
        {
            "model": models,
            "confidence": LEVEL,
            "fz0": [-4.0 if m == best else -3.0 for m in models],
            "kupiec_p": 0.5,
            "independence_p": 0.5,
            "z2_p": [0.5, 0.5, 0.01],
        }
    )


def comparison(p):
    return pd.DataFrame(
        {
            "confidence": [0.975, LEVEL],
            "score": "fz0",
            "model": "garch_copula",
            "benchmark": "mc_student",
            "difference": -0.1,
            "p_value": p,
        }
    )


@pytest.mark.parametrize(
    ("p", "verdict"), [([0.01, 0.01], "yes"), ([0.01, 0.2], "partly"), ([0.2, 0.2], "no")]
)
def test_step_result(p, verdict):
    assert step_result(comparison(p), ("garch_copula", "mc_student"), 0.05)[0] == verdict


def test_verdict_can_favour_the_simple_model():
    assert best_model(coverage("historical"), LEVEL) == "historical"
    simple = complexity_verdict(coverage("historical"), comparison([0.2, 0.2]), LEVEL, 0.05)
    complex_wins = complexity_verdict(coverage("garch_copula"), comparison([0.01] * 2), LEVEL, 0.05)
    assert simple.startswith("No")
    assert complex_wins.startswith("Yes")
    assert "rejected at 99% on: ES" in complex_wins


def test_number_formats():
    assert eur(-1234.4) == "-€1,234"
    assert level_name(0.975) == "97.5%"
    assert p_value(0.0001) == "<0.001"


@pytest.fixture
def offline(settings, tmp_path):
    """Small settings with synthetic prices in the cache."""
    values = settings.model_dump()
    values["root"] = tmp_path
    values["data"] |= {"start": "2019-01-01"}
    values["risk"] |= {"simulations": 2_000, "lookback": 250}
    values["backtest"] |= {
        "simulations": 500,
        "es_test_simulations": 200,
        "refit_days": 100,
        "sensitivity_lookbacks": [250, 500],
        "workers": 1,
    }
    values["convergence"] |= {"sizes": [1_000, 2_000], "repeats": 2}
    local = Settings(**values)
    days = expected_sessions(pd.Timestamp("2019-01-02"), pd.Timestamp("2023-01-31"))
    shocks = np.random.default_rng(0).standard_t(5, (len(days), 6)) * 0.004
    prices = pd.DataFrame(100 * np.cumprod(1 + shocks, axis=0), days, local.portfolio.tickers)
    cache = cache_path(local)
    cache.parent.mkdir(parents=True)
    prices.rename_axis("Date").to_parquet(cache)
    return local


def test_full_run_and_consistency_check(offline):
    report = pipeline.run_all(offline, refresh=False)
    assert report.read_bytes().startswith(b"%PDF")
    store = ResultStore(offline)
    assert len(list(store.charts.glob("*.png"))) == 11
    changed = offline.model_copy(
        update={"risk": offline.risk.model_copy(update={"seed": 1, "lookback": 300})}
    )
    with pytest.raises(RuntimeError, match="different data or settings"):
        pipeline.run_report(changed)


def test_report_needs_all_stages(offline):
    with pytest.raises(RuntimeError, match="missing results"):
        pipeline.run_report(offline)
