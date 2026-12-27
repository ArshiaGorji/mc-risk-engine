"""Backtest engine, statistical tests and scores."""

import numpy as np
import pandas as pd
import pytest

from mcrisk.backtest.engine import run_backtest
from mcrisk.backtest.scores import diebold_mariano, fz0_score, quantile_loss
from mcrisk.backtest.summary import comparison_table, coverage_table
from mcrisk.backtest.tests import (
    acerbi_szekely_z2,
    christoffersen_independence,
    kupiec,
    traffic_light,
)
from mcrisk.risk.measures import normal_var_es


@pytest.fixture(scope="module")
def small(settings):
    """Settings with a cheap backtest."""
    changes = {"simulations": 1_000, "es_test_simulations": 500, "workers": 1}
    return settings.model_copy(update={"backtest": settings.backtest.model_copy(update=changes)})


@pytest.mark.parametrize(("breaches", "p_value"), [(15, 0.139), (20, 0.005)])
def test_kupiec_reference(breaches, p_value):
    assert kupiec(breaches, 1000, 0.99).p_value == pytest.approx(p_value, abs=0.001)


def test_kupiec_handles_zero_breaches():
    assert kupiec(0, 250, 0.99).statistic == pytest.approx(-2 * 250 * np.log(0.99))


def test_independence_detects_clusters():
    clustered = np.zeros(1000, dtype=bool)
    clustered[500:510] = True
    spread = np.zeros(1000, dtype=bool)
    spread[::100] = True
    assert christoffersen_independence(clustered).p_value < 0.001
    assert christoffersen_independence(spread).p_value > 0.5


def test_traffic_light_zones(settings):
    hits = pd.Series(False, pd.bdate_range("2020-01-01", periods=300))
    zones = []
    for count in (4, 5, 9, 10):
        sample = hits.copy()
        sample.iloc[-count:] = True
        zones.append(traffic_light(sample, settings.backtest)["zone"].iloc[-1])
    assert zones == ["green", "yellow", "yellow", "red"]


def test_z2_accepts_true_model_and_rejects_low_es():
    rng = np.random.default_rng(0)
    days, level = 2_000, 0.975
    var, es = normal_var_es(1.0, level)
    runs = rng.standard_normal((1_000, days))
    simulated = (runs * (runs > var) / es).sum(axis=1)
    ones = np.ones(days)
    fair = acerbi_szekely_z2(rng.standard_normal(days), var * ones, es * ones, level, simulated)
    risky = 1.5 * rng.standard_normal(days)
    low = acerbi_szekely_z2(risky, var * ones, es * ones, level, simulated)
    assert fair.p_value > 0.05
    assert low.statistic < 0
    assert low.p_value < 0.01


def test_scores_are_minimal_at_the_true_values():
    losses = np.random.default_rng(1).standard_normal(400_000)
    var, es = normal_var_es(1.0, 0.975)
    best = fz0_score(losses, var, es, 0.975).mean()
    for wrong_var, wrong_es in [(var * 0.8, es * 0.8), (var * 1.2, es * 1.2), (var, es * 1.3)]:
        assert fz0_score(losses, wrong_var, wrong_es, 0.975).mean() > best
    pinball = [quantile_loss(losses, var * k, 0.975).mean() for k in (0.8, 1.0, 1.2)]
    assert pinball[1] == min(pinball)


def test_diebold_mariano_sign_and_size():
    rng = np.random.default_rng(2)
    base = rng.standard_normal(2_000)
    better = base - 0.2 + 0.5 * rng.standard_normal(2_000)
    test = diebold_mariano(better, base)
    assert test.statistic < 0
    assert test.p_value < 0.001
    assert diebold_mariano(base, base).p_value == 1


def test_no_look_ahead(small, returns):
    cut = 560
    changed = returns.copy()
    changed.iloc[cut:] *= 5
    original = run_backtest(returns, small).forecasts
    altered = run_backtest(changed, small).forecasts
    past = original["date"] <= returns.index[cut]  # forecast for `cut` uses data up to cut-1
    columns = ["var", "es"]
    pd.testing.assert_frame_equal(original.loc[past, columns], altered.loc[past, columns])
    assert not np.allclose(original.loc[~past, columns], altered.loc[~past, columns])


def test_results_do_not_depend_on_workers(small, returns):
    data = returns.iloc[:560]
    parallel = small.model_copy(
        update={"backtest": small.backtest.model_copy(update={"workers": 2})}
    )
    one, two = run_backtest(data, small), run_backtest(data, parallel)
    pd.testing.assert_frame_equal(one.forecasts, two.forecasts)
    for key, values in one.exceedance.items():
        np.testing.assert_array_equal(values, two.exceedance[key])


def test_tables_cover_all_models_on_the_same_days(small, returns):
    result = run_backtest(returns, small)
    coverage = coverage_table(result)
    assert coverage["days"].eq(200).all()
    assert len(coverage) == 10
    assert (result.forecasts["es"] >= result.forecasts["var"]).all()
    assert comparison_table(result.forecasts)["p_value"].between(0, 1).all()
