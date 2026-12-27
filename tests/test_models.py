"""Behaviour shared by all models, and GARCH details."""

import numpy as np
import pytest
from arch import arch_model
from scipy.stats import t

from mcrisk.models import MODEL_NAMES, create_model, garch_copula
from mcrisk.models.base import nearest_correlation
from mcrisk.risk.measures import simulate_losses, var_es

BOUNDS = (2.1, 50.0)


def losses_of(name, settings, returns, horizon, seed=42, n=20_000):
    model = create_model(name, settings).fit(returns.to_numpy()[-500:])
    rng = np.random.default_rng(seed)
    return simulate_losses(model, settings.portfolio.weights, n, horizon, rng, 7_000)


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("horizon", [1, 20])
def test_es_not_below_var_and_seed_reproducible(name, horizon, settings, returns):
    first = losses_of(name, settings, returns, horizon)
    second = losses_of(name, settings, returns, horizon)
    var, es = var_es(first.total, 0.99)
    assert es >= var > 0
    np.testing.assert_array_equal(first.total, second.total)


def test_historical_one_day_is_the_window(settings, returns):
    losses = losses_of("historical", settings, returns, 1).total
    expected = -(returns.to_numpy()[-500:] @ settings.portfolio.weights)
    np.testing.assert_allclose(losses, expected)


def test_historical_blocks_keep_order(settings):
    window = np.arange(100.0)[:, None]
    model = create_model("historical", settings).fit(window)
    paths = model.simulate(50, 20, np.random.default_rng(0))[:, :, 0]
    steps = np.diff(paths.reshape(50, 4, 5), axis=2)
    assert paths.shape == (50, 20)
    assert (steps == 1).all()


def test_student_matches_normal_variance(settings, returns):
    normal = losses_of("mc_normal", settings, returns, 1, n=400_000).total
    student = losses_of("mc_student", settings, returns, 1, n=400_000).total
    assert student.std() == pytest.approx(normal.std(), rel=0.02)
    assert var_es(student, 0.99)[1] > var_es(normal, 0.99)[1]


def test_variance_filter_matches_arch(returns):
    series = returns.iloc[:, 0].to_numpy() * 100
    start = garch_copula.backcast(series)
    model = arch_model(series, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    fit = model.fit(disp="off", backcast=start)
    params = garch_copula.VolatilityParameters(*fit.params)
    variance = garch_copula.filter_variance(series, params)
    np.testing.assert_allclose(variance[:-1], fit.conditional_volatility**2, rtol=1e-6)
    forecast = fit.forecast(horizon=1).variance.to_numpy()[-1, 0]
    assert variance[-1] == pytest.approx(forecast, rel=1e-6)


def test_simulated_volatility_matches_forecast(settings, returns):
    model = create_model("garch_copula", settings).fit(returns.to_numpy()[-500:])
    sample = model.simulate(400_000, 1, np.random.default_rng(0))[:, 0]
    expected = np.sqrt(model.variances[-1]) / 100
    np.testing.assert_allclose(sample.std(axis=0), expected, rtol=0.03)


def test_margin_table_matches_exact_quantiles():
    grid, errors = garch_copula.margin_table(6.0, 4.0)
    x = np.array([0.01, 0.5, 2.0, 8.0, 40.0])
    exact = t.ppf(t.cdf(x, 6.0), 4.0) * np.sqrt(0.5)
    np.testing.assert_allclose(np.interp(x, grid, errors), exact, rtol=1e-4)


def test_copula_dof_is_recovered():
    rng = np.random.default_rng(5)
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    z = rng.standard_normal((10_000, 2)) @ np.linalg.cholesky(corr).T
    uniforms = t.cdf(z * np.sqrt(4 / rng.chisquare(4, (10_000, 1))), 4)
    assert garch_copula.fit_copula_dof(uniforms, corr, BOUNDS) == pytest.approx(4, rel=0.1)
    np.testing.assert_allclose(garch_copula.kendall_correlation(uniforms), corr, atol=0.03)


def test_garch_failure_uses_ewma(settings, returns, monkeypatch):
    def fail(*_args):
        raise ValueError("no convergence")

    monkeypatch.setattr(garch_copula, "fit_garch", fail)
    model = create_model("garch_copula", settings).fit(returns.to_numpy()[-500:])
    assert model.fallback_assets == tuple(range(6))
    assert all(p.omega == 0 and p.beta == settings.models.ewma_lambda for p in model.params)


def test_correlation_repair():
    broken = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    fixed = nearest_correlation(broken)
    np.linalg.cholesky(fixed + 1e-12 * np.eye(3))
    np.testing.assert_allclose(np.diag(fixed), 1)
