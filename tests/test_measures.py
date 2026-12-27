"""Reference values for VaR, ES and contributions."""

import numpy as np
import pytest

from mcrisk.models.mc_normal import MonteCarloNormal
from mcrisk.models.mc_student import MonteCarloStudent, fit_dof
from mcrisk.models.parametric import ParametricNormal
from mcrisk.risk.contributions import component_es, component_var, diversification_benefit
from mcrisk.risk.limits import check_limit
from mcrisk.risk.measures import (
    compound_losses,
    simulate_losses,
    standard_errors,
    student_var_es,
    var_es,
)

N = 1_000_000
BATCH = 100_000


def test_closed_form_matches_reference(reference):
    weights, cov, value = reference
    var, es = ParametricNormal().set_covariance(cov).closed_form(weights, 0.99, 1)
    assert var * value == pytest.approx(16_626, abs=1)
    assert es * value == pytest.approx(19_048, abs=1)


def test_square_root_of_time(reference):
    weights, cov, _ = reference
    model = ParametricNormal().set_covariance(cov)
    one, twenty = (model.closed_form(weights, 0.99, h) for h in (1, 20))
    assert np.array(twenty) == pytest.approx(np.array(one) * np.sqrt(20))


def test_normal_monte_carlo_matches_closed_form(reference):
    weights, cov, value = reference
    model = MonteCarloNormal().set_covariance(cov)
    losses = simulate_losses(model, weights, N, 1, np.random.default_rng(42), BATCH)
    var, es = var_es(losses.total * value, 0.99)
    assert var == pytest.approx(16_626, rel=0.01)
    assert es == pytest.approx(19_048, rel=0.01)


def test_student_monte_carlo_matches_reference(reference):
    weights, cov, value = reference
    model = MonteCarloStudent((2.1, 50)).set_parameters(cov, 4.0)
    losses = simulate_losses(model, weights, N, 1, np.random.default_rng(42), BATCH)
    var, es = var_es(losses.total * value, 0.99)
    assert var == pytest.approx(18_940, rel=0.02)
    assert es == pytest.approx(26_350, rel=0.02)
    exact = student_var_es(np.sqrt(weights @ cov @ weights) * value, 4.0, 0.99)
    assert (var, es) == pytest.approx(exact, rel=0.02)


def test_dof_is_recovered(reference):
    _, cov, _ = reference
    sample = MonteCarloStudent((2.1, 50)).set_parameters(cov, 5.0)
    returns = sample.simulate(20_000, 1, np.random.default_rng(1))[:, 0]
    assert fit_dof(returns, cov, (2.1, 50)) == pytest.approx(5.0, rel=0.05)


def test_components_sum_to_total(reference):
    weights, cov, _ = reference
    model = ParametricNormal().set_covariance(cov)
    var, _ = model.closed_form(weights, 0.99, 20)
    assert component_var(weights, cov, 0.99, 20).sum() == pytest.approx(var)
    losses = simulate_losses(model, weights, 50_000, 20, np.random.default_rng(2), 20_000)
    np.testing.assert_allclose(losses.by_asset.sum(axis=1), losses.total, atol=1e-12)
    assert component_es(losses, 0.99).sum() == pytest.approx(var_es(losses.total, 0.99)[1])
    assert 0 < diversification_benefit(losses, 0.99) < 1


def test_compounding():
    paths = np.array([[[0.10, 0.0], [0.0, -0.20]]])
    losses = compound_losses(paths, np.array([0.5, 0.5]))
    assert losses.total[0] == pytest.approx(1 - 1.05 * 0.90)


def test_standard_errors_match_repeated_runs():
    rng = np.random.default_rng(3)
    runs = [rng.standard_normal(10_000) for _ in range(400)]
    spread = np.std([var_es(run, 0.99) for run in runs], axis=0)
    average = np.mean([standard_errors(run, 0.99) for run in runs], axis=0)
    np.testing.assert_allclose(average, spread, rtol=0.12)


@pytest.mark.parametrize(("var", "status"), [(0.10, "ok"), (0.17, "warning"), (0.21, "breach")])
def test_limit_status(settings, var, status):
    assert check_limit(var, settings.limits).status == status
