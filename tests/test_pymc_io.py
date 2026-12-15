# pylint: disable=protected-access
import numpy as np
import pytest
import pymc as pm
from scipy.optimize import minimize
from scipy.special import gammaln

from kulprit.projection.pymc_io import (
    add_switches,
    BatchedObjective,
    turn_off_terms,
    get_model_information,
    get_term_variables,
)
from kulprit.projection.solver import _solve_batched, solve
from tests import KulpritTest


class TestProjector(KulpritTest):
    """Test projection methods."""

    def test_compute_new_model(self, pymc_model):
        ref_terms = [fvar.name for fvar in pymc_model.free_RVs]
        _, switches = add_switches(pymc_model, ref_terms)
        term_names = ref_terms[-1:]
        turn_off_terms(switches, ref_terms, term_names)

    def test_get_model_information(self, pymc_model):
        var_info = get_model_information(pymc_model, pymc_model.initial_point())
        assert "x" in var_info
        assert isinstance(var_info["x"], tuple)
        assert len(var_info["x"]) == 4
        assert isinstance(var_info["x"][1], int)
        assert var_info["x"][2] is None
        assert var_info["x"][3] is None

        # transformed variables carry both directions and they round-trip
        backward, forward = var_info["sigma"][2], var_info["sigma"][3]
        assert backward is not None
        assert forward is not None
        target = 1.7
        unconstrained = float(np.ravel(forward(np.array([[target]])))[0])
        assert np.allclose(np.ravel(backward(np.array([[unconstrained]])))[0], target)

    def test_get_model_information_dependent_transform(self):
        with pm.Model() as model:
            upper = pm.HalfNormal("upper")
            pm.Uniform("sigma", lower=0, upper=upper, shape=3)
        var_info = get_model_information(model, model.initial_point())
        upper_draws = var_info["upper"][2](np.log([[2.0, 4.0]]))
        values = {"upper": upper_draws}
        sigma_draws = var_info["sigma"][2](np.zeros((1, 2, 3)), values)
        assert np.allclose(sigma_draws, upper_draws[..., None] / 2 * np.ones(3))
        assert np.allclose(var_info["sigma"][3](sigma_draws, values), 0)

    def test_get_term_variables_missing_term(self, pymc_model):
        with pytest.raises(KeyError):
            get_term_variables(pymc_model, ["term_that_does_not_exist"])


def _poisson_model():
    """Small Poisson regression with a single predictor; also returns the predictor."""
    rng = np.random.default_rng(0)
    x_data = rng.normal(size=30)
    with pm.Model() as model:
        intercept = pm.Normal("Intercept", mu=0, sigma=1)
        slope = pm.Normal("x", mu=0, sigma=1)
        pm.Poisson("obs", mu=pm.math.exp(intercept + slope * x_data), observed=rng.poisson(2, 30))
    return model, x_data


def _poisson_nll(params, rows, x_data):
    """Reference negative log-likelihood and gradient of ``_poisson_model`` for one draw.

    ``params`` is ``(Intercept, x)``; the log-likelihoods of the ``rows`` are summed.
    """
    eta = params[0] + params[1] * x_data
    rate = np.exp(eta)
    value, grad = 0.0, np.zeros(2)
    for y in rows:
        value += np.sum(rate - y * eta + gammaln(y + 1))
        grad += [np.sum(rate - y), np.sum((rate - y) * x_data)]
    return value, grad


def test_batched_objective_matches_reference():
    """Batched values and gradients match an explicit likelihood, draw by draw."""
    model, x_data = _poisson_model()
    initial_point = model.initial_point()
    assert list(initial_point) == ["Intercept", "x"]
    batched = BatchedObjective(model, initial_point)

    rng = np.random.default_rng(1)
    params = rng.normal(scale=0.3, size=(5, 2))
    rows = (rng.poisson(2, size=(5, 30)), rng.poisson(2, size=(5, 30)))
    values, grads = batched.value_grad(params, rows)
    for s in range(5):
        value, grad = _poisson_nll(params[s], (rows[0][s], rows[1][s]), x_data)
        assert values[s] == pytest.approx(value, rel=1e-10)
        np.testing.assert_allclose(grads[s], grad, rtol=1e-10)


def test_batched_solve_reaches_reference_optimum():
    """The batched BFGS projection matches a per-draw BFGS solve of the reference."""
    model, x_data = _poisson_model()
    initial_point = model.initial_point()
    var_info = get_model_information(model, initial_point)
    guess = np.concatenate([np.ravel(value) for value in initial_point.values()])
    rng = np.random.default_rng(2)
    preds = [(rng.poisson(2, 30), rng.poisson(2, 30)) for _ in range(8)]
    # a tight tolerance: the default stops at an objective gap of about 1e-4 per draw
    idata, loss, _ = solve(
        BatchedObjective(model, initial_point), preds, guess, var_info, None, 1e-4
    )

    reference = [
        minimize(_poisson_nll, guess, args=(pred, x_data), jac=True, method="BFGS", tol=1e-10)
        for pred in preds
    ]
    np.testing.assert_allclose(
        idata.posterior["x"].values[0], [opt.x[1] for opt in reference], atol=1e-4
    )
    np.testing.assert_allclose(
        idata.posterior["Intercept"].values[0], [opt.x[0] for opt in reference], atol=1e-4
    )
    assert loss == pytest.approx(0.5 * np.mean([opt.fun for opt in reference]), abs=1e-6)


def test_get_term_variables_excludes_nested_sigma_hyperprior():
    """A hierarchical (nested) prior on sigma should be fully excluded, not just its name."""

    term_name = "Days|Subject"
    with pm.Model() as model:
        sigma_tau = pm.HalfNormal(f"{term_name}_sigma_tau", sigma=1)
        sigma = pm.HalfNormal(f"{term_name}_sigma", sigma=sigma_tau)
        offset = pm.Normal(f"{term_name}_offset", mu=0, sigma=1, shape=3)
        pm.Deterministic(term_name, offset * sigma)
        pm.Normal("Intercept", mu=0, sigma=1)
        pm.Normal("obs", mu=0, sigma=1, observed=[0.0, 1.0, 2.0])

    active_vars = get_term_variables(model, [term_name])[term_name]

    assert f"{term_name}_offset" in active_vars
    assert f"{term_name}_sigma" not in active_vars
    assert f"{term_name}_sigma_tau" not in active_vars


class _QuadraticWithHoles:
    """Per-draw quadratic objective, not finite in some regions (for restart tests).

    Draws with a target below 1 are not finite where the parameter exceeds 5, and a
    draw with a NaN target is never finite.
    """

    obs_dtype = "float64"

    def value_grad(self, params, rows):
        target = rows[0][:, :1]
        value = ((params - target) ** 2).sum(axis=1)
        grad = 2.0 * (params - target)
        bad = np.isnan(target[:, 0]) | ((target[:, 0] < 1) & (params[:, 0] > 5))
        return np.where(bad, np.inf, value), np.where(bad[:, None], 0.0, grad)


def test_batched_solve_restarts_and_drops_failed_draws():
    """Draws not finite at the shared start are restarted; hopeless ones are dropped."""
    # draw 0 (target 10) seeds the shared start at 10, where draws 1 and 2 are not finite
    preds = [np.array([10.0]), np.array([0.0]), np.array([0.5]), np.array([np.nan])]
    with pytest.warns(UserWarning, match="failed for 1 of 4 draws"):
        idata, loss, kept = solve(
            _QuadraticWithHoles(),
            preds,
            np.array([0.0]),
            {"x": ((1,), 1, None, None)},
            None,
            1,
        )
    np.testing.assert_allclose(np.ravel(idata.posterior["x"].values), [10.0, 0.0, 0.5], atol=1e-4)
    np.testing.assert_array_equal(kept, [True, True, True, False])
    assert np.isfinite(loss)


def test_batched_solve_separable_seed():
    """A separable first draw does not spoil the projection of the others."""
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(size=100), rng.uniform(size=(100, 4)) < 0.05])
    with pm.Model() as model:
        beta = pm.Normal("beta", 0, 10, shape=5)
        pm.Bernoulli("y", logit_p=x @ beta, observed=np.zeros(100, dtype=int))
    objective = BatchedObjective(model, model.initial_point())
    separable = (x[:, 0] > 0).astype(int)
    others = [rng.binomial(1, 0.5, size=100) for _ in range(5)]
    guess, idx = np.zeros(5), np.arange(5)
    _, values = _solve_batched(objective, [separable, *others], guess, idx, 1)
    for value, other in zip(values[1:], others):
        _, expected = _solve_batched(objective, [other], guess, idx, 1)
        assert value == pytest.approx(expected[0], abs=1e-2)
