# pylint: disable=protected-access
import numpy as np
import pytest
import pymc as pm
from pymc.distributions.transforms import Chain, log
from pymc.logprob.transforms import LocTransform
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
        """Use each draw's upper bound for all four components of sigma."""
        # First undo the log transform on upper.
        # For an upper bound of 2, a value of 0.4 is 20% of the way across the interval.

        # `IntervalTransform.forward` returns log(0.2 / 0.8).
        # `IntervalTransform.backward` recovers the fraction and multiplies by 2.

        with pm.Model() as model:
            upper = pm.HalfNormal("upper")
            pm.Uniform("sigma", lower=0, upper=upper, shape=4)

        bounds = np.array([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]])
        fractions = np.array([0.2, 0.4, 0.6, 0.8])
        expected = bounds[..., np.newaxis] * fractions
        logits = np.broadcast_to(np.log(fractions / (1 - fractions)), expected.shape)

        var_info = get_model_information(model, model.initial_point())
        values = {"upper": var_info["upper"][2](np.log(bounds))}
        backward, forward = var_info["sigma"][2:]
        constrained = backward(logits, values)
        unconstrained = forward(expected, values)

        np.testing.assert_allclose(constrained, expected)
        np.testing.assert_allclose(unconstrained, logits)

    def test_log_transform_with_random_scale(self):
        """Transform sigma without supplying the scale of its prior."""
        # Changing tau changes the prior, but sigma stays positive for any tau.
        # `LogTransform.forward` takes log(sigma) and backward undoes it with exp.

        with pm.Model() as model:
            tau = pm.HalfNormal("tau")
            pm.HalfNormal("sigma", sigma=tau)

        draws = np.array([[0.5, 2.0]])

        info = get_model_information(model, model.initial_point())
        backward, forward = info["sigma"][2:]
        constrained = backward(np.log(draws))
        unconstrained = forward(draws)

        np.testing.assert_allclose(constrained, draws)
        np.testing.assert_allclose(unconstrained, np.log(draws))

    def test_nested_interval_transforms(self):
        """Use only the bounds needed by each interval."""
        # Once `bound` is known, only the right interval still needs tau.
        # `IntervalTransform.backward` maps zero to the midpoint of each interval.
        # At the midpoint the distances to the two bounds are equal.
        # `IntervalTransform.forward` takes the log of their ratio, so it returns log(1) = 0.

        with pm.Model() as model:
            tau = pm.HalfNormal("tau")
            bound = pm.Uniform("bound", 0, tau)
            pm.Uniform("left", 0, bound)
            pm.Uniform("right", bound, tau)

        bounds = np.array([[1.0, 3.0]])
        scales = np.array([[5.0, 11.0]])
        zeros = np.zeros_like(bounds)

        info = get_model_information(model, model.initial_point())
        left_backward, left_forward = info["left"][2:]
        right_backward, right_forward = info["right"][2:]

        left = left_backward(zeros, {"bound": bounds})
        left_logits = left_forward(bounds / 2, {"bound": bounds})
        values = {"bound": bounds, "tau": scales}
        right = right_backward(zeros, values)
        right_logits = right_forward((bounds + scales) / 2, values)

        np.testing.assert_allclose(left, bounds / 2)
        np.testing.assert_allclose(left_logits, 0, atol=1e-12)
        np.testing.assert_allclose(right, (bounds + scales) / 2)
        np.testing.assert_allclose(right_logits, 0, atol=1e-12)

    def test_transform_with_deterministic_lower_bound(self):
        """Compute each draw's lower bound from its two coefficients."""
        # Once we know `beta`, we can compute the lower bound without its prior mean `mu`.

        # `IntervalTransform.forward` takes the log of the distance above the lower bound.
        # `IntervalTransform.backward` recovers that distance with exp and adds it to the bound.

        with pm.Model() as model:
            mu = pm.Normal("mu")
            beta = pm.Normal("beta", mu=mu, shape=2)
            lower = pm.Deterministic("lower", pm.math.dot([1.0, 2.0], beta))
            pm.TruncatedNormal("x", mu=mu, lower=lower)

        coefficients = np.arange(12.0).reshape(2, 3, 2)
        values = {"beta": coefficients}
        bounds = coefficients[..., 0] + 2 * coefficients[..., 1]
        distances = np.arange(1.0, 7.0).reshape(2, 3)

        info = get_model_information(model, model.initial_point())
        backward, forward = info["x"][2:]
        constrained = backward(np.log(distances), values)
        unconstrained = forward(bounds + distances, values)

        np.testing.assert_allclose(constrained, bounds + distances)
        np.testing.assert_allclose(unconstrained, np.log(distances))

    def test_shifted_intercept_with_positive_prior(self):
        """Apply the log transform to the intercept at the predictor mean."""
        # `CustomDist` passes the size first and the offset second.
        # The offset is the predictor mean (2) times the slope.

        # `Chain.forward` adds the offset before taking the log of the positive intercept.
        # `Chain.backward` applies exp before subtracting the offset.
        # In the first draw, the intercept is 0.5 at the predictor mean and 0.5 - 2 = -1.5 at zero.

        with pm.Model() as model:
            slope = pm.Normal("slope")
            shift = LocTransform(lambda size, offset, *rngs: offset)
            pm.CustomDist(
                "alpha",
                2.0 * slope,
                dist=lambda offset, size: pm.HalfNormal.dist(size=size) - offset,
                transform=Chain([shift, log]),
                initval=1.0,
            )
        slopes = np.array([[1.0, -0.5]])
        centered = np.array([[0.5, 3.0]])
        original = centered - 2.0 * slopes

        info = get_model_information(model, model.initial_point())
        backward, forward = info["alpha"][2:]
        constrained = backward(np.log(centered), {"slope": slopes})
        unconstrained = forward(original, {"slope": slopes})

        np.testing.assert_allclose(constrained, original)
        np.testing.assert_allclose(unconstrained, np.log(centered))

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


def test_solve_reconstructs_nested_intervals():
    """Reconstruct each draw in the order tau, bound, sigma."""
    # `LogTransform.backward` recovers `tau` with exp.
    # `IntervalTransform.backward` uses `tau` as the upper limit for `bound`.
    # It then uses that draw's `bound` as the upper limit for `sigma`.

    # Both rows satisfy 0 < sigma < bound < tau, so each fitted mean can match its observation.

    with pm.Model() as model:
        tau = pm.HalfNormal("tau")
        bound = pm.Uniform("bound", 0, tau)
        sigma = pm.Uniform("sigma", 0, bound)
        pm.Normal("obs", mu=pm.math.stack([tau, bound, sigma]), sigma=1, observed=np.zeros(3))
    initial = model.initial_point()
    info = get_model_information(model, initial)
    objective = BatchedObjective(model, initial)
    guess = np.concatenate([np.ravel(value) for value in initial.values()])
    preds = [np.array([2.0, 1.0, 0.5]), np.array([4.0, 3.0, 1.0])]

    idata, _, _ = solve(objective, preds, guess, info, weights=None, tolerance=1e-6)

    for name, expected in zip(("tau", "bound", "sigma"), np.array(preds).T):
        np.testing.assert_allclose(idata.posterior[name].values, expected[None, :], atol=1e-4)


def test_solve_reconstructs_simplex():
    """Recover three category probabilities from two coordinates per draw."""
    # `SimplexTransform.backward` sets the third coordinate to the negative sum of the first two.
    # It then applies exp to all three values and divides each by their sum.

    # The best fit matches the observed proportions in each draw.
    # For example, counts of 2, 3 and 5 out of 10 give probabilities of 0.2, 0.3 and 0.5.

    with pm.Model() as model:
        weights = pm.Dirichlet("weights", a=np.ones(3))
        pm.Categorical("obs", p=weights, observed=np.zeros(10, dtype=int))
    initial = model.initial_point()
    info = get_model_information(model, initial)
    objective = BatchedObjective(model, initial)
    counts = np.array([[2, 3, 5], [5, 1, 4]])
    preds = [np.repeat(np.arange(3), row) for row in counts]

    idata, _, _ = solve(objective, preds, np.zeros(2), info, weights=None, tolerance=1e-6)

    draws = idata.posterior["weights"].values
    assert draws.shape == (1, 2, 3)
    np.testing.assert_allclose(draws.sum(axis=-1), 1.0)
    np.testing.assert_allclose(draws[0], counts / 10, atol=1e-4)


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
