import numpy as np
import pytest
import pymc as pm
from scipy.optimize import minimize
from scipy.special import gammaln

from kulprit.projection.pymc_io import (
    add_switches,
    BatchedObjective,
    BatchedMarginalObjective,
    compile_marginal_mllk,
    turn_off_terms,
    get_model_information,
    get_term_partition,
    get_term_variables,
    ProbedMarginalObjective,
    _blocks_to_dense,
)
from kulprit.projection.solver import solve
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
    idata, loss = solve(BatchedObjective(model, initial_point), preds, guess, var_info, None, 1e-4)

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


def _hierarchical_model():
    """Small non-centered hierarchical model with a linked group-specific term."""

    term_name = "1|Group"
    group = np.array([0, 1, 2, 0, 1, 2])
    with pm.Model() as model:
        sigma = pm.HalfNormal(f"{term_name}_sigma", sigma=1)
        offset = pm.Normal(f"{term_name}_offset", mu=0, sigma=1, shape=3)
        coef = pm.Deterministic(term_name, offset * sigma)
        intercept = pm.Normal("Intercept", mu=0, sigma=1)
        pm.Normal(
            "obs",
            mu=intercept + coef[group],
            sigma=1,
            observed=np.array([0.5, -0.2, 1.1, 0.3, -0.4, 0.9]),
        )
    return model


def test_compile_marginal_mllk_without_group_terms(pymc_model):
    """Without group terms the marginal objective reduces to the plain likelihood."""

    term_names = [rv.name for rv in pymc_model.free_RVs]
    partition = get_term_partition(pymc_model, term_names)
    objective = compile_marginal_mllk(pymc_model, pymc_model.initial_point(), partition, {})

    initial_point = pymc_model.initial_point()
    params = np.concatenate([np.ravel(initial_point[key]) for key in initial_point])
    observed = pymc_model.rvs_to_values[pymc_model.observed_RVs[0]]
    y = np.zeros(np.asarray(observed.data).size)
    value, grad, hess = objective.dense(params, (y,))
    assert np.isfinite(value)
    assert np.isfinite(grad).all()
    assert np.isfinite(hess).all()
    assert not objective.has_probe


def test_marginal_objective_counts_the_prior_once_for_pairs_of_rows():
    """A pair of pseudo-observation rows adds the observation terms but one prior."""

    model = _hierarchical_model()
    term_name = "1|Group"
    switched, switches = add_switches(model, [term_name])
    partition = get_term_partition(switched, [term_name])
    objective = compile_marginal_mllk(switched, switched.initial_point(), partition, switches)
    params, _ = _inner_offset_indices(switched)
    y0 = np.array([0.5, -0.2, 1.1, 0.3, -0.4, 0.9])
    y1 = np.array([-0.1, 0.4, 0.2, -0.7, 0.8, 0.1])

    pair_value = objective.dense(params, (y0, y1))[0]
    obs_only_y1 = objective._dense(params, y1, np.array(0.0))[0]  # pylint: disable=W0212
    assert pair_value == pytest.approx(objective.dense(params, (y0,))[0] + obs_only_y1)
    assert objective.dense(params, ((y0, y1),))[0] == pytest.approx(pair_value)


def _inner_offset_indices(model):
    initial_point = model.initial_point()
    flat_keys = [key for key in initial_point for _ in range(np.size(initial_point[key]))]
    params = np.concatenate([np.ravel(initial_point[key]) for key in initial_point])
    inner_idx = np.where(np.array(flat_keys) == "1|Group_offset")[0]
    return params, inner_idx


def _compiled_hierarchical_objective():
    model = _hierarchical_model()
    term_name = "1|Group"
    switched, switches = add_switches(model, [term_name])
    partition = get_term_partition(switched, [term_name])
    objective = compile_marginal_mllk(switched, switched.initial_point(), partition, switches)
    params, inner_idx = _inner_offset_indices(switched)
    return objective, params, inner_idx


def _assert_system_matches_dense(probed, objective, params, inner_idx, pred):
    value, grad, blocks = probed.system(params, pred)
    exact_value, exact_grad, exact_hess = objective.dense(params, pred)
    assert value == pytest.approx(float(exact_value))
    np.testing.assert_allclose(grad, exact_grad[inner_idx])
    np.testing.assert_allclose(
        _blocks_to_dense(blocks, inner_idx.size),
        exact_hess[np.ix_(inner_idx, inner_idx)],
        rtol=1e-8,
        atol=1e-8,
    )


def test_probed_marginal_objective_matches_autodiff_hessian(monkeypatch):
    """The Hessian-vector probe must reproduce the dense inner Hessian block."""

    monkeypatch.setattr(ProbedMarginalObjective, "MIN_INNER_FOR_PROBE", 0)
    objective, params, inner_idx = _compiled_hierarchical_objective()
    y0 = np.array([0.5, -0.2, 1.1, 0.3, -0.4, 0.9])
    y1 = np.array([-0.1, 0.4, 0.2, -0.7, 0.8, 0.1])

    probed = ProbedMarginalObjective(objective, inner_idx, params, y0, y1)
    assert probed.usable

    for pred in [(y0,), (y1,), (y0, y1)]:
        _assert_system_matches_dense(probed, objective, params, inner_idx, pred)


def test_probed_marginal_objective_skips_probe_for_few_inner_parameters():
    """Small inner sets use the dense autodiff Hessian and never compile the probe."""

    objective, params, inner_idx = _compiled_hierarchical_objective()
    y0 = np.array([0.5, -0.2, 1.1, 0.3, -0.4, 0.9])

    probed = ProbedMarginalObjective(objective, inner_idx, params, y0)
    assert not probed.usable
    _assert_system_matches_dense(probed, objective, params, inner_idx, (y0,))


def test_probed_marginal_objective_falls_back_without_probe(monkeypatch):
    """Without a compiled probe the wrapper must use the dense Hessian."""

    monkeypatch.setattr(ProbedMarginalObjective, "MIN_INNER_FOR_PROBE", 0)
    objective, params, inner_idx = _compiled_hierarchical_objective()
    objective._make_probe = None  # pylint: disable=protected-access
    y0 = np.array([0.5, -0.2, 1.1, 0.3, -0.4, 0.9])

    probed = ProbedMarginalObjective(objective, inner_idx, params, y0)
    assert not probed.usable
    _assert_system_matches_dense(probed, objective, params, inner_idx, (y0,))


def test_probed_marginal_objective_recovers_blocks_of_size_three(monkeypatch):
    """Three group-specific terms per group give blocks of size three (three probes)."""

    monkeypatch.setattr(ProbedMarginalObjective, "MIN_INNER_FOR_PROBE", 0)
    rng = np.random.default_rng(3)
    n_groups, n_obs = 4, 24
    group = np.tile(np.arange(n_groups), n_obs // n_groups)
    covariates = rng.normal(size=(2, n_obs))
    terms = ["1|G", "x|G", "z|G"]
    with pm.Model() as model:
        mu = 0.0
        for term, covariate in zip(terms, [np.ones(n_obs), *covariates]):
            sigma = pm.HalfNormal(f"{term}_sigma", sigma=1)
            offset = pm.Normal(f"{term}_offset", mu=0, sigma=1, shape=n_groups)
            mu = mu + pm.Deterministic(term, offset * sigma)[group] * covariate
        pm.Normal("obs", mu=mu, sigma=1, observed=rng.normal(size=n_obs))

    switched, switches = add_switches(model, terms)
    partition = get_term_partition(switched, terms)
    objective = compile_marginal_mllk(switched, switched.initial_point(), partition, switches)
    initial_point = switched.initial_point()
    keys = [key for key in initial_point for _ in range(np.size(initial_point[key]))]
    params = np.concatenate([np.ravel(initial_point[key]) for key in initial_point])
    inner_idx = np.where(np.char.endswith(np.array(keys), "_offset"))[0]
    y0, y1 = rng.normal(size=(2, n_obs))

    probed = ProbedMarginalObjective(objective, inner_idx, params, y0, y1)
    assert probed.usable
    assert probed._directions.shape[1] == 3  # pylint: disable=protected-access
    for pred in [(y0,), (y0, y1)]:
        _assert_system_matches_dense(probed, objective, params, inner_idx, pred)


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


def _batched_laplace_setup(probe_blocks):
    from kulprit.projection.solver import BatchedLaplace  # pylint: disable=import-outside-toplevel

    model = _hierarchical_model()
    term_name = "1|Group"
    switched, switches = add_switches(model, [term_name])
    initial_point = switched.initial_point()
    partition = get_term_partition(switched, [term_name])
    dense = compile_marginal_mllk(switched, initial_point, partition, switches)
    batched = BatchedMarginalObjective(switched, initial_point, partition, switches)
    params, inner_idx = _inner_offset_indices(switched)
    if probe_blocks:
        # each offset is its own block: one probe direction for all of them
        directions = np.zeros((1, params.size))
        directions[0, inner_idx] = 1.0
        groups = [np.arange(inner_idx.size)[:, None]]
    else:
        directions = np.zeros((inner_idx.size, params.size))
        directions[np.arange(inner_idx.size), inner_idx] = 1.0
        groups = [np.arange(inner_idx.size)[None]]
    laplace = BatchedLaplace(batched, inner_idx, groups, directions)
    return dense, laplace, params, inner_idx


@pytest.mark.parametrize("probe_blocks", [True, False])
def test_batched_laplace_matches_per_draw_profile(probe_blocks):
    """Batched Laplace values match the per-draw Newton profile; gradients match FD."""
    # pylint: disable=import-outside-toplevel
    from kulprit.projection.solver import _laplace_value, _newton_inner

    dense, laplace, params, inner_idx = _batched_laplace_setup(probe_blocks)
    rng = np.random.default_rng(3)
    num_draws = 3
    starts = np.tile(params, (num_draws, 1))
    outer_idx = np.setdiff1d(np.arange(params.size), inner_idx)
    starts[:, outer_idx] += rng.normal(scale=0.3, size=(num_draws, outer_idx.size))
    rows = (rng.normal(size=(num_draws, 6)), rng.normal(size=(num_draws, 6)))
    values, grads, updated = laplace.value_grad(starts, rows)

    probe = ProbedMarginalObjective(dense, inner_idx, params, (rows[0][0], rows[1][0]))
    for s in range(num_draws):
        pred = (rows[0][s], rows[1][s])
        b_hat, value, logdet = _newton_inner(probe, starts[s], inner_idx, pred)
        assert values[s] == pytest.approx(_laplace_value(value, logdet, inner_idx.size), rel=1e-6)
        np.testing.assert_allclose(updated[s, inner_idx], b_hat, atol=1e-5)

        def laplace_at(x, s=s):
            return laplace.value_grad(x[None], (rows[0][s : s + 1], rows[1][s : s + 1]))[0][0]

        eps = 1e-5
        for j in outer_idx:
            step = np.zeros(params.size)
            step[j] = eps
            numeric = (laplace_at(starts[s] + step) - laplace_at(starts[s] - step)) / (2 * eps)
            assert grads[s, j] == pytest.approx(numeric, rel=1e-4, abs=1e-6)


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
        idata, loss = solve(
            _QuadraticWithHoles(),
            preds,
            np.array([0.0]),
            {"x": ((1,), 1, None, None)},
            None,
            1,
        )
    np.testing.assert_allclose(np.ravel(idata.posterior["x"].values), [10.0, 0.0, 0.5], atol=1e-4)
    assert np.isfinite(loss)
