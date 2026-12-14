# pylint: disable=protected-access
import numpy as np
import pytest
import pymc as pm
from scipy.linalg import LinAlgError
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags

from kulprit.projection.pymc_io import BatchedObjective, add_switches, get_term_partition
from kulprit.projection.laplace import (
    GroupStructureError,
    LaplaceObjective,
    GroupEffectsObjective,
    _SchurFactor,
)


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


def _hierarchical_laplace(params, rows, sigma_idx, inner_idx, intercept_idx):
    """Closed-form Laplace profile of ``_hierarchical_model`` for one draw.

    The cost is quadratic in the offsets ``b``: Gaussian rows with unit noise around
    ``Intercept + sigma * b[group]`` plus a standard normal prior on ``b``, counted once.
    """
    group = np.array([0, 1, 2, 0, 1, 2])
    sigma, intercept = np.exp(params[sigma_idx]), params[intercept_idx]
    counts = len(rows) * np.bincount(group, minlength=3)
    curvature = counts * sigma**2 + 1.0
    residual_sums = sum(np.bincount(group, weights=row - intercept, minlength=3) for row in rows)
    b_hat = sigma * residual_sums / curvature
    cost = 0.5 * np.sum(b_hat**2) + 1.5 * np.log(2 * np.pi)
    for row in rows:
        cost += 0.5 * np.sum((row - intercept - sigma * b_hat[group]) ** 2)
        cost += 0.5 * row.size * np.log(2 * np.pi)
    laplace = cost + 0.5 * np.sum(np.log(curvature)) - 0.5 * inner_idx.size * np.log(2 * np.pi)
    return laplace, b_hat


def _group_hessian(rng, sizes, nested, n_obs=300):
    """``J' W J + I`` with one level per observation and variable, and the variable groups."""
    first = rng.integers(sizes[0], size=n_obs)
    cols, groups, offset = [], [], 0
    for k, size in enumerate(sizes):
        level = first if (k == 0 or nested) else rng.integers(size, size=n_obs)
        cols.append(level + offset)
        groups.append(np.arange(offset, offset + size))
        offset += size
    cols = np.stack(cols, axis=1)
    rows = np.repeat(np.arange(n_obs), len(sizes))
    jac = csr_matrix((rng.normal(size=cols.size), (rows, cols.ravel())), shape=(n_obs, offset))
    weights = rng.uniform(0.5, 2.0, n_obs)
    return csr_matrix(jac.T @ diags(weights) @ jac + diags(np.ones(offset))), groups


@pytest.mark.parametrize(
    "sizes, nested, n_dense",
    [([30, 20], False, 20), ([25, 25], True, 0), ([15, 12, 9], False, 21), ([40], False, 0)],
    ids=["crossed", "nested", "three-crossed", "single"],
)
def test_schur_factor_matches_dense_algebra(sizes, nested, n_dense):
    """Log-determinant, solves and inverse entries match dense linear algebra."""
    rng = np.random.default_rng(0)
    matrix, groups = _group_hessian(rng, sizes, nested)
    factor = _SchurFactor(matrix, groups)
    dense = matrix.toarray()
    inverse = np.linalg.inv(dense)
    assert (0 if factor._chol is None else factor._chol[0].shape[0]) == n_dense

    assert 2 * factor.half_logdet() == pytest.approx(np.linalg.slogdet(dense)[1], rel=1e-12)
    rhs = rng.normal(size=dense.shape[0])
    np.testing.assert_allclose(factor.solve(rhs), np.linalg.solve(dense, rhs), atol=1e-12)
    rows, cols = rng.integers(dense.shape[0], size=(2, 500))
    np.testing.assert_allclose(factor.inverse_entries(rows, cols), inverse[rows, cols], atol=1e-12)
    diagonal = np.arange(dense.shape[0])
    np.testing.assert_allclose(
        factor.inverse_entries(diagonal, diagonal), np.diag(inverse), atol=1e-12
    )


def test_schur_factor_rejects_indefinite_matrices():
    rng = np.random.default_rng(1)
    matrix, groups = _group_hessian(rng, [10, 8], False)
    with pytest.raises(LinAlgError):
        _SchurFactor(matrix - diags(np.full(matrix.shape[0], 50.0)), groups)


def _crossed_model(likelihood):
    """Non-centered crossed group effects ``(1|g) + (1|h)``, Bambi style."""
    rng = np.random.default_rng(2)
    group_g = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    group_h = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3])
    with pm.Model() as model:
        coefs = {}
        for term, size in (("1|g", 3), ("1|h", 4)):
            sigma = pm.HalfNormal(f"{term}_sigma", sigma=1)
            offset = pm.Normal(f"{term}_offset", mu=0, sigma=1, shape=size)
            coefs[term] = pm.Deterministic(term, offset * sigma)
        intercept = pm.Normal("Intercept", mu=0, sigma=1)
        eta = intercept + coefs["1|g"][group_g] + coefs["1|h"][group_h]
        if likelihood == "poisson":
            pm.Poisson("obs", mu=pm.math.exp(eta), observed=rng.poisson(2.0, size=12))
        else:
            # the mean enters both parameters of the beta distribution
            mean = pm.math.sigmoid(eta)
            pm.Beta("obs", alpha=5 * mean, beta=5 * (1 - mean), observed=rng.beta(2, 2, size=12))
    return model, ["1|g", "1|h"]


def _group_effects_setup(model, terms):
    switched, switches = add_switches(model, terms)
    initial_point = switched.initial_point()
    flat_keys = np.array([key for key in initial_point for _ in range(np.size(initial_point[key]))])
    params = np.concatenate([np.ravel(initial_point[key]) for key in initial_point])
    partition = get_term_partition(switched, terms)
    marginal = GroupEffectsObjective(switched, initial_point, partition, switches, flat_keys)
    inner_idx = np.flatnonzero(np.char.endswith(flat_keys.astype(str), "_offset"))
    return marginal, params, inner_idx, flat_keys


def _reference_laplace(marginal, params, rows, inner_idx):
    """Laplace value from a numerical inner optimum and an autodiff dense Hessian."""
    rows = tuple(row[None] for row in rows)

    def cost(inner):
        point = params.copy()
        point[inner_idx] = inner
        value, grad = marginal.parts(point[None], rows)[:2]
        return value[0], grad[0, inner_idx]

    res = minimize(cost, params[inner_idx], jac=True, method="BFGS", options={"gtol": 1e-10})
    point = params.copy()
    point[inner_idx] = res.x
    vectors = np.zeros((inner_idx.size, params.size))
    vectors[np.arange(inner_idx.size), inner_idx] = 1.0
    hessian = marginal.hvp(
        np.tile(point, (inner_idx.size, 1)),
        tuple(np.repeat(r, inner_idx.size, 0) for r in rows),
        vectors,
    )[:, inner_idx]
    logdet = np.linalg.slogdet(hessian)[1]
    return res.fun + 0.5 * logdet - 0.5 * inner_idx.size * np.log(2 * np.pi), res.x


def test_group_effects_objective_counts_the_prior_once_for_pairs_of_rows():
    """A pair of rows adds the observation terms of both but the group prior once."""
    model = _hierarchical_model()
    marginal, params, _, _ = _group_effects_setup(model, ["1|Group"])
    likelihood = BatchedObjective(model, model.initial_point())
    y0 = np.array([[0.5, -0.2, 1.1, 0.3, -0.4, 0.9]])
    y1 = np.array([[-0.1, 0.4, 0.2, -0.7, 0.8, 0.1]])
    pair = marginal.parts(params[None], (y0, y1))[0][0]
    single = marginal.parts(params[None], (y0,))[0][0]
    assert pair == pytest.approx(single + likelihood.value_grad(params[None], (y1,))[0][0])


def test_group_effects_objective_hessian_matches_finite_differences():
    """Hessian-vector products match finite differences of the gradient."""
    model = _hierarchical_model()
    marginal, params, _, _ = _group_effects_setup(model, ["1|Group"])
    rng = np.random.default_rng(4)
    point = params + rng.normal(scale=0.3, size=params.size)
    rows = (rng.normal(size=(1, 6)), rng.normal(size=(1, 6)))
    size = params.size
    hessian = marginal.hvp(
        np.tile(point, (size, 1)), tuple(np.repeat(r, size, 0) for r in rows), np.eye(size)
    )
    eps = 1e-6
    for j in range(size):
        step = np.zeros(size)
        step[j] = eps
        grad_plus = marginal.parts((point + step)[None], rows)[1][0]
        grad_minus = marginal.parts((point - step)[None], rows)[1][0]
        np.testing.assert_allclose(hessian[j], (grad_plus - grad_minus) / (2 * eps), atol=1e-5)


def test_laplace_objective_matches_closed_form_profile():
    """Values, inner modes and gradients match the closed form of a Gaussian model."""
    model = _hierarchical_model()
    marginal, params, inner_idx, keys = _group_effects_setup(model, ["1|Group"])
    (sigma_idx,) = np.flatnonzero(keys == "1|Group_sigma_log__")
    (intercept_idx,) = np.flatnonzero(keys == "Intercept")
    rng = np.random.default_rng(3)
    rows = (rng.normal(size=(3, 6)), rng.normal(size=(3, 6)))
    laplace = LaplaceObjective.from_structure(marginal, inner_idx, params, rows)

    outer_idx = np.setdiff1d(np.arange(params.size), inner_idx)
    starts = np.tile(params, (3, 1))
    starts[:, outer_idx] += rng.normal(scale=0.3, size=(3, outer_idx.size))
    values, grads, updated = laplace.value_grad(starts, rows)
    for s in range(3):
        pred = (rows[0][s], rows[1][s])

        def reference(x, pred=pred):
            return _hierarchical_laplace(x, pred, sigma_idx, inner_idx, intercept_idx)

        value, b_hat = reference(starts[s])
        assert values[s] == pytest.approx(value, rel=1e-8)
        np.testing.assert_allclose(updated[s, inner_idx], b_hat, atol=1e-6)
        for j in outer_idx:
            step = np.zeros(params.size)
            step[j] = 1e-6
            numeric = (reference(starts[s] + step)[0] - reference(starts[s] - step)[0]) / 2e-6
            assert grads[s, j] == pytest.approx(numeric, rel=1e-5, abs=1e-6)
        np.testing.assert_array_equal(grads[s, inner_idx], 0.0)


@pytest.mark.parametrize("likelihood", ["poisson", "beta"])
def test_laplace_objective_matches_numerical_reference_for_crossed_effects(likelihood):
    """Crossed effects with non-Gaussian likelihoods match a numerical Laplace reference."""
    model, terms = _crossed_model(likelihood)
    marginal, params, inner_idx, _ = _group_effects_setup(model, terms)
    rng = np.random.default_rng(4)
    observed = np.asarray(model.rvs_to_values[model.observed_RVs[0]].data)
    if likelihood == "poisson":
        rows = (
            rng.poisson(observed + 0.5, size=(2, 12)),
            rng.poisson(observed + 0.5, size=(2, 12)),
        )
    else:
        rows = (rng.beta(2, 2, size=(2, 12)), rng.beta(2, 2, size=(2, 12)))
    laplace = LaplaceObjective.from_structure(marginal, inner_idx, params, rows)

    outer_idx = np.setdiff1d(np.arange(params.size), inner_idx)
    starts = np.tile(params, (2, 1))
    starts[:, outer_idx] += rng.normal(scale=0.2, size=(2, outer_idx.size))
    values, grads, updated = laplace.value_grad(starts, rows)
    for s in range(2):
        pred = (rows[0][s], rows[1][s])
        value, b_hat = _reference_laplace(marginal, starts[s], pred, inner_idx)
        # the inner solve stops once the Newton decrement is below 1e-8
        assert values[s] == pytest.approx(value, abs=1e-6)
        np.testing.assert_allclose(updated[s, inner_idx], b_hat, atol=1e-5)
        eps = 1e-4
        for j in outer_idx:
            step = np.zeros(params.size)
            step[j] = eps
            plus = _reference_laplace(marginal, starts[s] + step, pred, inner_idx)[0]
            minus = _reference_laplace(marginal, starts[s] - step, pred, inner_idx)[0]
            assert grads[s, j] == pytest.approx((plus - minus) / (2 * eps), rel=1e-4, abs=1e-6)


def test_laplace_objective_rejects_effects_that_are_not_linear():
    """Group effects entering the linear predictor non-linearly fail the Hessian check."""
    group = np.array([0, 1, 2, 0, 1, 2])
    with pm.Model() as model:
        sigma = pm.HalfNormal("1|Group_sigma", sigma=1)
        offset = pm.Normal("1|Group_offset", mu=0, sigma=1, shape=3)
        coef = pm.Deterministic("1|Group", offset * sigma)
        intercept = pm.Normal("Intercept", mu=0, sigma=1)
        pm.Normal("obs", mu=intercept + coef[group] ** 3, sigma=1, observed=np.linspace(-1, 1, 6))
    marginal, params, inner_idx, _ = _group_effects_setup(model, ["1|Group"])
    rows = (np.linspace(-1, 1, 6)[None],)
    with pytest.raises(GroupStructureError):
        LaplaceObjective.from_structure(marginal, inner_idx, params + 0.3, rows)


def test_hessian():
    """Hessians match finite differences of the gradient."""
    model = _hierarchical_model()
    _, params, _, _ = _group_effects_setup(model, ["1|Group"])
    rng = np.random.default_rng(5)
    rows = (rng.normal(size=(2, 6)), rng.normal(size=(2, 6)))
    params = params + rng.normal(scale=0.3, size=(2, params.size))
    objective = BatchedObjective(model, model.initial_point())
    idx = np.arange(params.shape[1])
    hessian = objective.hessian(params, rows, idx)
    for k, j in enumerate(idx):
        step = np.zeros(params.shape[1])
        step[j] = 1e-5
        plus = objective.value_grad(params + step, rows)[1]
        minus = objective.value_grad(params - step, rows)[1]
        np.testing.assert_allclose(hessian[:, k], (plus - minus)[:, idx] / 2e-5, atol=1e-5)
