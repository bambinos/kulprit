"""optimization module."""

import warnings

from arviz import from_dict
import numpy as np
from scipy.optimize import minimize

from kulprit.projection.pymc_io import MAX_ELEMENTS


def _evaluate(objective, params, rows):
    """Values, gradients and parameters; ``LaplaceObjective`` updates the inner block.

    Parameters
    ----------
    objective : BatchedObjective or LaplaceObjective
        The batched objective.
    params : array_like
        Parameters with shape ``(S, d)``.
    rows : tuple of array_like
        Pseudo-observations, each with a leading draw dimension of size ``S``.

    Returns
    -------
    value : array_like
        Objective values with shape ``(S,)``.
    grad : array_like
        Gradients with shape ``(S, d)``.
    params : array_like
        The parameters, updated by the objective if it profiles inner parameters.
    """
    out = objective.value_grad(params, rows)
    if len(out) == 3:
        return out
    return out[0], out[1], params


class _ScaledObjective:
    """An objective over ``params / scale``, so that the optimizer sees comparable units."""

    def __init__(self, objective, scale):
        self.obs_dtype = objective.obs_dtype
        self._objective = objective
        self._scale = scale

    def value_grad(self, params, rows):
        value, grad, params = _evaluate(self._objective, params * self._scale, rows)
        return value, grad * self._scale, params / self._scale


def _seed_draw(objective, start, rows, active_idx, gtol):
    """Solve one draw with BFGS; its optimum and curvature seed the other draws.

    Parameters
    ----------
    objective : BatchedObjective or LaplaceObjective
        The batched objective.
    start : array_like
        The full starting parameter vector, with shape ``(d,)``.
    rows : tuple of array_like
        Pseudo-observations of the draw, each with a leading dimension of size 1.
    active_idx : array_like
        Indices of the parameters to optimize.
    gtol : float
        Gradient-norm tolerance of the BFGS solve.

    Returns
    -------
    full : array_like
        The full parameter vector at the optimum.
    hess_inv : array_like
        The BFGS inverse-Hessian approximation over the active parameters, or the
        identity if it is not finite and positive definite.
    """
    state = start.copy()

    def fun(z):
        params = state.copy()
        params[active_idx] = z
        value, grad, updated = _evaluate(objective, params[None], rows)
        if not np.isfinite(value[0]):
            return np.inf, np.zeros_like(z)
        state[:] = updated[0]
        return value[0], grad[0, active_idx]

    opt = minimize(fun, start[active_idx], jac=True, method="BFGS", options={"gtol": gtol})
    full = state.copy()
    full[active_idx] = opt.x
    _, _, updated = _evaluate(objective, full[None], rows)
    full = updated[0]
    eye = np.eye(active_idx.size)
    hess_inv = np.asarray(opt.hess_inv)
    if not np.all(np.isfinite(hess_inv)):
        return full, eye
    eigvals, eigvecs = np.linalg.eigh(hess_inv)
    if eigvals[0] <= 0:
        return full, eye
    # a separable draw has nearly flat directions that would dominate the steps of the others
    return full, (eigvecs * np.minimum(eigvals, 1.0)) @ eigvecs.T


def _batched_bfgs(objective, starts, rows, active_idx, hess_inv, decrement_tol, max_iter=200):
    """Per-draw BFGS, vectorized over draws.

    A draw stops when its decrement ``g' H g / 2`` falls below ``decrement_tol`` or its
    line search stalls along the gradient. If it stalls along another direction, the
    inverse-Hessian approximation is reset.

    Parameters
    ----------
    objective : BatchedObjective or LaplaceObjective
        The batched objective.
    starts : array_like
        Starting parameters with shape ``(S, d)``.
    rows : tuple of array_like
        Pseudo-observations, each with a leading draw dimension of size ``S``.
    active_idx : array_like
        Indices of the parameters to optimize.
    hess_inv : array_like
        Initial inverse-Hessian approximation over the active parameters, shared by all
        draws.
    decrement_tol : float
        Convergence tolerance on the BFGS decrement.
    max_iter : int, optional
        Maximum number of BFGS iterations.

    Returns
    -------
    params : array_like
        The optimized parameters, with shape ``(S, d)``.
    values : array_like
        The objective values at the optimum, with shape ``(S,)``.
    """
    num_draws, n_active = starts.shape[0], active_idx.size
    values, grads, params = _evaluate(objective, starts.copy(), rows)
    params = params.copy()
    grads = grads[:, active_idx]
    hess_inv = np.broadcast_to(hess_inv, (num_draws, n_active, n_active)).copy()
    running = np.isfinite(values)
    eye = np.eye(n_active)
    was_reset = np.zeros(num_draws, dtype=bool)

    for _ in range(max_iter):
        idx = np.flatnonzero(running)
        if idx.size == 0:
            break
        grad = grads[idx]
        step = -np.einsum("sij,sj->si", hess_inv[idx], grad)
        slope = np.einsum("si,si->s", grad, step)
        # restart from steepest descent where the approximation lost positive definiteness
        reset = ~(slope < 0)
        if reset.any():
            hess_inv[idx[reset]] = eye
            was_reset[idx[reset]] = True
            step[reset] = -grad[reset]
            slope[reset] = -np.einsum("si,si->s", grad[reset], grad[reset])
        converged = -0.5 * slope < decrement_tol
        running[idx[converged]] = False
        keep = ~converged
        idx, step, slope, grad = idx[keep], step[keep], slope[keep], grad[keep]
        if idx.size == 0:
            break

        # backtracking line search; the first step is capped to keep draws near the data
        alpha = np.minimum(1.0, 2.0 / np.maximum(np.linalg.norm(step, axis=1), 1e-300))
        pending = np.ones(idx.size, dtype=bool)
        new_params = params[idx].copy()
        new_values = np.full(idx.size, np.inf)
        new_grads = np.zeros_like(grad)
        sub_rows = tuple(row[idx] for row in rows)
        while pending.any():
            trial = params[idx[pending]].copy()
            trial[:, active_idx] += alpha[pending, None] * step[pending]
            trial_values, trial_grads, trial = _evaluate(
                objective, trial, tuple(row[pending] for row in sub_rows)
            )
            accept = trial_values <= values[idx[pending]] + 1e-4 * alpha[pending] * slope[pending]
            accept &= np.isfinite(trial_values) & np.isfinite(trial_grads).all(axis=1)
            where = np.flatnonzero(pending)
            accepted = where[accept]
            new_params[accepted] = trial[accept]
            new_values[accepted] = trial_values[accept]
            new_grads[accepted] = trial_grads[accept][:, active_idx]
            pending[accepted] = False
            alpha[pending] *= 0.5
            stalled = pending & (alpha < 1e-10)
            running[idx[stalled & was_reset[idx]]] = False
            hess_inv[idx[stalled]] = eye
            was_reset[idx[stalled]] = True
            pending &= ~stalled

        moved = np.isfinite(new_values)
        idx, step, alpha, grad = idx[moved], step[moved], alpha[moved], grad[moved]
        new_params, new_values, new_grads = new_params[moved], new_values[moved], new_grads[moved]

        # BFGS update of the inverse Hessian, skipped where the curvature condition fails
        s_vec = alpha[:, None] * step
        y_vec = new_grads - grad
        s_dot_y = np.einsum("si,si->s", s_vec, y_vec)
        update = s_dot_y > 1e-12 * np.linalg.norm(s_vec, axis=1) * np.linalg.norm(y_vec, axis=1)
        rho = np.where(update, 1.0 / np.where(update, s_dot_y, 1.0), 0.0)
        left = eye - rho[:, None, None] * s_vec[:, :, None] * y_vec[:, None, :]
        updated = left @ hess_inv[idx] @ left.transpose(0, 2, 1)
        updated += rho[:, None, None] * s_vec[:, :, None] * s_vec[:, None, :]
        hess_inv[idx] = np.where(update[:, None, None], updated, hess_inv[idx])

        params[idx] = new_params
        values[idx] = new_values
        grads[idx] = new_grads
        was_reset[idx] = False

    return params, values


def stack_rows(objective, preds):
    """Stack the posterior predictive draws into arrays with a leading draw dimension.

    Parameters
    ----------
    objective : BatchedObjective or LaplaceObjective
        The batched objective, which sets the dtype.
    preds : list
        The draws, one array or tuple of arrays per draw.

    Returns
    -------
    tuple of array_like
        One array per element of a draw.
    """
    arity = len(preds[0]) if isinstance(preds[0], tuple) else 1
    return tuple(
        np.stack([pred[k] if isinstance(pred, tuple) else pred for pred in preds]).astype(
            objective.obs_dtype, copy=False
        )
        for k in range(arity)
    )


def _solve_batched(objective, preds, initial_guess, active_idx, tolerance, scale=1.0, seeds=None):
    """Project every draw with batched BFGS, seeded by draw 0.

    Each draw starts from the solution of draw 0 or from ``initial_guess``, whichever is
    better: that solution can be a bad start if draw 0 is separable.

    Parameters
    ----------
    objective : BatchedObjective or LaplaceObjective
        The batched objective.
    preds : list
        The pseudo-observations, one array or tuple of arrays per draw.
    initial_guess : array_like
        The initial guess for the optimization, with shape ``(d,)``.
    active_idx : array_like
        Indices of the parameters to optimize.
    tolerance : float
        The tolerance for the optimization procedure.
    scale : array_like, optional
        Typical size of every parameter; the optimization is over ``params / scale``.
    seeds : dict, optional
        Solutions of earlier calls by ``active_idx`` and number of draws: the seed is used
        instead of solving draw 0, and each draw starts from its earlier solution. Updated.

    Returns
    -------
    params : array_like
        The projected parameters, with shape ``(S, d)``.
    values : array_like
        The objective values, with shape ``(S,)``; ``inf`` for failed draws.
    """
    objective = _ScaledObjective(objective, scale)
    initial_guess = np.asarray(initial_guess, dtype=float) / scale
    rows = stack_rows(objective, preds)
    num_draws = rows[0].shape[0]
    row_size = sum(int(np.prod(row.shape[1:])) for row in rows)
    chunk = max(1, MAX_ELEMENTS // max(row_size, 1))
    decrement_tol = 1e-4 * tolerance

    key = (tuple(active_idx), num_draws)
    if seeds is not None and key in seeds:
        start, hess_inv, earlier = seeds[key]
    else:
        start, hess_inv = _seed_draw(
            objective,
            initial_guess,
            tuple(row[:1] for row in rows),
            active_idx,
            gtol=1e-6 * tolerance,
        )
        earlier = np.tile(start, (num_draws, 1))
    params = np.empty((num_draws, start.size))
    values = np.empty(num_draws)
    for begin in range(0, num_draws, chunk):
        end = min(begin + chunk, num_draws)
        sub_rows = tuple(row[begin:end] for row in rows)
        starts = earlier[begin:end].copy()
        guesses = np.tile(initial_guess, (end - begin, 1))
        worse = _evaluate(objective, starts, sub_rows)[0] > (
            _evaluate(objective, guesses, sub_rows)[0]
        )
        starts[worse] = guesses[worse]
        params[begin:end], values[begin:end] = _batched_bfgs(
            objective,
            starts,
            sub_rows,
            active_idx,
            hess_inv,
            decrement_tol,
        )

    # restart draws that are not finite at the seed
    failed = np.flatnonzero(~np.isfinite(values))
    for begin in range(0, failed.size, chunk):
        idx = failed[begin : begin + chunk]
        params[idx], values[idx] = _batched_bfgs(
            objective,
            np.tile(initial_guess, (idx.size, 1)),
            tuple(row[idx] for row in rows),
            active_idx,
            hess_inv,
            decrement_tol,
        )
    if seeds is not None:
        seeds[key] = start, hess_inv, params.copy()
    n_failed = int((~np.isfinite(values)).sum())
    if n_failed:
        warnings.warn(
            f"The projection failed for {n_failed} of {num_draws} draws: their objective is "
            "not finite at the starting points. They are excluded from the projected "
            "posterior and from the loss."
        )
    return params * scale, values


def solve(
    objective,
    preds,
    initial_guess,
    var_info,
    weights,
    tolerance,
    active_idx=None,
    scale=1.0,
    seeds=None,
):
    """Project the reference posterior predictive draws onto a submodel.

    Draws whose projection fails are dropped, with a warning.

    Parameters
    ----------
    objective : BatchedObjective or LaplaceObjective
        The batched objective: ``BatchedObjective`` for submodels without group-specific
        terms, ``LaplaceObjective`` (group effects profiled out) otherwise.
    preds : list
        The pseudo-observations, one array or tuple of arrays per draw.
    initial_guess : array_like
        The initial guess for the optimization, with shape ``(d,)``.
    var_info : dict
        Variable names to ``(shape, size, transformation, inverse)``, from
        ``get_model_information``.
    weights : array_like or None
        The weights of the cluster representatives. If ``None``, the draws are equally
        weighted and the projected posterior is returned.
    tolerance : float
        The tolerance for the optimization procedure.
    active_idx : array_like, optional
        Flat indices of the parameters to optimize; the others keep their initial values
        (inner parameters of ``LaplaceObjective`` are updated by the objective itself). If
        ``None``, all parameters are optimized.
    scale : array_like, optional
        Typical size of every parameter, with shape ``(d,)``. Without it, predictors with very
        different units can stop the optimization far from the optimum.
    seeds : dict, optional
        Seed solutions by ``active_idx``, to skip solving draw 0 of a repeated projection.

    Returns
    -------
    new_idata : arviz.InferenceData or None
        The projected posterior, or ``None`` when ``weights`` are given.
    loss : float
        Half the mean objective over draws, or its weighted sum when ``weights`` are given.
    kept : array_like
        Boolean mask over draws, ``False`` where the projection failed.
    """
    if active_idx is None:
        active_idx = np.arange(len(initial_guess))
    else:
        active_idx = np.asarray(active_idx, dtype=int)

    if active_idx.size == 0:
        raise ValueError(
            "No active parameters were selected for optimization. "
            "Check term-to-variable mapping and base terms."
        )

    posterior_array, objectives = _solve_batched(
        objective, preds, initial_guess, active_idx, tolerance, scale, seeds
    )
    # drop the draws whose projection failed (``_solve_batched`` warns about them)
    keep = np.isfinite(objectives)
    if not keep.any():
        raise RuntimeError(
            "The projection failed for every draw: the objective is not finite at the "
            "starting points."
        )
    if not keep.all():
        posterior_array, objectives = posterior_array[keep], objectives[keep]
        if np.ndim(weights) > 0:
            weights = np.asarray(weights)[keep]
            weights = weights / weights.sum()
    num_samples = len(objectives)

    if weights is None:
        posterior_dict = {}
        size = 0
        # Follow model.value_vars order so each transform can read its parents
        # from the draws already reconstructed on the original scale.
        for key, values in var_info.items():
            shape, new_size, transformation, _ = values
            posterior_dict[key] = posterior_array[:, size : size + new_size].reshape(
                1, num_samples, *shape
            )
            if transformation is not None:
                posterior_dict[key] = transformation(posterior_dict[key], posterior_dict)
            size += new_size

        new_idata = from_dict({"posterior": posterior_dict})
        loss = np.mean(objectives) * 0.5
    else:
        new_idata = None
        loss = np.sum(np.array(objectives) * weights)
    return new_idata, loss, keep
