"""optimization module."""

import warnings

from arviz import from_dict
import numpy as np
from scipy.optimize import minimize

from kulprit.projection.pymc_io import _blocks_from_support


def _solve_blocks(blocks, grad=None, shift=0.0):
    """Newton step and log-determinant for a block-diagonal Hessian.

    Parameters
    ----------
    blocks : list of (index, matrices) pairs
        Each ``matrices`` is a stack of symmetric blocks that act on ``grad[index]``.
    grad : array_like, optional
        The gradient corresponding to the blocks. If ``None``, the step is not computed.
    shift : float, optional
        A shift added to the diagonal of each block to ensure positive definiteness.

    Returns
    -------
    step : array_like or None
        The Newton step corresponding to the blocks, or ``None`` if ``grad`` is ``None``.
    logdet : float
        The log-determinant of the block-diagonal Hessian.
    """
    step = None if grad is None else np.empty_like(grad)
    logdet = 0.0
    for idx, mats in blocks:
        mats = mats + shift * np.eye(mats.shape[-1])
        chol = np.linalg.cholesky(mats)
        logdet += 2.0 * float(np.sum(np.log(np.diagonal(chol, axis1=-2, axis2=-1))))
        if grad is not None:
            step[idx] = -np.linalg.solve(mats, grad[idx][..., None])[..., 0]
    return step, logdet


def _blocks_logdet(blocks):
    """Log-determinant of the block Hessian, or ``None`` if not positive definite or finite."""
    try:
        logdet = _solve_blocks(blocks)[1]
    except np.linalg.LinAlgError:
        return None
    return logdet if np.isfinite(logdet) else None


def _newton_inner(objective, full, inner_idx, pred, max_iter=50, decrement_tol=1e-6):
    """Damped Newton minimization of the objective over the inner parameters.

    Parameters
    ----------
    objective : callable
        The objective function to minimize. Should return the value, gradient, and block Hessians.
    full : array_like
        The full parameter vector, including both inner and outer parameters.
    inner_idx : array_like
        Indices of the inner parameters to optimize.
    pred : array_like
        Predictor variables or other fixed inputs to the objective function.
    max_iter : int, optional
        Maximum number of Newton iterations.
    decrement_tol : float, optional
        Tolerance for the Newton decrement to determine convergence.

    Returns
    -------
    z : array_like
        The optimized inner parameters.
    value : float
        The value of the objective function at the optimum.
    logdet : float or None
        The log-determinant of the block Hessian at the optimum, or ``None``
        if not positive definite.
    """

    def make_trial(z):
        trial = full.copy()
        trial[inner_idx] = z
        return trial

    z = full[inner_idx].copy()
    value, grad, blocks = objective.system(make_trial(z), pred)
    for _ in range(max_iter):
        if not (np.isfinite(grad).all() and all(np.isfinite(mats).all() for _, mats in blocks)):
            break
        shift = 0.0
        while True:
            try:
                step, logdet = _solve_blocks(blocks, grad, shift)
                break
            except np.linalg.LinAlgError:
                scale = max(float(np.abs(mats).max()) for _, mats in blocks)
                shift = max(2.0 * shift, 1e-3 * scale, 1e-8)
        slope = float(grad @ step)
        if shift == 0.0 and -0.5 * slope < decrement_tol:
            return z, value, logdet if np.isfinite(logdet) else None
        scale = 1.0
        while True:
            candidate = z + scale * step
            new_value, new_grad, new_blocks = objective.system(make_trial(candidate), pred)
            if np.isfinite(new_value) and new_value <= value + 1e-4 * scale * slope:
                break
            scale *= 0.5
            if scale < 1e-8:
                return z, value, _blocks_logdet(blocks)
        z, value, grad, blocks = candidate, new_value, new_grad, new_blocks
    return z, value, _blocks_logdet(blocks)


def _laplace_value(neg_phi, logdet, n_inner):
    """Laplace-corrected negative marginal log-probability of the inner parameters.

    Parameters
    ----------
    neg_phi : float
        The negative log-probability of the inner parameters at the mode.
    logdet : float or None
        The log-determinant of the inner block of the Hessian at the mode.
    n_inner : int
        The number of inner parameters.

    Returns
    -------
    float
        The Laplace-corrected negative marginal log-probability of the inner parameters.
        If the log-determinant is not finite, returns infinity.
    """
    if logdet is None or not np.isfinite(logdet):
        return np.inf
    return float(neg_phi) + 0.5 * logdet - 0.5 * n_inner * np.log(2.0 * np.pi)


MAX_BATCH_ELEMENTS = 2**22
"""Upper bound on draws x pseudo-observation entries evaluated in one batched call."""


def _evaluate(objective, params, rows):
    """Values, gradients and (possibly updated) parameters for a batch of draws.

    Objectives that profile out inner parameters (``BatchedLaplace``) also return the
    parameters with the inner block at its conditional optimum; they serve as the warm
    start of the next evaluation and as the projected inner draws.

    Parameters
    ----------
    objective : BatchedObjective or BatchedLaplace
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


def _seed_draw(objective, start, rows, active_idx, gtol):
    """Solve a single draw with BFGS; its optimum and curvature seed all other draws.

    Every other draw starts from this optimum and this curvature estimate: the
    pseudo-observations all come from the reference posterior predictive, so their
    projections lie in a small region of parameter space.

    Parameters
    ----------
    objective : BatchedObjective or BatchedLaplace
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
    hess_inv = np.asarray(opt.hess_inv)
    if not (np.all(np.isfinite(hess_inv)) and np.all(np.linalg.eigvalsh(hess_inv) > 0)):
        hess_inv = np.eye(active_idx.size)
    return full, hess_inv


def _batched_bfgs(objective, starts, rows, active_idx, hess_inv, decrement_tol, max_iter=200):
    """BFGS over the active parameters of every draw at once.

    Each draw keeps its own inverse-Hessian approximation and step length; only the draws
    that have not converged are evaluated again. A draw stops when its BFGS decrement
    ``g' H g / 2`` (an estimate of the remaining objective gap) falls below
    ``decrement_tol``, or when its line search stalls.

    Parameters
    ----------
    objective : BatchedObjective or BatchedLaplace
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
            step[reset] = -grad[reset]
            slope[reset] = -np.einsum("si,si->s", grad[reset], grad[reset])
        converged = -0.5 * slope < decrement_tol
        running[idx[converged]] = False
        keep = ~converged
        idx, step, slope, grad = idx[keep], step[keep], slope[keep], grad[keep]
        if idx.size == 0:
            break

        # backtracking line search, per draw; cap the first trial step length so a
        # poor curvature estimate cannot throw a draw far outside the data's support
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
            running[idx[stalled]] = False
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

    return params, values


def _solve_batched(objective, preds, initial_guess, active_idx, tolerance):
    """Project every draw (or cluster) with batched BFGS.

    Draw 0 is solved first and seeds the start and curvature of the others. Draws that
    are not finite at that shared start are restarted, still batched, from the initial
    guess; a warning reports those that still fail.

    Parameters
    ----------
    objective : BatchedObjective or BatchedLaplace
        The batched objective.
    preds : list
        The pseudo-observations, one array or tuple of arrays per draw.
    initial_guess : array_like
        The initial guess for the optimization, with shape ``(d,)``.
    active_idx : array_like
        Indices of the parameters to optimize.
    tolerance : float
        The tolerance for the optimization procedure.

    Returns
    -------
    params : array_like
        The projected parameters, with shape ``(S, d)``.
    values : array_like
        The objective values, with shape ``(S,)``; ``inf`` for failed draws.
    """
    arity = len(preds[0]) if isinstance(preds[0], tuple) else 1
    rows = tuple(
        np.stack([pred[k] if isinstance(pred, tuple) else pred for pred in preds]).astype(
            objective.obs_dtype, copy=False
        )
        for k in range(arity)
    )
    num_draws = rows[0].shape[0]
    row_size = sum(int(np.prod(row.shape[1:])) for row in rows)
    chunk = max(1, MAX_BATCH_ELEMENTS // max(row_size, 1))
    decrement_tol = 1e-4 * tolerance

    start, hess_inv = _seed_draw(
        objective,
        np.asarray(initial_guess, dtype=float),
        tuple(row[:1] for row in rows),
        active_idx,
        gtol=1e-6 * tolerance,
    )
    params = np.empty((num_draws, start.size))
    values = np.empty(num_draws)
    for begin in range(0, num_draws, chunk):
        end = min(begin + chunk, num_draws)
        params[begin:end], values[begin:end] = _batched_bfgs(
            objective,
            np.tile(start, (end - begin, 1)),
            tuple(row[begin:end] for row in rows),
            active_idx,
            hess_inv,
            decrement_tol,
        )

    # draws that could not be evaluated from the shared start are restarted, still
    # batched, from the initial guess
    failed = np.flatnonzero(~np.isfinite(values))
    for begin in range(0, failed.size, chunk):
        idx = failed[begin : begin + chunk]
        params[idx], values[idx] = _batched_bfgs(
            objective,
            np.tile(np.asarray(initial_guess, dtype=float), (idx.size, 1)),
            tuple(row[idx] for row in rows),
            active_idx,
            hess_inv,
            decrement_tol,
        )
    n_failed = int((~np.isfinite(values)).sum())
    if n_failed:
        warnings.warn(
            f"The projection failed for {n_failed} of {num_draws} draws: their objective is "
            "not finite at the starting points. They are excluded from the projected "
            "posterior and from the loss."
        )
    return params, values


class BatchedLaplace:
    """Laplace-profiled projection objective for every draw at once.

    For the outer parameters ``theta`` (the active ones) the objective is

        L(theta) = F(theta, b_hat) + T(theta, b_hat),   T = 0.5 * logdet H_bb - n/2 log(2 pi)

    where ``F`` is the marginal cost of ``BatchedMarginalObjective``, ``b`` the inner
    group-effect parameters, ``b_hat(theta)`` their conditional optimum and ``H_bb``
    its block-diagonal Hessian (one block per group level). ``b_hat`` is found with a
    damped Newton iteration run for all draws at once, warm started from the inner
    values of the given parameters.

    The gradient is exact, by automatic differentiation:

        dL/dtheta = g_theta + t_theta - H_theta_b u,   u = H_bb^-1 (g_b + t_b)

    with ``t = 0.5 * d/dx tr(H_bb^-1 H_bb(x))`` (``H_bb^-1`` held fixed), a
    third-derivative contraction of the probed Hessian columns, and ``H_theta_b u`` a
    Hessian-vector product. The ``g_b`` term accounts for an inner optimum that is not
    fully converged.

    Parameters
    ----------
    objective : BatchedMarginalObjective
    inner_idx : array of int
        Flat indices of the inner parameters.
    groups : list of int arrays
        Blocks of the inner Hessian grouped by size, each ``(n_blocks, k)`` with
        positions into ``inner_idx``.
    directions : array
        ``(R, d)`` probe directions: the ``r``-th parameter of every block in row ``r``.
    """

    def __init__(self, objective, inner_idx, groups, directions, max_iter=50, decrement_tol=1e-8):
        self._objective = objective
        self.obs_dtype = objective.obs_dtype
        self._inner_idx = np.asarray(inner_idx, dtype=int)
        self._groups = [np.asarray(group, dtype=int) for group in groups]
        self._directions = np.asarray(directions, dtype=float)
        self._max_iter = max_iter
        self._decrement_tol = decrement_tol

    MAX_BLOCK_SIZE = 4
    MAX_DENSE = 64

    @classmethod
    def from_structure(cls, objective, inner_idx, start, rows, seed=1234):
        """Detect the block structure of the inner Hessian and build the objective.

        The dense inner Hessian of the first draw at ``start`` is computed from probes along
        every inner coordinate; its connected components are the blocks (one per group
        level). The ``r``-th parameter of every block is probed by direction ``r``, so the
        whole Hessian needs as many probes as the largest block. The recovery is validated
        against the dense Hessian at a perturbed point.

        Parameters
        ----------
        objective : BatchedMarginalObjective
            The batched marginal objective.
        inner_idx : array_like
            Flat indices of the inner parameters.
        start : array_like
            The full parameter vector at which the structure is detected.
        rows : tuple of array_like
            Pseudo-observations of at least one draw, each with a leading draw dimension.
        seed : int, optional
            Seed for the perturbed validation point.

        Returns
        -------
        BatchedLaplace or None
            The objective, probing the blocks when the structure is recovered. Blocks larger
            than ``MAX_BLOCK_SIZE`` (e.g. crossed effects) or a failed validation fall back to
            one dense block if there are at most ``MAX_DENSE`` inner parameters; otherwise
            ``None``.
        """
        inner_idx = np.asarray(inner_idx, dtype=int)
        start = np.asarray(start, dtype=float)
        dim, n_inner = start.size, inner_idx.size
        identity = np.zeros((n_inner, dim))
        identity[np.arange(n_inner), inner_idx] = 1.0
        first = tuple(row[:1] for row in rows)
        dense_groups = [np.arange(n_inner)[None]]

        def dense_hessian(params):
            columns = objective.system(params[None], first, identity)[2][0]
            return columns[:, inner_idx]

        try:
            hessian = dense_hessian(start)
            if not np.all(np.isfinite(hessian)):
                raise np.linalg.LinAlgError
            blocks = _blocks_from_support(hessian)
            max_size = max(len(block) for block in blocks)
            if max_size <= cls.MAX_BLOCK_SIZE and max_size < n_inner:
                directions = np.zeros((max_size, dim))
                for block in blocks:
                    directions[np.arange(len(block)), inner_idx[block]] = 1.0
                by_size = {}
                for block in blocks:
                    by_size.setdefault(len(block), []).append(block)
                groups = [np.array(group) for group in by_size.values()]
                probed = cls(objective, inner_idx, groups, directions)
                point = start + 0.05 * np.random.default_rng(seed).normal(size=dim)
                exact = dense_hessian(point)
                columns = objective.system(point[None], first, directions)[2]
                recovered = np.zeros_like(exact)
                for idx, mats in zip(groups, probed._blocks(columns)):  # pylint: disable=W0212
                    recovered[idx[:, :, None], idx[:, None, :]] = mats[0]
                scale = max(float(np.abs(exact).max()), 1e-300)
                if float(np.abs(recovered - exact).max()) / scale <= 1e-6:
                    return probed
        except (np.linalg.LinAlgError, ValueError):
            pass
        if n_inner > cls.MAX_DENSE:
            return None
        return cls(objective, inner_idx, dense_groups, identity)

    def _blocks(self, columns):
        """Symmetrized inner Hessian blocks ``(S, n_blocks, k, k)`` for each group."""
        inner = columns[:, :, self._inner_idx]
        blocks = []
        for idx in self._groups:
            k = idx.shape[1]
            # element r of a block is probed by direction r: block[a, c] = inner[c, idx[a]]
            mats = inner[:, :k][:, :, idx].transpose(0, 2, 3, 1)
            blocks.append(0.5 * (mats + mats.transpose(0, 1, 3, 2)))
        return blocks

    @staticmethod
    def _eig(blocks):
        """Eigen-decomposition ``(evals, evecs)`` of each stack of blocks."""
        return [np.linalg.eigh(mats) for mats in blocks]

    def _apply_inverse(self, eigs, vec, shift=None):
        """Apply the inverse of the (shifted) block-diagonal inner Hessian, per draw.

        Parameters
        ----------
        eigs : list of (array_like, array_like)
            Eigenvalues and eigenvectors of each group of blocks, from ``_eig``.
        vec : array_like
            Vectors over the inner parameters, with shape ``(S, n_inner)``.
        shift : array_like, optional
            Per-draw diagonal shift, with shape ``(S,)``.

        Returns
        -------
        array_like
            ``(H_bb + shift I)^-1 vec``, with shape ``(S, n_inner)``.
        """
        out = np.empty_like(vec)
        for idx, (evals, evecs) in zip(self._groups, eigs):
            if shift is not None:
                evals = evals + shift[:, None, None]
            part = np.einsum("sbji,sbj->sbi", evecs, vec[:, idx]) / evals
            out[:, idx] = np.einsum("sbij,sbj->sbi", evecs, part)
        return out

    def _min_max_eig(self, eigs):
        """Smallest eigenvalue and largest absolute eigenvalue of the inner Hessian, per draw."""
        lows = np.min([evals.min(axis=(1, 2)) for evals, _ in eigs], axis=0)
        highs = np.max([np.abs(evals).max(axis=(1, 2)) for evals, _ in eigs], axis=0)
        return lows, highs

    def _system(self, params, rows):
        """Values, gradients and Hessian probes along the block directions."""
        return self._objective.system(params, rows, self._directions)

    def _solve_inner(self, params, rows):
        """Damped Newton minimization over the inner parameters of every draw.

        Each draw uses its own Newton steps (shifted where the inner Hessian is not positive
        definite) and Armijo line search, and stops when its Newton decrement falls below
        ``decrement_tol``.

        Parameters
        ----------
        params : array_like
            Parameters with shape ``(S, d)``; the inner block is the warm start.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``.

        Returns
        -------
        params : array_like
            The parameters with the inner block at its conditional optimum.
        values : array_like
            The marginal cost at the optimum, with shape ``(S,)``.
        grads : array_like
            The gradients at the optimum, with shape ``(S, d)``.
        columns : array_like
            The Hessian probes at the optimum, with shape ``(S, R, d)``.
        """
        inner = self._inner_idx
        params = params.copy()
        values, grads, columns = self._system(params, rows)
        running = np.isfinite(values)
        for _ in range(self._max_iter):
            idx = np.flatnonzero(running)
            if idx.size == 0:
                break
            eigs = self._eig(self._blocks(columns[idx]))
            lows, highs = self._min_max_eig(eigs)
            shift = np.where(lows > 0, 0.0, -lows + np.maximum(1e-3 * highs, 1e-8))
            grad = grads[idx][:, inner]
            step = -self._apply_inverse(eigs, grad, shift)
            slope = np.einsum("si,si->s", grad, step)
            converged = (shift == 0) & (-0.5 * slope < self._decrement_tol)
            running[idx[converged]] = False
            keep = ~converged & (slope < 0)
            running[idx[~converged & ~(slope < 0)]] = False
            idx, step, slope = idx[keep], step[keep], slope[keep]

            alpha = np.ones(idx.size)
            pending = np.ones(idx.size, dtype=bool)
            sub_rows = tuple(row[idx] for row in rows)
            while pending.any():
                where = np.flatnonzero(pending)
                trial = params[idx[where]].copy()
                trial[:, inner] += alpha[where, None] * step[where]
                t_values, t_grads, t_columns = self._system(
                    trial, tuple(row[where] for row in sub_rows)
                )
                accept = np.isfinite(t_values) & (
                    t_values <= values[idx[where]] + 1e-4 * alpha[where] * slope[where]
                )
                target = idx[where[accept]]
                params[target] = trial[accept]
                values[target] = t_values[accept]
                grads[target] = t_grads[accept]
                columns[target] = t_columns[accept]
                pending[where[accept]] = False
                alpha[pending] *= 0.5
                stalled = pending & (alpha < 1e-10)
                running[idx[stalled]] = False
                pending &= ~stalled
        return params, values, grads, columns

    def _half_logdet(self, eigs):
        """``0.5 * logdet`` of the inner Hessian per draw, ``inf`` where not positive definite."""
        lows, _ = self._min_max_eig(eigs)
        logdet = np.sum([np.log(np.abs(evals)).sum(axis=(1, 2)) for evals, _ in eigs], axis=0)
        return np.where(lows > 0, 0.5 * logdet, np.inf)

    def value_grad(self, params, rows):
        """Laplace values and their exact gradients for every draw.

        Parameters
        ----------
        params : array_like
            Parameters with shape ``(S, d)``; the inner block is the warm start of the inner
            solve.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``.

        Returns
        -------
        laplace : array_like
            Laplace-corrected objective values with shape ``(S,)``; ``inf`` where the inner
            Hessian is not positive definite or the gradient is not finite.
        grad : array_like
            Gradients with shape ``(S, d)``; the inner entries are zero.
        params : array_like
            The parameters with the inner block at its conditional optimum.
        """
        inner = self._inner_idx
        params, values, grads, columns = self._solve_inner(params, rows)
        eigs = self._eig(self._blocks(columns))
        half_logdet = self._half_logdet(eigs)
        laplace = values + half_logdet - 0.5 * inner.size * np.log(2.0 * np.pi)
        ok = np.isfinite(laplace)
        laplace = np.where(ok, laplace, np.inf)
        out_grad = np.zeros_like(grads)
        sel = np.flatnonzero(ok)
        if sel.size == 0:
            return laplace, out_grad, params

        sub_rows = tuple(row[sel] for row in rows)
        sub_eigs = [(evals[sel], evecs[sel]) for evals, evecs in eigs]
        # weights holding H_bb^-1: weights[r, inner[idx[a]]] = inverse_block[r, a], so
        # that sum(weights * H @ directions.T) = tr(H_bb^-1 H_bb)
        weights = np.zeros((sel.size, *self._directions.shape))
        for idx, (evals, evecs) in zip(self._groups, sub_eigs):
            inverse = np.einsum("sbik,sbk,sbjk->sbij", evecs, 1.0 / evals, evecs)
            for r in range(idx.shape[1]):
                weights[:, r, inner[idx]] = inverse[:, :, r, :]
        half_trace = 0.5 * self._objective.trace_grad(
            params[sel], sub_rows, self._directions, weights
        )
        sub_grads = grads[sel]
        tangent = np.zeros_like(sub_grads)
        tangent[:, inner] = self._apply_inverse(
            sub_eigs, sub_grads[:, inner] + half_trace[:, inner]
        )
        correction = self._objective.hvp(params[sel], sub_rows, tangent)
        out_grad[sel] = sub_grads + half_trace - correction
        out_grad[:, inner] = 0.0
        good = np.isfinite(out_grad).all(axis=1)
        laplace[~good] = np.inf
        out_grad[~good] = 0.0
        return laplace, out_grad, params


def _solve_per_draw_laplace(
    objective, preds, initial_guess, active_idx, inner_idx, tolerance, posterior_array, objectives
):
    """Project draw by draw, with Powell over the outer and Newton over the inner parameters.

    Used for group-specific terms whose inner Hessian has no recoverable block structure
    and too many parameters for a dense block (e.g. crossed effects with many levels),
    where ``BatchedLaplace`` is not available.

    Parameters
    ----------
    objective : ProbedMarginalObjective
        The inner-parameter system for the Newton solve.
    preds : list
        The pseudo-observations, one array or tuple of arrays per draw.
    initial_guess : array_like
        The initial guess for the optimization, with shape ``(d,)``.
    active_idx : array_like
        Indices of the outer parameters, optimized with Powell.
    inner_idx : array_like
        Indices of the inner parameters, profiled out with the Laplace correction.
    tolerance : float
        The tolerance for the optimization procedure.
    posterior_array : array_like
        Output: the projected parameters, with shape ``(S, d)``, filled in place.
    objectives : array_like
        Output: the Laplace values, with shape ``(S,)``, filled in place.
    """
    inner_state = initial_guess[inner_idx].copy()

    def profile(active_params, pred):
        """Laplace value of the inner-profiled objective, updating the inner warm start."""
        full = initial_guess.copy()
        full[inner_idx] = inner_state
        full[active_idx] = active_params
        b_hat, value, logdet = _newton_inner(objective, full, inner_idx, pred)
        inner_state[:] = b_hat
        full[inner_idx] = b_hat
        return full, _laplace_value(value, logdet, inner_idx.size)

    guess = initial_guess[active_idx].copy()
    direc = None
    for idx, pred in enumerate(preds):
        opt = minimize(
            lambda active_params, pred=pred: profile(active_params, pred)[1],
            x0=guess,
            method="powell",
            tol=tolerance / 1000 if idx == 0 else tolerance,
            options={"direc": direc},
        )
        direc = opt.direc
        posterior_array[idx], objectives[idx] = profile(opt.x, pred)
        guess = opt.x


def solve(
    objective,
    preds,
    initial_guess,
    var_info,
    weights,
    tolerance,
    active_idx=None,
    inner_idx=None,
):
    """The primary projection method in the procedure.

    Parameters:
    ----------
    objective: BatchedObjective, BatchedLaplace or ProbedMarginalObjective
        The objective function to be minimized. An objective that provides
        ``value_grad`` (``BatchedObjective``, or ``BatchedLaplace`` for group-specific
        terms) is optimized for all draws at once with batched BFGS. A
        ``ProbedMarginalObjective`` (with ``inner_idx``) is optimized draw by draw.
    preds: array
        The predictions of the reference model
    initial_guess: array
        The initial guess for the optimization
    var_info: dict
        The dictionary containing the size and transformation of the variables
    weights: array or None
        The weights for the clustered predictions, if None, the loss is computed as the mean
        of the objectives, i.e the weights are assumed to be the same for all predictions.
    tolerance: float
        The tolerance for the optimization procedure.
    active_idx: array of int or None
        Flat indices of the parameters that are allowed to be optimized. Excluded
        parameters are kept at their initial values. If None, all parameters are active.
    inner_idx: array of int or None
        Flat indices of the group-effect parameters profiled out with the Laplace
        correction; disjoint from ``active_idx``. If None or empty, the objective is
        optimized directly.

    Returns:
    -------
        new_idata: arviz.InferenceData
        loss: float
    """
    num_samples = len(preds)
    full_dim = len(initial_guess)
    posterior_array = np.zeros((num_samples, full_dim))
    objectives = np.zeros(num_samples)

    if active_idx is None:
        active_idx = np.arange(full_dim)
    else:
        active_idx = np.asarray(active_idx, dtype=int)

    if active_idx.size == 0:
        raise ValueError(
            "No active parameters were selected for optimization. "
            "Check term-to-variable mapping and base terms."
        )

    if inner_idx is None:
        inner_idx = np.array([], dtype=int)
    else:
        inner_idx = np.asarray(inner_idx, dtype=int)

    if hasattr(objective, "value_grad"):
        posterior_array, objectives = _solve_batched(
            objective, preds, initial_guess, active_idx, tolerance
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
            num_samples = int(keep.sum())
            if np.ndim(weights) > 0:
                weights = np.asarray(weights)[keep]
                weights = weights / weights.sum()
    elif inner_idx.size > 0:
        _solve_per_draw_laplace(
            objective,
            preds,
            initial_guess,
            active_idx,
            inner_idx,
            tolerance,
            posterior_array,
            objectives,
        )
    else:
        raise TypeError(
            "The objective must provide ``value_grad`` (see ``BatchedObjective``), or be a "
            "``ProbedMarginalObjective`` used with ``inner_idx``."
        )

    if weights is None:
        posterior_dict = {}
        size = 0
        for key, values in var_info.items():
            shape, new_size, transformation, _ = values
            posterior_dict[key] = posterior_array[:, size : size + new_size].reshape(
                1, num_samples, *shape
            )
            if transformation is not None:
                posterior_dict[key] = transformation(posterior_dict[key])
            size += new_size

        new_idata = from_dict({"posterior": posterior_dict})
        loss = np.mean(objectives) * 0.5
    else:
        new_idata = None
        loss = np.sum(np.array(objectives) * weights)
    return new_idata, loss
