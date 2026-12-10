"""Functions to interact with PyMC models"""

import warnings
import numpy as np
import pytensor
import pytensor.tensor as pt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from pymc import do
from pymc.backends.arviz import apply_function_over_dataset, coords_and_dims_for_inferencedata
from pymc.logprob.utils import ParameterValueError
from pymc.model.transform.conditioning import remove_value_transforms
from pymc.util import is_transformed_name, get_untransformed_name
from pymc.pytensorf import join_nonshared_inputs, compile as compile_pymc_fn
from pytensor import function, shared
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.tensor import tensor
from pytensor.graph import ancestors
from pytensor.graph.replace import vectorize_graph


class BatchedObjective:
    """Negative log-likelihood of pseudo-observations, vectorized over them.

    Here a "draw" is one posterior predictive draw used as pseudo-observation (or one
    cluster representative during search), together with its own parameter vector:
    the projection of that draw, i.e. one draw of the projected posterior.

    The model log-likelihood graph is given a leading draw dimension with
    ``vectorize_graph``, so a single compiled call returns the value and gradient for
    every draw. Draws do not share parameters, so the gradient of the summed objective
    is exactly the per-draw gradient. A pseudo-observation is one array or a tuple of
    arrays whose log-likelihoods are summed; the arrays are evaluated as extra draws
    sharing the same parameters, so one compiled function serves every arity.

    Parameters are optimized on the unconstrained scale, so they are always valid in
    exact arithmetic; but a trial point can under- or overflow when transformed back
    (e.g. ``exp(log_sigma) == 0``), which fails PyMC's parameter checks. Such a point
    gets an infinite value for that draw only, instead of raising for the whole batch,
    so the line search backtracks for that draw alone.

    Parameters
    ----------
    model : pymc.Model
        The (switched) reference model.
    initial_point : dict
        The model's initial point.
    """

    def __init__(self, model, initial_point):
        obs_rvs = model.observed_RVs[0]
        new_y_value = obs_rvs.type()
        original_value = model.rvs_to_values.get(obs_rvs)
        model.rvs_to_values[obs_rvs] = new_y_value
        try:
            [logp], raveled_inp = join_nonshared_inputs(
                point=initial_point, outputs=[model.datalogp], inputs=model.value_vars
            )
        finally:
            if original_value is None:
                del model.rvs_to_values[obs_rvs]
            else:
                model.rvs_to_values[obs_rvs] = original_value

        self.obs_dtype = obs_rvs.type.dtype
        batch_params = pt.matrix("batch_params", dtype=raveled_inp.type.dtype)
        batch_rows = pt.tensor(dtype=self.obs_dtype, shape=(None, *new_y_value.type.shape))
        batch_cost = vectorize_graph(-logp, {raveled_inp: batch_params, new_y_value: batch_rows})
        batch_grad = pytensor.grad(batch_cost.sum(), batch_params)
        self._function = _compile([batch_params, batch_rows], [batch_cost, batch_grad])

    def _evaluate(self, params, rows):
        """Evaluate the compiled function, isolating draws that raise a parameter check."""
        try:
            value, grad = self._function(params, rows)
        except ParameterValueError:
            if len(params) == 1:
                return np.array([np.inf]), np.zeros_like(params)
            # isolate the offending draws
            outs = [self._evaluate(params[s : s + 1], rows[s : s + 1]) for s in range(len(params))]
            value = np.concatenate([out[0] for out in outs])
            grad = np.concatenate([out[1] for out in outs])
        return value, grad

    def value_grad(self, params, rows):
        """Values and gradients of the objective for a batch of draws.

        Parameters
        ----------
        params : array_like
            Parameters, one row per draw, with shape ``(S, d)``.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``. The
            log-likelihoods of the arrays of a draw are summed.

        Returns
        -------
        value : array_like
            Objective values with shape ``(S,)``; ``inf`` where not finite.
        grad : array_like
            Gradients with shape ``(S, d)``.
        """
        n_rows, num_draws = len(rows), len(params)
        stacked = np.array(np.concatenate([params] * n_rows), dtype=float, order="C")
        stacked_rows = np.array(np.concatenate(rows), dtype=self.obs_dtype, order="C")
        value, grad = self._evaluate(stacked, stacked_rows)
        value = value.reshape(n_rows, num_draws).sum(axis=0)
        grad = grad.reshape(n_rows, num_draws, -1).sum(axis=0)
        value = np.where(np.isnan(value), np.inf, value)
        return value, grad


MAX_ELEMENTS = 2**22
"""Upper bound on the entries of any array evaluated in one batched call."""


def _compile(inputs, outputs):
    """Compile a batched function; failed parameter checks become ``-inf``, not errors."""
    compiled = compile_pymc_fn(inputs, outputs, on_unused_input="ignore")
    compiled.trust_input = True
    return compiled


def _blocks_from_support(mat, rel_eps=1e-10):
    """Index arrays of the connected components of a Hessian support pattern."""
    threshold = rel_eps * max(float(np.abs(mat).max()), 1e-300)
    _, labels = connected_components(csr_matrix(np.abs(mat) > threshold), directed=False)
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.cumsum(np.bincount(labels))[:-1])


def _marginal_cost_graph(model, initial_point, term_partition, switches):
    """Symbolic projection cost for a model with group-specific terms.

    The cost is the negative of ``log p(pseudo | theta) + w * sum_g log p(coef_g |
    sigma_g)``. Group-effect priors are gated by the term switches, so switched-off
    terms contribute nothing; ``w`` (the prior weight) lets several pseudo-observation
    rows count the prior once.

    Parameters
    ----------
    model : pymc.Model
        The switched reference model.
    initial_point : dict
        The model's initial point.
    term_partition : dict
        Term names to ``(coefficient_vars, sigma_vars)``, from ``get_term_partition``.
    switches : dict
        Term names to their shared switch variables.

    Returns
    -------
    cost : TensorVariable
        The scalar projection cost.
    raveled_inp : TensorVariable
        The raveled parameter vector the cost depends on.
    y_value : TensorVariable
        The pseudo-observation input.
    prior_weight : TensorVariable
        The scalar weight of the group-effect prior; unused without group-effect priors.
    """
    obs_rvs = model.observed_RVs[0]
    new_y_value = obs_rvs.type()
    original_value = model.rvs_to_values.get(obs_rvs)
    model.rvs_to_values[obs_rvs] = new_y_value

    try:
        # sum the priors of the group-effect coefficient/offset RVs, gated per term
        free_rvs = {rv.name: rv for rv in model.free_RVs}
        prior_lp = None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Intervention expression references")
            for term_name in term_partition:
                if "|" not in term_name:
                    continue
                coefficient_names = sorted(term_partition[term_name][0])
                if not coefficient_names:
                    continue
                term_lp = model.logp(
                    vars=[free_rvs[name] for name in coefficient_names], jacobian=True, sum=True
                )
                term_lp = term_lp * switches[term_name]
                prior_lp = term_lp if prior_lp is None else prior_lp + term_lp

        outputs = [model.datalogp]
        if prior_lp is not None:
            outputs.append(prior_lp)
        joined, raveled_inp = join_nonshared_inputs(
            point=initial_point, outputs=outputs, inputs=model.value_vars
        )
    finally:
        if original_value is None:
            del model.rvs_to_values[obs_rvs]
        else:
            model.rvs_to_values[obs_rvs] = original_value

    prior_weight = pt.scalar("prior_weight", dtype="float64")
    cost = -joined[0]
    if prior_lp is not None:
        cost = cost - prior_weight * joined[1]
    return cost, raveled_inp, new_y_value, prior_weight


class BatchedMarginalObjective:
    """Marginal projection cost and its derivatives, vectorized over draws.

    As in ``BatchedObjective``, a "draw" is one posterior predictive draw (or cluster
    representative) used as pseudo-observation, with its own parameter vector. The cost
    of a draw is the negative log-likelihood of its pseudo-observations plus the
    negative log-prior of the group-effect coefficients of the active terms (see
    ``_marginal_cost_graph``): the rows of a draw share its parameters and their
    contributions are summed, with the group-effect prior counted once.

    Only the cost is vectorized; the derivatives are taken on the batched graph, which is
    exact because draws share no parameters, and much cheaper to build than vectorizing
    the derivative graphs. Every (direction, row, draw) combination is one row of a
    batched call, and draws are processed in chunks so that no batched array exceeds
    ``MAX_ELEMENTS`` entries.

    Parameters
    ----------
    model : pymc.Model
        The switched reference model.
    initial_point : dict
        The model's initial point.
    term_partition : dict
        Term names to ``(coefficient_vars, sigma_vars)``, from ``get_term_partition``.
    switches : dict
        Term names to their shared switch variables.
    """

    def __init__(self, model, initial_point, term_partition, switches):
        cost, x, y_value, prior_weight = _marginal_cost_graph(
            model, initial_point, term_partition, switches
        )
        self.obs_dtype = y_value.type.dtype
        batch_x = pt.matrix("batch_params", dtype=x.type.dtype)
        batch_y = pt.tensor(dtype=self.obs_dtype, shape=(None, *y_value.type.shape))
        batch_w = pt.vector("batch_prior_weight", dtype="float64")
        batch_t = pt.matrix("batch_tangent", dtype=x.type.dtype)
        batch_c = pt.matrix("batch_contraction", dtype=x.type.dtype)
        batch_cost = vectorize_graph(cost, {x: batch_x, y_value: batch_y, prior_weight: batch_w})
        batch_grad = pytensor.grad(batch_cost.sum(), batch_x, disconnected_inputs="ignore")
        batch_hv = pytensor.gradient.pushforward(
            batch_grad, batch_x, tangents=batch_t, disconnected_outputs="ignore"
        )
        if isinstance(batch_hv, (list, tuple)):
            batch_hv = batch_hv[0]
        batch_third = pytensor.grad(
            (batch_c * batch_hv).sum(), batch_x, disconnected_inputs="ignore"
        )
        inputs = [batch_x, batch_y, batch_w, batch_t]
        self._system = _compile(inputs, [batch_cost, batch_grad, batch_hv])
        self._third = _compile([*inputs, batch_c], batch_third)

    def _batched(self, function_, params, rows, tangents, contraction=None):
        """Evaluate a compiled function with per-draw tangents.

        Parameters
        ----------
        function_ : callable
            The compiled batched function.
        params : array_like
            Parameters with shape ``(S, d)``.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``.
        tangents : array_like
            Tangent directions with shape ``(S, R, d)``.
        contraction : array_like, optional
            Contraction weights with shape ``(S, R, d)``, for the third-derivative function.

        Returns
        -------
        list of array_like
            The outputs of ``function_``, each reshaped to ``(R, n_rows, S, ...)``.
        """
        n_dirs, n_rows, num_draws = tangents.shape[1], len(rows), len(params)
        dim = params.shape[1]

        def per_row(per_draw):
            # always a fresh C-contiguous, writeable array: numba compiles one kernel per
            # array layout, and the derivative kernels are expensive to compile
            return np.array(
                np.broadcast_to(
                    per_draw.transpose(1, 0, 2)[:, None], (n_dirs, n_rows, num_draws, dim)
                ).reshape(-1, dim),
                dtype=float,
                order="C",
            )

        stacked = np.array(np.tile(params, (n_dirs * n_rows, 1)), dtype=float, order="C")
        stacked_rows = np.array(
            np.tile(np.concatenate(rows), (n_dirs,) + (1,) * (rows[0].ndim - 1)),
            dtype=self.obs_dtype,
            order="C",
        )
        prior_weight = np.zeros((n_dirs, n_rows, num_draws))
        prior_weight[:, 0] = 1.0
        args = [stacked, stacked_rows, prior_weight.ravel(), per_row(tangents)]
        if contraction is not None:
            args.append(per_row(contraction))
        outs = function_(*args)
        outs = outs if isinstance(outs, (list, tuple)) else [outs]
        return [out.reshape(n_dirs, n_rows, num_draws, *out.shape[1:]) for out in outs]

    def _chunked(self, method, params, rows, *per_draw):
        """Apply a method over chunks of draws that respect ``MAX_ELEMENTS``.

        Parameters
        ----------
        method : callable
            Takes ``params``, ``rows`` and the per-draw arrays of a chunk.
        params : array_like
            Parameters with shape ``(S, d)``.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``.
        *per_draw : array_like
            Further arrays with a leading draw dimension; the first one sets the number of
            directions per draw when it is three-dimensional.

        Returns
        -------
        array_like or tuple of array_like
            The outputs of ``method``, concatenated over chunks.
        """
        n_dirs = per_draw[0].shape[1] if per_draw[0].ndim == 3 else 1
        width = max(int(np.prod(rows[0].shape[1:])), params.shape[1])
        chunk = max(1, MAX_ELEMENTS // (n_dirs * len(rows) * width))
        outs = [
            method(
                params[begin : begin + chunk],
                tuple(row[begin : begin + chunk] for row in rows),
                *(arr[begin : begin + chunk] for arr in per_draw),
            )
            for begin in range(0, len(params), chunk)
        ]
        if isinstance(outs[0], tuple):
            return tuple(np.concatenate([out[k] for out in outs]) for k in range(len(outs[0])))
        return np.concatenate(outs)

    def system(self, params, rows, directions):
        """Values, gradients and Hessian-direction products for every draw.

        Parameters
        ----------
        params : array_like
            Parameters with shape ``(S, d)``.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``.
        directions : array_like
            Probe directions with shape ``(R, d)``, shared by all draws.

        Returns
        -------
        value : array_like
            Cost values with shape ``(S,)``; ``inf`` where not finite.
        grad : array_like
            Gradients with shape ``(S, d)``.
        columns : array_like
            Hessian-direction products ``H @ directions.T`` with shape ``(S, R, d)``.
        """
        tangents = np.broadcast_to(directions, (len(params), *directions.shape))
        return self._chunked(self._system_chunk, params, rows, tangents)

    def _system_chunk(self, params, rows, tangents):
        """``system`` for one chunk of draws, with per-draw tangents."""
        num_draws = len(params)
        try:
            value, grad, columns = self._batched(self._system, params, rows, tangents)
        except ParameterValueError:
            return (
                np.full(num_draws, np.inf),
                np.zeros_like(params),
                np.zeros((num_draws, tangents.shape[1], params.shape[1])),
            )
        value = value[0].sum(axis=0)
        grad = grad[0].sum(axis=0)
        columns = columns.sum(axis=1).transpose(1, 0, 2)
        return np.where(np.isnan(value), np.inf, value), grad, columns

    def trace_grad(self, params, rows, directions, weights):
        """Third-derivative contraction of the Hessian-direction products.

        Computes, by reverse-over-forward differentiation, the gradient with respect to the
        parameters of ``sum(weights * H(x) @ directions.T)``, with ``weights`` held fixed.

        Parameters
        ----------
        params : array_like
            Parameters with shape ``(S, d)``.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``.
        directions : array_like
            Probe directions with shape ``(R, d)``, shared by all draws.
        weights : array_like
            Contraction weights with shape ``(S, R, d)``.

        Returns
        -------
        array_like
            The gradients, with shape ``(S, d)``.
        """
        tangents = np.broadcast_to(directions, (len(params), *directions.shape))
        return self._chunked(self._trace_chunk, params, rows, tangents, weights)

    def _trace_chunk(self, params, rows, tangents, weights):
        """``trace_grad`` for one chunk of draws."""
        (third,) = self._batched(self._third, params, rows, tangents, weights)
        return third.sum(axis=(0, 1))

    def hvp(self, params, rows, vectors):
        """Hessian-vector products for per-draw vectors.

        Parameters
        ----------
        params : array_like
            Parameters with shape ``(S, d)``.
        rows : tuple of array_like
            Pseudo-observations, each with a leading draw dimension of size ``S``.
        vectors : array_like
            One vector per draw, with shape ``(S, d)``.

        Returns
        -------
        array_like
            The products ``H @ v``, with shape ``(S, d)``.
        """
        return self._chunked(self._hvp_chunk, params, rows, vectors[:, None])

    def _hvp_chunk(self, params, rows, tangents):
        """``hvp`` for one chunk of draws."""
        columns = self._batched(self._system, params, rows, tangents)[2]
        return columns[0].sum(axis=0)


class BatchedLaplace:
    """Laplace-profiled projection objective for every draw at once.

    For the outer parameters ``theta`` (the active ones) the objective is

        L(theta) = F(theta, b_hat) + T(theta, b_hat),   T = 0.5 * logdet H_bb - n/2 log(2 pi)

    where ``F`` is the marginal cost of ``BatchedMarginalObjective``, ``b`` the inner
    group-effect parameters, ``b_hat(theta)`` their conditional optimum and ``H_bb``
    its Hessian. For nested group-specific terms ``H_bb`` is block-diagonal (one block per
    group level) and is recovered from as many Hessian-vector products as the largest
    block; otherwise (e.g. crossed effects) it is one dense block, probed along every
    inner coordinate, which costs more per evaluation. ``b_hat`` is found with a damped
    Newton iteration run for all draws at once, warm started from the inner values of
    the given parameters.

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

    MAX_BLOCK_SIZE = 4

    def __init__(self, objective, inner_idx, groups, directions, max_iter=50, decrement_tol=1e-8):
        self._objective = objective
        self.obs_dtype = objective.obs_dtype
        self._inner_idx = np.asarray(inner_idx, dtype=int)
        self._groups = [np.asarray(group, dtype=int) for group in groups]
        self._directions = np.asarray(directions, dtype=float)
        self._max_iter = max_iter
        self._decrement_tol = decrement_tol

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
        BatchedLaplace
            The objective, probing the blocks when the structure is recovered. Blocks larger
            than ``MAX_BLOCK_SIZE`` (e.g. crossed effects) or a failed validation fall back to
            one dense block, probed along every inner coordinate.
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


def turn_off_terms(switches, all_terms, term_names):
    """
    Turn off the terms not in term_names
    """
    for term in all_terms:
        if term not in term_names:
            switches[term].set_value(0.0)
        else:
            switches[term].set_value(1.0)


def add_switches(model, ref_terms):
    switches = {term: shared(1.0) for term in ref_terms}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Intervention expression references")
        switched_terms = {term: model.named_vars[term] * switches[term] for term in ref_terms}
        return do(model, switched_terms), switches


class ComputeLogLikelihood:
    """Reuse the pointwise log-likelihood, recompiling only when model data changes.

    Switch variables (term on/off flags) are treated as runtime state: updating them
    does not invalidate the compiled function. This allows one compilation to serve
    every projected submodel. Shared model data, which transform removal may copy,
    still triggers a recompilation when its value changes.
    """

    def __init__(self, model, switches=None):
        self._model = model
        self._switches = switches or {}
        self._function = None
        self._compiled_switches = {}
        self._names = ()
        self._free_names = []
        self._dtypes = {}
        outputs = model.logp(vars=model.observed_RVs, sum=False)
        outputs += list(model.dim_lengths.values())
        switch_containers = {id(var.container) for var in self._switches.values()}
        self._shared = [
            var
            for var in ancestors(outputs)
            if isinstance(var, SharedVariable) and id(var.container) not in switch_containers
        ]
        self._shared_values = None

    def _sync_switches(self):
        for term, variable in self._switches.items():
            compiled_variable = self._compiled_switches[term]
            value = variable.get_value(borrow=True)
            if not np.array_equal(compiled_variable.get_value(borrow=True), value):
                compiled_variable.set_value(value)

    def __call__(self, idata):
        if self._shared_values is not None and any(
            not np.array_equal(var.get_value(borrow=True), value)
            for var, value in zip(self._shared, self._shared_values)
        ):
            self._function = None
        if self._function is None:
            model = remove_value_transforms(self._model)
            observed = model.observed_RVs
            outputs = model.logp(vars=observed, sum=False)
            compiled = model.compile_fn(
                inputs=model.value_vars,
                outs=outputs,
                on_unused_input="ignore",
            )
            self._names = tuple(rv.name for rv in observed)
            self._free_names = [rv.name for rv in self._model.free_RVs]
            self._dtypes = {
                model.rvs_to_values[rv].name: model.rvs_to_values[rv].type.dtype
                for rv in model.free_RVs
            }
            transformed_shared = [
                var for var in ancestors(outputs) if isinstance(var, SharedVariable)
            ]
            by_container = {id(var.container): var for var in transformed_shared}
            self._compiled_switches = {}
            for term, variable in self._switches.items():
                compiled_variable = by_container.get(id(variable.container))
                if compiled_variable is None:
                    compiled_variable = next(
                        (candidate for candidate in transformed_shared if candidate is variable),
                        None,
                    )
                if compiled_variable is None:
                    raise RuntimeError(
                        "Could not locate the switch variable for term "
                        f"{term!r} in the transformed model."
                    )
                self._compiled_switches[term] = compiled_variable
            self._shared_values = [var.get_value(borrow=False) for var in self._shared]
            self._function = compiled

        self._sync_switches()

        posterior = idata["posterior"]
        dataset = posterior.to_dataset() if hasattr(posterior, "to_dataset") else posterior
        dataset = dataset[self._free_names].astype(self._dtypes, copy=False)
        coords, dims = coords_and_dims_for_inferencedata(self._model)
        return apply_function_over_dataset(
            self._function,
            dataset,
            output_var_names=self._names,
            coords=coords,
            dims=dims,
            sample_dims=("chain", "draw"),
            progressbar=False,
        )


def get_term_partition(model, term_names):
    """
    Map each switchable term name to ``(coefficient_vars, sigma_vars)``.

    ``coefficient_vars`` are the free RVs carrying the term's coefficients (the
    coefficient or, if non-centered, the offset RV). ``sigma_vars`` (group terms only)
    are ``{term}_sigma`` and the free RVs feeding it. Sigma is kept out of the
    coefficient set because the likelihood does not identify it jointly with them.
    """
    free_rv_names = {rv.name for rv in model.free_RVs}
    partition = {}
    for term_name in term_names:
        if term_name not in model.named_vars:
            raise KeyError(
                f"Term '{term_name}' is not available in model.named_vars. "
                "This can happen when term aliases do not match backend variable names."
            )
        term_var = model.named_vars[term_name]
        anc_names = {var.name for var in ancestors([term_var])}
        # include the term variable itself when it is a free RV (centered case)
        if term_var.name in free_rv_names:
            anc_names.add(term_var.name)
        vars_ = anc_names & free_rv_names
        sigma_vars = set()
        if "|" in term_name:
            sigma_name = f"{term_name}_sigma"
            if sigma_name in free_rv_names:
                sigma_var = model.named_vars[sigma_name]
                sigma_vars = {var.name for var in ancestors([sigma_var])} & free_rv_names
                sigma_vars.add(sigma_name)
                vars_ = vars_ - sigma_vars
        if not vars_:
            raise ValueError(
                f"Term '{term_name}' does not map to any optimizable free RV after filtering."
            )
        partition[term_name] = (vars_, sigma_vars)
    return partition


def get_term_variables(model, term_names):
    """Map each switchable term name to its coefficient free-RV names (sigma excluded)."""
    return {
        term: coefficient_vars
        for term, (coefficient_vars, _) in get_term_partition(model, term_names).items()
    }


def get_model_information(model, initial_point):
    """
    Get size and transformations of each variable in a PyMC model.

    ``transformation`` maps the unconstrained scale to the original scale (backward),
    ``inverse`` the reverse (forward). Both are compiled plain callables.
    """

    var_info = {}
    for v_var in model.value_vars:
        name = v_var.name
        if is_transformed_name(name):
            name = get_untransformed_name(name)
            ndim = initial_point[v_var.name].ndim
            # PyTensor may interpret names starting with digits or containing '|' as dtype
            # strings, so sanitize the variable name.
            safe_name = name.replace("|", "_").replace(":", "_").replace(" ", "_")
            rv = model.values_to_rvs[v_var]
            transform = model.rvs_to_transforms[rv]
            x_var = tensor(
                dtype="float64", shape=(None,) * (ndim + 2), name=f"transformed_{safe_name}"
            )
            y_var = tensor(dtype="float64", shape=(None,) * (ndim + 2), name=f"inverse_{safe_name}")
            transformation = function(
                inputs=[x_var], outputs=transform.backward(x_var, *rv.owner.inputs)
            )
            inverse = function(inputs=[y_var], outputs=transform.forward(y_var, *rv.owner.inputs))
        else:
            transformation = None
            inverse = None

        var_info[name] = (
            initial_point[v_var.name].shape,
            initial_point[v_var.name].size,
            transformation,
            inverse,
        )

    return var_info
