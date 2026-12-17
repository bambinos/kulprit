"""Laplace approximation for group effects that uses the structure of the linear predictor.

With group effects ``b`` entering a linear predictor ``eta`` linearly, the inner Hessian is

    H_bb = J' W J + P,

with ``J = d eta / d b`` (sparse, one level per observation and offset variable), ``W`` the
per-observation curvature ``d^2 cost / d eta^2`` and ``P`` the (diagonal) prior curvature. ``H_bb``
is built from ``n`` weights instead of one Hessian-vector product per inner parameter.
"""

import warnings

import numpy as np
import pytensor
import pytensor.scalar as ps
import pytensor.tensor as pt
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.linalg.lapack import dpotri  # pylint: disable=no-name-in-module
from scipy.sparse import csr_matrix, diags

from pymc.logprob.basic import logp as pm_logp
from pymc.logprob.utils import ParameterValueError
from pymc.pytensorf import join_nonshared_inputs
from pytensor.graph import ancestors
from pytensor.graph.replace import graph_replace, vectorize_graph
from pytensor.tensor.elemwise import Elemwise

from kulprit.projection.pymc_io import MAX_ELEMENTS, _compile, _simplify


class GroupStructureError(ValueError):
    """The model does not have the structure assumed by ``GroupEffectsObjective``."""


def _linear_predictor(obs_rv, inner_rvs):
    """The sum through which the group effects reach the likelihood.

    Among the additions that every path from the group effects to the observation passes
    through, the one closest to the group effects: the sum of the group contributions to the
    linear predictor, whatever the inverse link and however many distribution parameters
    depend on it.
    """

    def depends(var):
        return any(a in inner_rvs for a in ancestors([var]))

    dependent = [inp for inp in obs_rv.owner.inputs if depends(inp)]
    if not dependent:
        raise GroupStructureError("the observation does not depend on the group effects")

    def separates(var):
        cut = graph_replace(dependent, {var: var.type()}, strict=False)
        return not any(depends(out) for out in cut)

    candidates = [
        var
        for var in ancestors(dependent)
        if var.owner is not None
        and isinstance(var.owner.op, Elemwise)
        and isinstance(var.owner.op.scalar_op, ps.Add)
        and var.ndim == 1
        and depends(var)
        and separates(var)
    ]
    closest = [
        var
        for var in candidates
        if not any(other is not var and other in ancestors([var]) for other in candidates)
    ]
    if len(closest) != 1:
        raise GroupStructureError("could not locate the linear predictor")
    return closest[0]


def _group_effects_cost_graph(model, initial_point, term_partition, switches, obs_weights=None):
    """Projection cost with an input ``e`` added to the group part of the linear predictor.

    ``obs_weights`` weights the log-likelihood of each observation.

    Returns
    -------
    cost, x, y_value, prior_weight, e, eta, prior
        Scalar cost; raveled parameters; observation input; weight of the group-effect
        prior; the input added to ``eta``; ``eta``, the sum of the group contributions to the
        linear predictor; the (unweighted, gated) group-effect log prior.
    """
    obs_rv = model.observed_RVs[0]
    free_rvs = {rv.name: rv for rv in model.free_RVs}
    inner_names = sorted(
        {name for term, (coefs, _) in term_partition.items() if "|" in term for name in coefs}
    )
    eta = _linear_predictor(obs_rv, {free_rvs[name] for name in inner_names})
    e_value = eta.type("eta_shift")
    y_value = obs_rv.type()

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Intervention expression references")
        obs_logp = pm_logp(obs_rv, y_value)
        if obs_weights is not None:
            obs_logp = obs_weights * obs_logp
        obs_logp = obs_logp.sum()
        obs_logp = graph_replace(obs_logp, {eta: eta + e_value}, strict=False)
        prior_lp = None
        for term_name, (coefficient_names, _) in term_partition.items():
            if "|" not in term_name or not coefficient_names:
                continue
            term_lp = model.logp(
                vars=[free_rvs[name] for name in sorted(coefficient_names)], jacobian=True, sum=True
            )
            term_lp = term_lp * switches[term_name]
            prior_lp = term_lp if prior_lp is None else prior_lp + term_lp
    obs_logp, eta_v = model.replace_rvs_by_values([obs_logp, eta])
    (obs_logp, prior_lp, eta_v), x = join_nonshared_inputs(
        point=initial_point, outputs=[obs_logp, prior_lp, eta_v], inputs=model.value_vars
    )
    prior_weight = pt.scalar("prior_weight", dtype="float64")
    cost = -obs_logp - prior_weight * prior_lp
    return cost, x, y_value, prior_weight, e_value, eta_v, prior_lp


class GroupEffectsObjective:
    """Projection cost with group effects and the pieces of its inner Hessian, batched over draws.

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
    flat_keys : array_like
        Variable name of every entry of the raveled parameter vector.
    obs_weights : SharedVariable, optional
        Weight of the log-likelihood of each observation; unweighted if ``None``.
    """

    def __init__(self, model, initial_point, term_partition, switches, flat_keys, obs_weights=None):
        cost, x, y_value, prior_weight, e_value, eta, prior_lp = _group_effects_cost_graph(
            model, initial_point, term_partition, switches, obs_weights
        )
        flat_keys = np.asarray(flat_keys)
        names = sorted(
            {n for term, (coefs, _) in term_partition.items() if "|" in term for n in coefs}
        )
        self.var_idx = {name: np.flatnonzero(flat_keys == name) for name in names}
        self.obs_dtype = y_value.type.dtype
        dim = len(flat_keys)
        self.dim = dim
        indicators = np.zeros((len(names), dim))
        for k, name in enumerate(names):
            indicators[k, self.var_idx[name]] = 1.0
        all_inner = indicators.sum(axis=0)

        bx = pt.matrix("bx", dtype=x.type.dtype)
        by = pt.tensor(dtype=self.obs_dtype, shape=(None, *y_value.type.shape))
        bw = pt.vector("bw", dtype="float64")
        be = pt.matrix("be", dtype=e_value.type.dtype)
        replace = {x: bx, y_value: by, prior_weight: bw, e_value: be}
        bcost = _simplify(vectorize_graph(cost, replace))
        beta = vectorize_graph(eta, {x: bx})
        bprior = vectorize_graph(prior_lp, {x: bx}) * bw

        # per-observation curvature: the cost is separable in e, so diag(d2/de2) = H_e @ 1
        grad_x, grad_e = pytensor.grad(bcost.sum(), [bx, be])
        weights = pytensor.gradient.pushforward(grad_e, be, tangents=pt.ones_like(be))
        # columns of J, one per offset variable (each observation touches one level)
        jac = pt.stack(
            [
                pytensor.gradient.pushforward(
                    beta, bx, tangents=pt.ones_like(bx) * pt.constant(ind)
                )
                for ind in indicators
            ]
        )
        prior_grad = pytensor.grad(-bprior.sum(), bx)
        prior_diag = pytensor.gradient.pushforward(
            prior_grad, bx, tangents=pt.ones_like(bx) * pt.constant(all_inner)
        )
        inputs = [bx, by, bw, be]
        self._parts = _compile(inputs, [bcost, grad_x, weights, jac, prior_diag])

        bt = pt.matrix("bt", dtype=x.type.dtype)
        hv = pytensor.gradient.pushforward(grad_x, bx, tangents=bt)
        self._hvp = _compile([*inputs, bt], hv)

        # gradient of 0.5 tr(H^-1 H(x)) with H^-1 held fixed, through J, W and P
        bm = pt.tensor3("bm", dtype=x.type.dtype)  # (V, B, n)
        bh = pt.matrix("bh", dtype=x.type.dtype)  # (B, n)
        bq = pt.matrix("bq", dtype=x.type.dtype)  # (B, d)
        contracted = (bm * jac).sum() + 0.5 * (bh * weights).sum() + 0.5 * (bq * prior_diag).sum()
        self._trace = _compile([*inputs, bm, bh, bq], pytensor.grad(contracted, bx))

        x0 = pt.vector("x0", dtype=x.type.dtype)
        t0 = pt.vector("t0", dtype=x.type.dtype)
        eta0 = graph_replace(eta, {x: x0}, strict=False)
        self._eta_jvp = _compile([x0, t0], pytensor.gradient.pushforward(eta0, x0, tangents=t0))
        self.names = names

    def _stack(self, params, rows):
        """Batch inputs for every (row, draw) pair; the prior counts once per draw."""
        n_rows, num_draws = len(rows), len(params)
        stacked = np.array(np.tile(params, (n_rows, 1)), dtype=float, order="C")
        stacked_rows = np.ascontiguousarray(np.concatenate(rows), dtype=self.obs_dtype)
        prior_weight = np.zeros((n_rows, num_draws))
        prior_weight[0] = 1.0
        shift = np.zeros((n_rows * num_draws, stacked_rows.shape[1]))
        return stacked, stacked_rows, prior_weight.ravel(), shift

    def _chunks(self, method, params, rows, *per_draw):
        """Apply ``method`` over chunks of draws that respect ``MAX_ELEMENTS``."""
        width = rows[0].shape[1] * (len(self.names) + 3) + 3 * params.shape[1]
        chunk = max(1, MAX_ELEMENTS // (len(rows) * width))
        outs = [
            method(
                params[b : b + chunk],
                tuple(r[b : b + chunk] for r in rows),
                *(arr[b : b + chunk] for arr in per_draw),
            )
            for b in range(0, len(params), chunk)
        ]
        if isinstance(outs[0], tuple):
            return tuple(np.concatenate([o[k] for o in outs]) for k in range(len(outs[0])))
        return np.concatenate(outs)

    def parts(self, params, rows):
        """Values, gradients, curvatures, Jacobian values and prior curvature, per draw.

        Returns
        -------
        value : array_like
            Costs with shape ``(S,)``; ``inf`` where not finite.
        grad : array_like
            Gradients with shape ``(S, d)``.
        weights : array_like
            Curvatures ``d^2 cost / d eta^2`` summed over rows, with shape ``(S, n)``.
        jac : array_like
            The nonzero of ``d eta / d b`` per observation and offset variable, ``(S, V, n)``.
        prior_diag : array_like
            Diagonal of the prior curvature, with shape ``(S, d)``.
        """
        return self._chunks(self._parts_chunk, params, rows)

    def _parts_chunk(self, params, rows):
        n_rows, num_draws = len(rows), len(params)
        try:
            value, grad, weights, jac, prior_diag = self._parts(*self._stack(params, rows))
        except ParameterValueError:
            n_obs = rows[0].shape[1]
            return (
                np.full(num_draws, np.inf),
                np.zeros_like(params),
                np.zeros((num_draws, n_obs)),
                np.zeros((num_draws, len(self.names), n_obs)),
                np.zeros_like(params),
            )
        value = value.reshape(n_rows, num_draws).sum(axis=0)
        grad = grad.reshape(n_rows, num_draws, -1).sum(axis=0)
        weights = weights.reshape(n_rows, num_draws, -1).sum(axis=0)
        jac = jac.reshape(len(self.names), n_rows, num_draws, -1)[:, 0].transpose(1, 0, 2)
        prior_diag = prior_diag.reshape(n_rows, num_draws, -1).sum(axis=0)
        return np.where(np.isnan(value), np.inf, value), grad, weights, jac, prior_diag

    def hvp(self, params, rows, vectors):
        """Full Hessian-vector products for per-draw vectors, with shape ``(S, d)``."""
        return self._chunks(self._hvp_chunk, params, rows, vectors)

    def _hvp_chunk(self, params, rows, vectors):
        n_rows, num_draws = len(rows), len(params)
        tangents = np.array(np.tile(vectors, (n_rows, 1)), dtype=float, order="C")
        out = self._hvp(*self._stack(params, rows), tangents)
        return out.reshape(n_rows, num_draws, -1).sum(axis=0)

    def trace_grad(self, params, rows, jh, leverage, inverse_diag):
        """Gradient of ``0.5 tr(H_bb^-1 H_bb(x))`` with ``H_bb^-1`` held fixed.

        Parameters
        ----------
        params : array_like
            Parameters with shape ``(S, d)``.
        rows : tuple of array_like
            Posterior predictive samples, each with a leading draw dimension of size ``S``.
        jh : array_like
            ``(J H_bb^-1)`` at each observation's level, with shape ``(S, V, n)``.
        leverage : array_like
            ``J_i H_bb^-1 J_i'`` per observation, with shape ``(S, n)``.
        inverse_diag : array_like
            Diagonal of ``H_bb^-1`` at the inner entries, zero elsewhere, ``(S, d)``.
        """
        return self._chunks(self._trace_chunk, params, rows, jh, leverage, inverse_diag)

    def _trace_chunk(self, params, rows, jh, leverage, inverse_diag):
        n_rows, num_draws = len(rows), len(params)
        args = self._stack(params, rows)
        # the J term of each row is weighted by that row's curvature
        row_weights = self._parts(*args)[2]
        bm = np.ascontiguousarray(
            np.tile(jh.transpose(1, 0, 2), (1, n_rows, 1)) * row_weights[None]
        )
        bh = np.ascontiguousarray(np.tile(leverage, (n_rows, 1)))
        bq = np.ascontiguousarray(np.tile(inverse_diag, (n_rows, 1)))
        out = self._trace(*args, bm, bh, bq)
        return out.reshape(n_rows, num_draws, -1).sum(axis=0)

    def levels(self, params):
        """Level of every observation for each offset variable, from two directional derivatives."""
        levels = []
        for name in self.names:
            idx = self.var_idx[name]
            ones = np.zeros(self.dim)
            ones[idx] = 1.0
            ramp = np.zeros(self.dim)
            ramp[idx] = np.arange(1, idx.size + 1)
            j_one, j_ramp = self._eta_jvp(params, ones), self._eta_jvp(params, ramp)
            nonzero = np.abs(j_one) > 1e-12 * max(np.abs(j_one).max(), 1e-300)
            level = np.zeros(j_one.size, dtype=int)
            ratio = j_ramp[nonzero] / j_one[nonzero]
            level[nonzero] = np.rint(ratio).astype(int) - 1
            if not np.allclose(ratio, level[nonzero] + 1, atol=1e-6) or (
                level.min() < 0 or level.max() >= idx.size
            ):
                raise GroupStructureError(f"observations touch several levels of {name}")
            levels.append(level)
        return levels


def _expand_rows(mat, rows):
    """Nonzeros of the given rows of a CSR matrix: ``(query, column, value)`` arrays."""
    counts = mat.indptr[rows + 1] - mat.indptr[rows]
    query = np.repeat(np.arange(rows.size), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    flat = np.repeat(mat.indptr[rows], counts) + offsets
    return query, mat.indices[flat], mat.data[flat]


class _SchurFactor:
    """Factorization of a sparse SPD matrix by eliminating diagonal blocks.

    Each offset variable touches one of its levels per observation, so its own block of
    ``H_bb`` is diagonal. Such blocks are eliminated with Schur complements, as long as one
    remains diagonal; the rest is factored densely. Nested terms need no dense factor;
    crossed terms need one the size of the smaller factors.

    Parameters
    ----------
    matrix : scipy.sparse matrix
        The symmetric matrix.
    groups : list of array_like
        Indices of each offset variable.

    Raises
    ------
    LinAlgError
        If the matrix is not positive definite.
    """

    def __init__(self, matrix, groups):
        mat = csr_matrix(matrix)
        groups = [np.asarray(group) for group in groups]
        self._levels = []
        while groups:
            size = mat.shape[0]
            chosen = None
            for k in sorted(range(len(groups)), key=lambda k: -groups[k].size):
                block = mat[groups[k]][:, groups[k]]
                diagonal = block.diagonal()
                if (block - diags(diagonal)).count_nonzero() == 0:
                    chosen = k
                    break
            if chosen is None:
                break
            elim = groups[chosen]
            if not np.all(diagonal > 0):
                raise LinAlgError("matrix is not positive definite")
            rest = np.setdiff1d(np.arange(size), elim)
            coupling = mat[elim][:, rest]
            gain = csr_matrix(diags(1.0 / diagonal) @ coupling)
            pos_elim = np.full(size, -1)
            pos_elim[elim] = np.arange(elim.size)
            pos_rest = np.full(size, -1)
            pos_rest[rest] = np.arange(rest.size)
            # crossed terms give dense Schur complements: BLAS is faster than sparse products
            dense_gain = None
            if (
                coupling.nnz > 0.05 * elim.size * rest.size
                and elim.size * rest.size <= MAX_ELEMENTS
            ):
                dense_gain = gain.toarray()
                mat = mat[rest][:, rest].toarray() - coupling.toarray().T @ dense_gain
            else:
                mat = csr_matrix(mat[rest][:, rest] - coupling.T @ gain)
            self._levels.append((elim, rest, diagonal, gain, pos_elim, pos_rest, dense_gain))
            groups = [pos_rest[g] for k, g in enumerate(groups) if k != chosen]
            if isinstance(mat, np.ndarray):
                break
        self._chol = None
        if mat.shape[0]:
            dense = mat if isinstance(mat, np.ndarray) else mat.toarray()
            self._chol = cho_factor(dense, lower=True, check_finite=False)
        self._inverse = None

    def half_logdet(self):
        """``0.5 * logdet`` of the matrix."""
        out = sum(0.5 * np.log(level[2]).sum() for level in self._levels)
        if self._chol is not None:
            out += np.log(np.diag(self._chol[0])).sum()
        return out

    def solve(self, rhs, level=0):
        """Solve ``matrix @ x = rhs``."""
        if level == len(self._levels):
            if self._chol is None:
                return rhs
            return cho_solve(self._chol, rhs, check_finite=False)
        elim, rest, diagonal, gain, _, _, _ = self._levels[level]
        rhs_elim = rhs[elim]
        x_rest = self.solve(rhs[rest] - gain.T @ rhs_elim, level + 1)
        out = np.empty_like(rhs)
        out[elim] = rhs_elim / diagonal - gain @ x_rest
        out[rest] = x_rest
        return out

    def _dense_inverse(self):
        if self._inverse is None:
            inv, info = dpotri(self._chol[0], lower=1)
            if info != 0:
                raise LinAlgError("dpotri failed")
            self._inverse = np.tril(inv) + np.tril(inv, -1).T
        return self._inverse

    def _entries_dense_next(self, diagonal, gain, dense_gain, er, ec, rr, rc):
        """``inverse_entries`` at the last elimination, with ``D^-1 C S^-1`` formed densely."""
        s_inv = self._dense_inverse()
        mixed = np.asarray((gain if dense_gain is None else dense_gain) @ s_inv)  # D^-1 C S^-1
        out = np.zeros(er.size)
        sel = (rr >= 0) & (rc >= 0)
        out[sel] = s_inv[rr[sel], rc[sel]]
        sel = (er >= 0) & (rc >= 0)
        out[sel] = -mixed[er[sel], rc[sel]]
        sel = (rr >= 0) & (ec >= 0)
        out[sel] = -mixed[ec[sel], rr[sel]]
        sel = (er >= 0) & (ec >= 0)
        if sel.any():
            e_rows, f_rows = er[sel], ec[sel]
            query, cols, vals = _expand_rows(gain, f_rows)
            pair = np.bincount(query, vals * mixed[e_rows[query], cols], minlength=e_rows.size)
            out[sel] = np.where(e_rows == f_rows, 1.0 / diagonal[e_rows], 0.0) + pair
        return out

    def inverse_entries(self, rows, cols, level=0):
        """Entries ``inv(matrix)[rows, cols]``, without forming the inverse."""
        if rows.size == 0:
            return np.zeros(0)
        if level == len(self._levels):
            return self._dense_inverse()[rows, cols]
        _, _, diagonal, gain, pos_elim, pos_rest, dense_gain = self._levels[level]
        size = pos_elim.size
        codes, inverse = np.unique(rows * size + cols, return_inverse=True)
        rows, cols = codes // size, codes % size
        er, ec, rr, rc = pos_elim[rows], pos_elim[cols], pos_rest[rows], pos_rest[cols]
        dense_next = level + 1 == len(self._levels) and self._chol is not None
        if dense_next and gain.shape[0] * gain.shape[1] <= MAX_ELEMENTS:
            return self._entries_dense_next(diagonal, gain, dense_gain, er, ec, rr, rc)[inverse]
        out = np.zeros(codes.size)
        both_rest = (rr >= 0) & (rc >= 0)
        out[both_rest] = self.inverse_entries(rr[both_rest], rc[both_rest], level + 1)
        # inv[e, r] = -(D^-1 C S^-1)[e, r]
        for sel, elim_idx, rest_idx in (
            ((er >= 0) & (rc >= 0), er, rc),
            ((rr >= 0) & (ec >= 0), ec, rr),
        ):
            if not sel.any():
                continue
            query, k, val = _expand_rows(gain, elim_idx[sel])
            sub = self.inverse_entries(k, rest_idx[sel][query], level + 1)
            out[sel] = -np.bincount(query, val * sub, minlength=int(sel.sum()))
        # inv[e, f] = delta_ef / d_e + (D^-1 C S^-1 C' D^-1)[e, f]
        sel = (er >= 0) & (ec >= 0)
        if sel.any():
            e_rows, f_rows = er[sel], ec[sel]
            q1, k1, v1 = _expand_rows(gain, e_rows)
            q2, l2, v2 = _expand_rows(gain, f_rows[q1])
            sub = self.inverse_entries(k1[q2], l2, level + 1)
            pair = np.bincount(q1[q2], v1[q2] * v2 * sub, minlength=e_rows.size)
            out[sel] = np.where(e_rows == f_rows, 1.0 / diagonal[e_rows], 0.0) + pair
        return out[inverse]


class LaplaceObjective:
    """Projection cost with the group effects ``b`` profiled out by a Laplace approximation.

        L(theta) = F(theta, b_hat) + 0.5 logdet H_bb - n_b / 2 log(2 pi)

    with ``b_hat`` the inner optimum and ``H_bb = J' W J + P`` assembled from its structure.

    Parameters
    ----------
    marginal : GroupEffectsObjective
        The compiled pieces.
    inner_idx : array_like
        Flat indices of the inner parameters (offsets of the active group terms).
    """

    def __init__(self, marginal, inner_idx, max_iter=50, decrement_tol=1e-8):
        self._marginal = marginal
        self.obs_dtype = marginal.obs_dtype
        self._inner_idx = np.asarray(inner_idx, dtype=int)
        position = {flat: pos for pos, flat in enumerate(self._inner_idx)}
        self._active = [
            k
            for k, name in enumerate(marginal.names)
            if all(i in position for i in marginal.var_idx[name])
        ]
        if sum(marginal.var_idx[marginal.names[k]].size for k in self._active) != len(position):
            raise GroupStructureError("inner parameters must be whole offset variables")
        self._max_iter = max_iter
        self._decrement_tol = decrement_tol
        self._columns = None
        self._groups = None
        self._pattern = None
        self._position = position

    @classmethod
    def from_structure(cls, marginal, inner_idx, start, rows, seed=1234, rtol=1e-6):
        """Build the objective and check ``H_bb`` against exact Hessian-vector products.

        Parameters
        ----------
        marginal : GroupEffectsObjective
            The compiled pieces.
        inner_idx : array_like
            Flat indices of the inner parameters.
        start : array_like
            Parameters near which the check is done (at a random perturbation).
        rows : tuple of array_like
            Posterior predictive samples, each with a leading draw dimension.
        seed : int, optional
            Seed of the perturbation and the probe vectors.
        rtol : float, optional
            Relative tolerance of the check.

        Returns
        -------
        LaplaceObjective

        Raises
        ------
        GroupStructureError
            If the group effects do not enter the linear predictor as Bambi builds it.
        """
        try:
            laplace = cls(marginal, inner_idx)
            start = np.asarray(start, dtype=float)
            point = start + 0.05 * np.random.default_rng(seed).normal(size=start.size)
            levels = marginal.levels(point)
            laplace._columns = [
                np.array([laplace._position[f] for f in marginal.var_idx[marginal.names[k]]])[
                    levels[k]
                ]
                for k in laplace._active
            ]
            laplace._set_pattern()
            laplace._groups = [
                np.array([laplace._position[f] for f in marginal.var_idx[marginal.names[k]]])
                for k in laplace._active
            ]
            first = tuple(np.asarray(r[:1], dtype=marginal.obs_dtype) for r in rows)
            _, _, weights, jac, prior_diag = marginal.parts(point[None], first)
            hessian = laplace._hessian(weights[0], jac[0], prior_diag[0])
            vectors = np.zeros((3, start.size))
            probe = np.random.default_rng(seed + 1).normal(size=(3, laplace._inner_idx.size))
            vectors[:, laplace._inner_idx] = probe
            exact = marginal.hvp(
                np.tile(point, (3, 1)), tuple(np.repeat(r, 3, 0) for r in first), vectors
            )[:, laplace._inner_idx]
            approx = (hessian @ probe.T).T
        except (LinAlgError, ParameterValueError) as err:
            raise GroupStructureError(f"could not check the group-effect structure: {err}") from err
        if np.abs(approx - exact).max() > rtol * max(np.abs(exact).max(), 1e-300):
            raise GroupStructureError(
                "the Hessian of the group effects is not J' W J + P: the group effects do not "
                "enter the linear predictor linearly, one level per observation"
            )
        return laplace

    def _set_pattern(self):
        """Sparsity pattern of ``H_bb``, the same for every draw: CSR arrays and scatter maps."""
        n_inner, cols = self._inner_idx.size, np.stack(self._columns)
        n_act = len(self._active)
        rows = np.repeat(cols, n_act, axis=0).ravel()
        others = np.tile(cols, (n_act, 1)).ravel()
        diagonal = np.arange(n_inner)
        codes = np.concatenate([rows * n_inner + others, diagonal * (n_inner + 1)])
        unique, scatter = np.unique(codes, return_inverse=True)
        n_pairs = rows.size
        self._pattern = (
            np.searchsorted(unique // n_inner, np.arange(n_inner + 1)),  # indptr
            unique % n_inner,  # indices
            scatter[:n_pairs],  # observation pairs -> entries
            scatter[n_pairs:],  # diagonal -> entries
            unique.size,
        )

    def _hessian(self, weights, jac, prior_diag):
        """Sparse ``H_bb`` of one draw from per-observation curvatures and Jacobian values."""
        indptr, indices, pair_map, diag_map, nnz = self._pattern
        jvals = jac[self._active]  # (V, n)
        n_act = len(self._active)
        products = (jvals[:, None] * jvals[None, :] * weights).reshape(n_act * n_act, -1)
        data = np.bincount(pair_map, products.ravel(), minlength=nnz)
        data[diag_map] += prior_diag[self._inner_idx]
        n_inner = self._inner_idx.size
        return csr_matrix((data, indices, indptr), shape=(n_inner, n_inner))

    def _factor(self, hessian, shift=False):
        """Factor ``H_bb``; with ``shift``, a diagonal shift makes it positive definite."""
        try:
            return _SchurFactor(hessian, self._groups), 0.0
        except LinAlgError:
            if not shift:
                raise
        tau = 1e-3 * max(np.abs(hessian.diagonal()).max(), 1e-8)
        eye = diags(np.ones(hessian.shape[0]))
        while True:
            try:
                return _SchurFactor(hessian + tau * eye, self._groups), tau
            except LinAlgError:
                tau *= 10.0

    def _solve_inner(self, params, rows):
        """Damped Newton minimization over the inner parameters, per draw."""
        inner = self._inner_idx
        params = params.copy()
        values, grads, weights, jac, prior_diag = self._marginal.parts(params, rows)
        running = np.isfinite(values)
        for _ in range(self._max_iter):
            idx = np.flatnonzero(running)
            if idx.size == 0:
                break
            steps = np.zeros((idx.size, inner.size))
            slopes = np.zeros(idx.size)
            for a, s in enumerate(idx):
                hessian = self._hessian(weights[s], jac[s], prior_diag[s])
                factor, tau = self._factor(hessian, shift=True)
                steps[a] = factor.solve(-grads[s, inner])
                slopes[a] = grads[s, inner] @ steps[a]
                if tau == 0.0 and -0.5 * slopes[a] < self._decrement_tol:
                    running[s] = False
            keep = running[idx] & (slopes < 0)
            running[idx[running[idx] & ~(slopes < 0)]] = False
            idx, steps, slopes = idx[keep], steps[keep], slopes[keep]

            alpha = np.ones(idx.size)
            pending = np.ones(idx.size, dtype=bool)
            while pending.any():
                where = np.flatnonzero(pending)
                trial = params[idx[where]].copy()
                trial[:, inner] += alpha[where, None] * steps[where]
                t_out = self._marginal.parts(trial, tuple(r[idx[where]] for r in rows))
                accept = np.isfinite(t_out[0]) & (
                    t_out[0] <= values[idx[where]] + 1e-4 * alpha[where] * slopes[where]
                )
                target = idx[where[accept]]
                params[target] = trial[accept]
                values[target] = t_out[0][accept]
                grads[target] = t_out[1][accept]
                weights[target] = t_out[2][accept]
                jac[target] = t_out[3][accept]
                prior_diag[target] = t_out[4][accept]
                pending[where[accept]] = False
                alpha[pending] *= 0.5
                stalled = pending & (alpha < 1e-10)
                running[idx[stalled]] = False
                pending &= ~stalled
        return params, values, grads, weights, jac, prior_diag

    def value_grad(self, params, rows):
        """Laplace values and their exact gradients for every draw.

        ``dL/dtheta = g_theta + t_theta - H_theta,b u``, with ``t = d/dx 0.5 logdet H_bb`` and
        ``u = H_bb^-1 (g_b + t_b)``.

        Parameters
        ----------
        params : array_like
            Parameters with shape ``(S, d)``; the inner block is the warm start of the inner
            solve.
        rows : tuple of array_like
            Posterior predictive samples, each with a leading draw dimension of size ``S``.

        Returns
        -------
        laplace : array_like
            Values with shape ``(S,)``; ``inf`` where the inner Hessian is not positive
            definite or the gradient is not finite.
        grad : array_like
            Gradients with shape ``(S, d)``; the inner entries are zero.
        params : array_like
            The parameters with the inner block at its conditional optimum.
        """
        inner = self._inner_idx
        params, values, grads, weights, jac, prior_diag = self._solve_inner(params, rows)
        num_draws, n_inner = len(params), inner.size
        laplace = np.full(num_draws, np.inf)
        out_grad = np.zeros_like(grads)
        n_obs = weights.shape[1]
        contraction = np.zeros((num_draws, len(self._marginal.names), n_obs))
        leverage = np.zeros((num_draws, n_obs))
        inverse_diag = np.zeros_like(grads)
        ok = np.zeros(num_draws, dtype=bool)
        cols = np.stack(self._columns)  # (V_active, n)
        for s in np.flatnonzero(np.isfinite(values)):
            jvals = jac[s, self._active]  # (V_active, n)
            try:
                factor, _ = self._factor(self._hessian(weights[s], jac[s], prior_diag[s]))
            except LinAlgError:
                continue
            ok[s] = True
            half_logdet = factor.half_logdet()
            laplace[s] = values[s] + half_logdet - 0.5 * n_inner * np.log(2.0 * np.pi)
            # (J H^-1)_{i, col_v(i)} and leverages J_i H^-1 J_i'
            n_act = len(self._active)
            entries = factor.inverse_entries(
                np.repeat(cols, n_act, axis=0).ravel(), np.tile(cols, (n_act, 1)).ravel()
            ).reshape(n_act, n_act, n_obs)
            jh = np.einsum("un,uvn->vn", jvals, entries)
            leverage[s] = (jvals * jh).sum(axis=0)
            # each row contributes w_r J' H^-1 dJ; weights here are summed over rows
            for v, k in enumerate(self._active):
                contraction[s, k] = jh[v]
            positions = np.arange(n_inner)
            inverse_diag[s, inner] = factor.inverse_entries(positions, positions)
        sel = np.flatnonzero(ok)
        if sel.size == 0:
            return laplace, out_grad, params
        sub_rows = tuple(r[sel] for r in rows)
        half_trace = self._marginal.trace_grad(
            params[sel], sub_rows, contraction[sel], leverage[sel], inverse_diag[sel]
        )
        sub_grads = grads[sel]
        tangent = np.zeros_like(sub_grads)
        # factors are recomputed rather than kept: they can be large
        for a, s in enumerate(sel):
            factor, _ = self._factor(self._hessian(weights[s], jac[s], prior_diag[s]))
            tangent[a, inner] = factor.solve(sub_grads[a, inner] + half_trace[a, inner])
        correction = self._marginal.hvp(params[sel], sub_rows, tangent)
        out_grad[sel] = sub_grads + half_trace - correction
        out_grad[:, inner] = 0.0
        good = np.isfinite(out_grad).all(axis=1)
        laplace[~good] = np.inf
        out_grad[~good] = 0.0
        return laplace, out_grad, params
