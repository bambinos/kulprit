"""Functions to interact with PyMC models"""

import warnings
import numpy as np
import pytensor
import pytensor.tensor as pt

from pymc import do
from pymc.backends.arviz import apply_function_over_dataset, coords_and_dims_for_inferencedata
from pymc.logprob.utils import ParameterValueError
from pymc.model.transform.conditioning import remove_value_transforms
from pymc.util import is_transformed_name, get_untransformed_name
from pymc.pytensorf import join_nonshared_inputs, compile as compile_pymc_fn
from pytensor import function, shared
from pytensor.compile.mode import Mode
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph import ancestors
from pytensor.graph.replace import vectorize_graph
from pytensor.graph.rewriting.db import RewriteDatabaseQuery
from pytensor.graph.rewriting.utils import rewrite_graph


class BatchedObjective:
    """Negative log-likelihood of pseudo-observations, vectorized over them.

    Each draw has its own parameter vector. The arrays of a tuple of pseudo-observations
    share the parameters of their draw and their log-likelihoods are summed. A draw whose
    parameters under- or overflow gets an infinite value instead of failing the batch.

    Parameters
    ----------
    model : pymc.Model
        The (switched) reference model.
    initial_point : dict
        The model's initial point.
    obs_weights : SharedVariable, optional
        Weight of the log-likelihood of each observation; unweighted if ``None``.
    """

    def __init__(self, model, initial_point, obs_weights=None):
        obs_rvs = model.observed_RVs[0]
        new_y_value = obs_rvs.type()
        original_value = model.rvs_to_values.get(obs_rvs)
        model.rvs_to_values[obs_rvs] = new_y_value
        try:
            if obs_weights is None:
                data_logp = model.datalogp
            else:
                data_logp = pt.sum(obs_weights * model.logp(vars=[obs_rvs], sum=False)[0])
            [logp], raveled_inp = join_nonshared_inputs(
                point=initial_point, outputs=[data_logp], inputs=model.value_vars
            )
        finally:
            if original_value is None:
                del model.rvs_to_values[obs_rvs]
            else:
                model.rvs_to_values[obs_rvs] = original_value

        self.obs_dtype = obs_rvs.type.dtype
        batch_params = pt.matrix("batch_params", dtype=raveled_inp.type.dtype)
        batch_rows = pt.tensor(dtype=self.obs_dtype, shape=(None, *new_y_value.type.shape))
        batch_cost = _simplify(
            vectorize_graph(-logp, {raveled_inp: batch_params, new_y_value: batch_rows})
        )
        batch_grad = pytensor.grad(batch_cost.sum(), batch_params)
        self._function = _compile([batch_params, batch_rows], [batch_cost, batch_grad])
        self._graph = (batch_params, batch_rows, batch_grad)
        self._hessian = None

    def _evaluate(self, params, rows):
        """Evaluate the compiled function, isolating draws that raise a parameter check."""
        try:
            value, grad = self._function(params, rows)
        except ParameterValueError:
            if len(params) == 1:
                return np.array([np.inf]), np.zeros_like(params)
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

    def hessian(self, params, rows, idx):
        """Hessian over the parameters ``idx`` for every draw, with shape ``(S, m, m)``."""
        if self._hessian is None:
            self._hessian = self._compile_hessian()
        num_draws, dim = params.shape
        params = np.array(params, dtype=float, order="C")
        hessian = np.zeros((len(idx), num_draws, len(idx)))
        chunk = max(1, MAX_ELEMENTS // max(rows[0].size, 1))
        for start in range(0, len(idx), chunk):
            sel = idx[start : start + chunk]
            tangents = np.zeros((len(sel), num_draws, dim))
            tangents[np.arange(len(sel)), :, sel] = 1.0
            for row in rows:
                row = np.array(row, dtype=self.obs_dtype, order="C")
                hessian[start : start + chunk] += self._hessian(params, row, tangents)[:, :, idx]
        return hessian.transpose(1, 0, 2)

    def _compile_hessian(self):
        """Compile Hessian-vector products, vectorized over tangents as well as draws.

        The terms that do not depend on the tangents are evaluated once per draw. There are
        few calls, so this skips the costly rewrites and compilation.
        """
        batch_params, batch_rows, batch_grad = self._graph
        tangent = pt.matrix("tangent", dtype="float64")
        tangents = pt.tensor3("tangents", dtype="float64")
        product = pytensor.grad(
            (batch_grad * tangent).sum(), batch_params, disconnected_inputs="ignore"
        )
        return function(
            [batch_params, batch_rows, tangents],
            vectorize_graph(product, {tangent: tangents}),
            mode=Mode("py", RewriteDatabaseQuery(include=["merge"])),
            on_unused_input="ignore",
        )


# batched calls are split over draws so that no input array exceeds this many entries
MAX_ELEMENTS = 2**22


def _compile(inputs, outputs):
    """Compile a batched function; failed parameter checks become ``-inf``, not errors."""
    compiled = compile_pymc_fn(inputs, outputs, on_unused_input="ignore")
    compiled.trust_input = True
    return compiled


def _simplify(cost):
    """Rewrite a cost before differentiating it: smaller derivative graphs compile faster."""
    return rewrite_graph(cost, include=("canonicalize", "stabilize"))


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
    free_rvs = model.free_RVs
    var_info = {}
    for v_var in model.value_vars:
        name = v_var.name
        if is_transformed_name(name):
            name = get_untransformed_name(name)
            rv = model.values_to_rvs[v_var]
            transform = model.rvs_to_transforms[rv]
            ndim = initial_point[v_var.name].ndim
            transformation = _compile_transform(transform.backward, rv, ndim, free_rvs)
            inverse = _compile_transform(transform.forward, rv, ndim, free_rvs)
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


def _compile_transform(direction, rv, ndim, free_rvs):
    """Compile one direction of the transform of ``rv``, batched over chains and draws.

    Pass the free RVs used by this direction as inputs so each draw uses its own
    values on the original scale.
    """
    core = pt.tensor(dtype="float64", shape=(None,) * ndim)
    out = direction(core, *rv.owner.inputs)

    # Blockers are included in the traversal, but it stops there.
    # Once a free RV's value is supplied, we don't need the parameters of its distribution.
    used = set(ancestors([out], blockers=free_rvs))
    parents = [var for var in free_rvs if var in used]

    # Vectorize a single draw so chain and draw stay separate from the RV's own axes.
    replace = {
        var: pt.tensor(dtype=var.dtype, shape=(None, None, *var.type.shape))
        for var in (core, *parents)
    }
    compiled = function(
        inputs=list(replace.values()),
        outputs=vectorize_graph(out, replace),
        allow_input_downcast=True,
    )
    parent_names = [parent.name for parent in parents]

    def transform(value, values=None):
        if values is None:
            return compiled(value)

        parent_values = [values[name] for name in parent_names]
        return compiled(value, *parent_values)

    return transform
