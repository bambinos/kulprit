# pylint: disable=undefined-loop-variable
# pylint: disable=too-many-instance-attributes
"""Core reference model class."""

import warnings
from copy import copy

import numpy as np
from pandas import DataFrame
from pytensor import shared

from arviz_stats import loo
from bambi import formula

from kulprit.projection.arviz_io import (
    check_idata,
    compute_loo,
    get_observed_data,
    get_pps,
)
from kulprit.projection.pymc_io import (
    add_switches,
    BatchedObjective,
    ComputeLogLikelihood,
    turn_off_terms,
    get_model_information,
    get_term_partition,
)
from kulprit.projection.search_strategies import (
    user_path,
    forward_search,
    l1_search,
    _missing_lower_order_terms,
    _missing_fixed_effect_for_group_term,
    _get_fixed_part,
)
from kulprit.projection.solver import _solve_batched, solve, stack_rows
from kulprit.projection.validation import (
    cluster_targets,
    difference_estimate,
    draw_weights,
    fold_path,
    fold_weights,
    loo_log_weights,
    obs_elpd,
    subsampled_se,
)
from kulprit.projection.laplace import LaplaceObjective, GroupEffectsObjective


class ProjectionPredictive:
    """
    Projection Predictive class from which we perform the model selection procedure.

    Parameters:
    ----------
    model : Bambi model
        The reference model to project
    idata : InferenceData or DataTree
        The result of fitting reference model
    rng : RandomState
        Random number generator used for sampling from the posterior predictive if
        the group is not present in idata.
    """

    def __init__(self, model, idata, rng=456):
        """Builder for projection predictive model selection."""
        # initialize attributes
        self.num_samples = None
        self.num_clusters = None
        self.early_stop = None
        self.tolerance = None
        self._pps = None
        self._pair_log_lik = None
        self._ppc = None
        self._weights = None
        self._clusters = None
        self._search_method = None
        self._require_lower_terms = None
        self._fast_elpd_i = None
        self._fold_paths = None
        self._loo_folds = None
        self._seeds = None
        self._list_of_submodels = []

        # set random number generator
        if rng is None:
            self._rng = np.random.default_rng()
        else:
            self._rng = np.random.default_rng(rng)
        # seed of the validated search, so that repeated calls give the same result
        if isinstance(rng, (int, np.integer)):
            self._seed = int(rng)
        else:
            self._seed = np.random.SeedSequence().entropy

        # check we have the model fitted
        if not model.built:
            raise ValueError(
                "Before projecting, please fit the model, using the `fit` method.\n"
                "Additionally, make sure that the sampling converged, "
                "and that the model fits well the data."
            )

        # get information from Bambi's reference model
        self._has_intercept = formula.formula_has_intercept(model.formula.main)
        self._response_name = model.response_term.name
        component = model.parameters[model.family.likelihood.parent]
        self._ref_terms = [
            v.alias if v.alias is not None else k for k, v in component.common_terms.items()
        ] + [
            v.alias if v.alias is not None else k for k, v in component.group_specific_terms.items()
        ]
        self._categorical_terms = sum(term.categorical for term in component.common_terms.values())

        self._base_terms = _get_base_terms(self._has_intercept, model.marginal_parameters)

        # get information from PyMC's reference model
        self._pymc_model = copy(model.backend.model)

        # add switches to the model to turn on/off terms in the model
        # without having to rebuild the model.
        self._pymc_model_sw, self._switches = add_switches(self._pymc_model, self._ref_terms)

        initial_point = self._pymc_model_sw.initial_point()
        self._initial_point = initial_point
        self._ref_var_info = get_model_information(self._pymc_model_sw, initial_point)
        self._initial_guess = np.concatenate([np.ravel(value) for value in initial_point.values()])

        # map each switchable term to its free-RV partition: the coefficient/offset
        # RVs it owns, and the sigma RVs that feed its group-effect scale
        self._term_partition = get_term_partition(self._pymc_model_sw, self._ref_terms)
        self._term_to_vars = {
            term_name: coefficient_vars
            for term_name, (coefficient_vars, _) in self._term_partition.items()
        }
        # name of the variable each entry of the flat optimization vector belongs to
        self._flat_keys = np.array(
            [key for key, info in self._ref_var_info.items() for _ in range(info[1])]
        )

        # the projection objective, vectorized over draws; the observation weights are
        # changed only by the validated search
        obs_rv = self._pymc_model_sw.observed_RVs[0]
        num_obs = np.shape(self._pymc_model_sw.rvs_to_values[obs_rv].eval())[0]
        self._obs_weights = shared(np.ones(num_obs), name="obs_weights")
        self._neg_log_likelihood = BatchedObjective(
            self._pymc_model_sw, initial_point, self._obs_weights
        )
        self._pointwise_log_likelihood = ComputeLogLikelihood(self._pymc_model_sw, self._switches)
        self._group_effects_objective = None
        self._laplace_cache = {}
        self._marginal_start = None
        self._scale = None

        # get information from ArviZ's InferenceData object
        idata = check_idata(idata, model, self._rng)
        self._observed_dataset, self._observed_array = get_observed_data(idata, self._response_name)

        elpd_ref = loo(idata, pointwise=True)

        self.reference_model = RefModel(
            model=model,
            idata=idata,
            elpd=elpd_ref.elpd,
            elpd_se=elpd_ref.se,
            elpd_i=elpd_ref.elpd_i,
            term_names=[fvar.name for fvar in self._pymc_model.free_RVs],
        )

    def __repr__(self) -> str:
        """Return the terms of the submodels."""

        if not self._list_of_submodels:
            return "ReferenceModel"

        else:
            str_of_submodels = "\n".join(
                f"{idx:>3} " f"{value.term_names}"
                for idx, value in enumerate(self._list_of_submodels)
            )
            return str_of_submodels

    def __iter__(self):
        """Iterate over the submodels."""
        yield from self._list_of_submodels

    def __len__(self):
        """Return the number of submodels."""
        return len(self._list_of_submodels)

    def __getitem__(self, index):
        """Return submodels by index or slice."""

        if isinstance(index, int):
            return self._list_of_submodels[index]
        else:
            n_submodels = len(self._list_of_submodels)
            if not all(-n_submodels <= i < n_submodels for i in index):
                warnings.warn(
                    "At least one index is out of bounds. Ignoring out of bounds indices."
                )
                index = [i for i in index if -n_submodels <= i < n_submodels]
            return [self._list_of_submodels[i] for i in index]

    def project(
        self,
        method="forward",
        user_terms=None,
        num_samples=400,
        num_clusters=20,
        early_stop=None,
        require_lower_terms=True,
        tolerance=1,
    ):
        """Perform model projection.

        Parameters:
        -----------
        method : str
            The search method to employ, either "forward" for a forward search, or "l1" for
            an L1-regularized search. Ignored if "user_terms" is provided.
        user_terms : list of list of str
            If a nested list of terms is provided, model with those terms will be projected
            directly.
        num_samples : int
            The number of samples to draw from the posterior predictive distribution for the
            projection procedure and ELPD computation. Defaults to 400.
        num_clusters : int
            The number of clusters to use during the forward search. Defaults to 20.
            If None, the number of clusters is set to the number of samples.
            If num_clusters is larger than num_samples, it is set to num_samples.
        early_stop : str or int, optional
            Whether to stop the search earlier. If an integer is provided, the search stops
            when the submodel size is equal to the integer. If a string is provided, the search
            stops when the difference in ELPD between the reference and submodel is small.
            There are two criteria to define what small is, "mean" and "se".
            The "mean" criterion stops the search when the difference between a the ELPD is smaller
            than 4. The "se" criterion stops the search when the ELPD of the submodel is within
            one standard error of the reference model. Defaults to None.
        require_lower_terms : bool
            Include higher-order interactions only if all lower-order interactions and main effects
            are already in the subset. Defaults to True. Ignored if user_terms is provided or
            if the method is not "forward".
        tolerance : float
            The tolerance for the optimization procedure. Defaults to 1. Decreasing this value
            will increase the accuracy of the projection at the cost of speed.
        """
        self.num_samples = num_samples
        self.num_clusters = num_clusters
        self.early_stop = early_stop
        self.tolerance = tolerance
        self._pps, self._ppc, self._weights, pair_log_lik, self._clusters = get_pps(
            self.reference_model.idata,
            self._response_name,
            self.num_samples,
            self.num_clusters,
            self._rng,
        )
        self._pair_log_lik = pair_log_lik
        self._search_method = "user" if user_terms is not None else method
        self._require_lower_terms = require_lower_terms
        self._fast_elpd_i = None
        self._fold_paths = None
        self._loo_folds = None

        if self._scale is None:
            self._scale = self._parameter_scale()

        _check_interactions(self._ref_terms, method, require_lower_terms)

        # if user provided the terms we used them directly, no search is performed
        if user_terms is not None:
            # check if the terms are a list of lists
            if not isinstance(user_terms, list) or not all(
                isinstance(term, list) for term in user_terms
            ):
                raise ValueError("Please provide a list of lists of terms.")
            # check if the length of the submodels always increase
            if not all(
                len(user_terms[idx]) < len(user_terms[idx + 1])
                for idx in range(len(user_terms) - 1)
            ):
                raise ValueError("Please provide a list of terms in increasing order")
            # check if the listed terms are valid
            for idx, term_names in enumerate(user_terms):
                if not set(term_names).issubset(self._ref_terms):
                    raise ValueError(f"Term {idx} is not a valid term in the reference")

            self._list_of_submodels = user_path(self._project, user_terms)
        else:
            if method not in ["forward", "l1"]:
                raise ValueError("Please select either forward search or L1 search.")

            max_terms = len(self._ref_terms)

            if isinstance(self.early_stop, int):
                if self.early_stop < 0:
                    raise ValueError("The early stopping value must be a positive integer.")

                if self.early_stop > max_terms:
                    warnings.warn(
                        "early_stop is larger than the number of terms in the reference model."
                        + "Searching for {n_terms}."
                    )
                    self.early_stop = max_terms
                max_terms = self.early_stop

            if method == "forward":
                self._list_of_submodels = forward_search(
                    self._project,
                    self._ref_terms,
                    max_terms,
                    self.reference_model,
                    self.early_stop,
                    requiere_lower_terms=require_lower_terms,
                )
            else:
                # currently L1 search is not implemented for categorical models
                # or hierarchical models with group-specific terms
                if self._categorical_terms:
                    raise NotImplementedError("Group-lasso not yet implemented")
                if any("|" in term for term in self._ref_terms):
                    raise NotImplementedError(
                        "L1 search is not implemented for models with group-specific terms."
                    )

                self._list_of_submodels = l1_search(
                    self._project,
                    self.reference_model.bambi_model,
                    self._ref_terms,
                    max_terms,
                    self.reference_model,
                    self.early_stop,
                )

    def validate(self, nloo=None, alpha=10, random_seed=None):
        """Estimate the ELPD of the submodels with the search included in the PSIS-LOO-CV.

        As projpred's ``cv_varsel``: in each fold the forward search is repeated without
        the left-out observation, and the submodels of the fold's path are projected without
        it and evaluated on it. The search of a fold also weights the other observations by
        ``n`` times a Dirichlet(alpha) draw and the reference draws by the PSIS-LOO weights,
        moved to first order toward these observation weights; each cluster is represented
        by its member closest to the weighted mean of the members. The ELPD of the submodels
        of ``project`` is replaced by this estimate, size by size.

        Parameters
        ----------
        nloo : int, optional
            Number of folds, with left-out observations sampled without replacement. The
            other observations get the fast estimate plus the mean difference of the folds,
            and the standard errors include the uncertainty of this subsampling. Few folds can
            miss the few observations with large differences, which underestimates both, so
            use at least 50 to 100. Defaults to all observations.
        alpha : float
            Concentration of the Dirichlet weights; ``np.inf`` turns them off. Defaults to 10.
        random_seed : int, optional
            Seed of the fold sampling and of the weights; each fold has its own stream, so its
            weights do not depend on the other folds. Defaults to the seed of ``rng``.
        """
        if self._search_method != "forward":
            raise ValueError("Please run a forward search with `project` first.")

        samples, log_lik, labels = self._clusters
        log_weights = loo_log_weights(log_lik)
        num_obs = log_lik.shape[1]
        seed = self._seed if random_seed is None else random_seed
        if nloo is None or nloo >= num_obs:
            folds = np.arange(num_obs)
        else:
            folds = np.sort(np.random.default_rng(seed).choice(num_obs, nloo, replace=False))
        if self._fast_elpd_i is None:
            self._fast_elpd_i = np.array([np.ravel(sub.elpd_i) for sub in self])
        max_terms = len(self._list_of_submodels[-1].term_names)

        search_samples = self._ppc, self._weights
        fold_elpd_i = np.empty((len(self), folds.size))
        self._fold_paths = {}
        # the folds project onto the same submodels many times: reuse the seed solutions
        self._seeds = {}
        try:
            for col, obs in enumerate(folds):
                fold_rng = np.random.default_rng([seed, int(obs)])
                obs_weights = fold_weights(num_obs, obs, alpha, fold_rng)
                weights = draw_weights(log_lik, log_weights[:, obs], obs_weights)
                self._ppc, self._weights = cluster_targets(samples, labels, weights)
                self._obs_weights.set_value(obs_weights)
                path = fold_path(
                    self._project, self._ref_terms, max_terms, self._require_lower_terms
                )
                self._ppc, self._weights = search_samples
                obs_weights = np.ones(num_obs)
                obs_weights[obs] = 0.0
                self._obs_weights.set_value(obs_weights)
                for size, term_names in enumerate(path):
                    fold_elpd_i[size, col] = self._project(term_names, clusters=False, obs=obs)
                self._fold_paths[int(obs)] = path
        finally:
            self._seeds = None
            self._ppc, self._weights = search_samples
            self._obs_weights.set_value(np.ones(num_obs))

        elpd_i = difference_estimate(self._fast_elpd_i, fold_elpd_i, folds)
        self._loo_folds = folds if folds.size < num_obs else None
        for size, (submodel, values) in enumerate(zip(self, elpd_i)):
            submodel.elpd_i = submodel.elpd_i.copy(data=values.reshape(submodel.elpd_i.shape))
            submodel.elpd = values.sum()
            if self._loo_folds is None:
                submodel.elpd_se = np.sqrt(num_obs * np.var(values)).item()
            else:
                submodel.elpd_se = subsampled_se(self._fast_elpd_i[size], values[folds], folds)
            submodel.elpd_dse = self._dse(size, "reference")

    def _dse(self, index, relative_to):
        """Standard error of the ELPD difference of a submodel to the reference model or to
        the full submodel; after a subsampled ``validate``, from the difference estimator."""
        if relative_to == "reference":
            base_i = np.ravel(self.reference_model.elpd_i)
            base_fast_i = base_i
        else:
            base_i = np.ravel(self[-1].elpd_i)
            base_fast_i = None if self._fast_elpd_i is None else self._fast_elpd_i[-1]
        diff = np.ravel(self[index].elpd_i) - base_i
        if self._loo_folds is None:
            return np.sqrt(diff.size * np.var(diff)).item()
        fast = self._fast_elpd_i[index] - base_fast_i
        return subsampled_se(fast, diff[self._loo_folds], self._loo_folds)

    def select(self, criterion="mean", relative_to="reference"):
        """Select the smallest submodel

        The selection is based on comparing the ELPDs of the reference and submodels.

        Parameters
        ----------
        criterion : str
            The criterion to use for selecting the best submodel. Either "mean" or "se".
            The "mean" criterion selects the smallest submodel with an ELPD that is within
            4 units of the reference model. The "se" criterion selects the smallest submodel
            with an ELPD that is within one standard error of the reference model.
        relative_to : str
            Whether to compare the ELPD of the submodels to the "reference" model or to
            the "full" submodel. Defaults to "reference".

        Returns
        -------
        SubModel
            The selected submodel.
        """
        if criterion not in ["mean", "se"]:
            raise ValueError("Please select either mean or se as the methods.")

        if relative_to not in ["reference", "full"]:
            raise ValueError(
                "Please select either 'reference' or 'full' for the relative_to parameter."
            )

        if relative_to == "reference":
            base_elpd = self.reference_model.elpd
        else:
            base_elpd = self._list_of_submodels[-1].elpd

        for index, submodel in enumerate(self._list_of_submodels):
            if criterion == "mean":
                if (base_elpd - submodel.elpd) < 4:
                    return submodel
            else:
                if submodel.elpd + self._dse(index, relative_to) >= base_elpd:
                    return submodel

        msg = ""
        if isinstance(self.early_stop, int) and self.early_stop < len(self._ref_terms):
            msg = (
                f"`early_stop` has been set to {self.early_stop}, "
                "try using a larger value or `None`."
            )
        elif isinstance(self.early_stop, str):
            msg = (
                f"`early_stop` has been set to {self.early_stop}, "
                "try using a different criterion, an integer, or `None`."
            )

        warnings.warn(
            "No model has been selected.\n"
            "Use `compare` and `plot_compare()` to identify the problem."
            f"\n{msg}"
        )

        return None

    def _build_marginal_start(self):
        """Starting point for the projection optimization.

        With group-specific terms, every parameter starts at its reference posterior
        mean (unconstrained scale); from the PyMC initial point the outer optimizer
        can collapse a group sigma to zero. Otherwise the PyMC initial point is used.
        """
        start = self._initial_guess.copy()
        if not any("|" in term for term in self._ref_terms):
            return start
        post = self.reference_model.idata.posterior

        # The shapes of arrays in _ref_var_info come from model.initial_point()
        # and describe unconstrained values. Posterior means are still on the original scale.
        # Keep chain and draw as singleton axes and let the forward transform
        # change the event shape, e.g. (1, 1, K) to (1, 1, K - 1) for a simplex.
        means = {
            name: np.asarray(post[name].values).mean(axis=(0, 1), keepdims=True)
            for name in self._ref_var_info
            if name in post
        }
        size = 0
        for name, (_, n_elem, _, inverse) in self._ref_var_info.items():
            if name in means:
                try:
                    mean = means[name]
                    value = mean if inverse is None else inverse(mean, means)
                    value = np.ravel(value)
                    if value.size == n_elem and np.all(np.isfinite(value)):
                        start[size : size + n_elem] = value
                except (ValueError, FloatingPointError, KeyError):
                    pass
            size += n_elem
        return start

    def _parameter_scale(self):
        """Change of each parameter that moves the linear predictor by about one unit.

        It follows from the curvature of the objective at the starting point. Group effects
        keep a scale of one, as they are not part of the outer optimization.
        """
        turn_off_terms(self._switches, self._ref_terms, self._ref_terms)
        if self._marginal_start is None:
            self._marginal_start = self._build_marginal_start()
        group_vars = set()
        for term, (coefficient_vars, _) in self._term_partition.items():
            if "|" in term:
                group_vars.update(coefficient_vars)
        idx = np.where(~np.isin(self._flat_keys, list(group_vars)))[0]
        for sample in self._ppc:
            rows = stack_rows(self._neg_log_likelihood, [sample])
            hessian = self._neg_log_likelihood.hessian(self._marginal_start[None], rows, idx)
            curvature = np.diagonal(hessian[0]) / (len(rows) * rows[0].shape[1])
            # a sample at the boundary of the support has no finite likelihood
            if np.isfinite(curvature).all():
                break
        valid = np.isfinite(curvature) & (curvature > 0)
        scale = np.ones(self._initial_guess.size)
        scale[idx[valid]] = 1 / np.sqrt(curvature[valid])
        return scale

    def _laplace(self, inner_idx, initial_guess, samples):
        """Laplace objective for a set of inner parameters, cached per set.

        Parameters
        ----------
        inner_idx : array_like
            Flat indices of the inner (group-effect) parameters of the submodel.
        initial_guess : array_like
            The initial guess of the submodel, near which the Hessian structure is checked.
        samples : list
            The posterior predictive samples of the projection; the first one is used for the
            check.

        Returns
        -------
        LaplaceObjective
            The objective.
        """
        key = tuple(inner_idx)
        if key not in self._laplace_cache:
            first = samples[0]
            rows = tuple(
                np.asarray(row)[None] for row in (first if isinstance(first, tuple) else (first,))
            )
            self._laplace_cache[key] = LaplaceObjective.from_structure(
                self._get_group_effects_objective(), inner_idx, initial_guess, rows
            )
        return self._laplace_cache[key]

    def _get_group_effects_objective(self):
        """Marginal objective for models with group-specific terms, built once."""
        if self._group_effects_objective is None:
            self._group_effects_objective = GroupEffectsObjective(
                self._pymc_model_sw,
                self._initial_point,
                self._term_partition,
                self._switches,
                self._flat_keys,
                self._obs_weights,
            )
        return self._group_effects_objective

    def _project(self, term_names, clusters=True, obs=None):
        """Project onto a submodel; with ``obs``, return only the ELPD of that observation."""
        turn_off_terms(self._switches, self._ref_terms, term_names)

        if clusters:
            samples = self._ppc
            weights = self._weights
        else:
            samples = self._pps
            weights = None

        # group-effect coefficients/offsets become inner (profiled) parameters and
        # each group's sigma joins the outer optimization; sigma's own ancestors
        # and terms without group effects stay outside the inner set
        active_var_names = set(self._base_terms)
        inner_var_names = set()
        for term_name in term_names:
            coefficient_vars, _ = self._term_partition[term_name]
            if "|" in term_name:
                inner_var_names.update(coefficient_vars)
                active_var_names.add(f"{term_name}_sigma")
            else:
                active_var_names.update(coefficient_vars)
        active_var_names -= inner_var_names

        # map variable names to flat indices in the optimization vector
        active_idx = np.where(np.isin(self._flat_keys, list(active_var_names)))[0]
        inner_idx = None
        if inner_var_names:
            inner_idx = np.where(np.isin(self._flat_keys, list(inner_var_names)))[0]
            if inner_idx.size == 0:
                raise ValueError(
                    "No inner parameters selected for the marginal group-effect "
                    f"projection. Submodel terms: {term_names}."
                )
        if active_idx.size == 0:
            raise ValueError(
                "No active parameters selected for projection. "
                f"Submodel terms: {term_names}; base terms: {self._base_terms}."
            )

        if self._marginal_start is None:
            self._marginal_start = self._build_marginal_start()
        # parameters excluded from the submodel stay at the PyMC initial point so that
        # their (switched-off) values carry no signal into the projected posterior
        frozen = np.ones(self._initial_guess.size, dtype=bool)
        frozen[active_idx] = False
        if inner_idx is not None:
            frozen[inner_idx] = False
        initial_guess = np.where(frozen, self._initial_guess, self._marginal_start)
        objective = self._neg_log_likelihood
        if inner_idx is not None:
            # group effects are profiled out with a Laplace correction (cached per inner set)
            objective = self._laplace(inner_idx, initial_guess, samples)

        if obs is not None:
            params, values = _solve_batched(
                objective,
                samples,
                initial_guess,
                active_idx,
                self.tolerance,
                self._scale,
                self._seeds,
            )
            kept = np.isfinite(values)
            return self._obs_elpd(params[kept], obs, kept)

        new_idata, loss, kept = solve(
            objective,
            samples,
            initial_guess,
            self._ref_var_info,
            weights,
            self.tolerance,
            active_idx=active_idx,
            scale=self._scale,
            seeds=self._seeds,
        )

        # Add observed data and log-likelihood to the projected InferenceData object
        # We only do this for the selected projected model, not the intermediate ones
        if new_idata is not None:
            new_idata["observed_data"] = self._observed_dataset
            new_idata["log_likelihood"] = self._pointwise_log_likelihood(new_idata)

            # For non-centered group-specific terms the projected idata contains the
            # offset variables (e.g. "1|Subject_offset") while the reference idata
            # contains the deterministic coefficients (e.g. "1|Subject"). Compute and
            # store those coefficients, and keep the sigmas, so plotting can align
            # reference and projected models on the same variable names.
            # the inner (profiled) group-effect variables are not in active_var_names
            # under the marginal method, but they are part of the projected posterior
            vars_to_keep = set(active_var_names) | set(inner_var_names)
            for term_name in term_names:
                if "|" not in term_name:
                    continue
                sigma_name = f"{term_name}_sigma"
                if sigma_name in new_idata["posterior"].data_vars:
                    vars_to_keep.add(sigma_name)
                offset_name = next(
                    (v for v in self._term_to_vars[term_name] if v.endswith("_offset")),
                    None,
                )
                if offset_name is None:
                    continue
                if sigma_name not in new_idata["posterior"].data_vars:
                    continue
                coef_name = term_name
                offset = new_idata["posterior"][offset_name]
                sigma = new_idata["posterior"][sigma_name]
                coef = offset * sigma
                # Rename the group dimension and copy its coordinates from the reference
                # model idata, so arviz-plots can align reference and projected models.
                ref_var = self.reference_model.idata.posterior[coef_name]
                old_dim = coef.dims[-1]
                new_dim = ref_var.dims[-1]
                if old_dim != new_dim:
                    coef = coef.rename({old_dim: new_dim})
                coef = coef.assign_coords({new_dim: ref_var.coords[new_dim]})
                new_idata["posterior"][coef_name] = coef
                vars_to_keep.add(coef_name)

            # remove the variables that are not in the submodel
            vars_to_drop = [
                var for var in new_idata["posterior"].dataset.data_vars if var not in vars_to_keep
            ]
            new_idata["posterior"] = new_idata["posterior"].dataset.drop_vars(vars_to_drop)

        # build SubModel object and return
        sub_model = SubModel(
            model=self._pymc_model_sw,
            idata=new_idata,
            loss=loss,
            elpd=None,
            elpd_se=None,
            elpd_dse=None,
            elpd_i=None,
            size=len(term_names),
            term_names=term_names,
            has_intercept=self._has_intercept,
        )
        if new_idata is not None:
            compute_loo(
                sub_model, self.reference_model, self._response_name, self._pair_log_lik[kept]
            )
        return sub_model

    def _obs_elpd(self, params, obs, kept):
        """PSIS-LOO ELPD of observation ``obs`` for projected parameters, one row per draw.

        Its log-likelihood is the objective at the observed data with the weight of ``obs``
        set to one and the others to zero.
        """
        obs_weights = self._obs_weights.get_value()
        one_hot = np.zeros_like(obs_weights)
        one_hot[obs] = 1.0
        rows = (np.broadcast_to(self._observed_array, (len(params), *self._observed_array.shape)),)
        self._obs_weights.set_value(one_hot)
        try:
            neg_log_lik, _ = self._neg_log_likelihood.value_grad(params, rows)
        finally:
            self._obs_weights.set_value(obs_weights)
        return obs_elpd(-neg_log_lik, self._pair_log_lik[kept, obs])

    def compare(self, stats="elpd", min_model_size=0, relative_to="reference", round_to=None):
        """Return a DataFrame with the performance stats of the reference and submodels.

        Parameters:
        -----------
        stats : str
            The statistics to compute. Defaults to "elpd".
            * "elpd": expected log (pointwise) predictive density (ELPD).
            * "mlpd": mean log predictive density (MLPD), that is, the ELPD divided by the
            number of observations.
            * "gmpd": geometric mean predictive density (GMPD), that is, exp(MLPD).
            For discrete response families the GMPD is bounded by zero and one.
        min_model_size : int
            The minimum size of the submodels to compare. Defaults to 0, which means the
            intercept-only model is included in the comparison.
        relative_to : str
            If "reference", the ELPD differences are computed relative to the reference model.
            If "full", the ELPD differences are computed relative to the full submodel.
            Defaults to "reference".
        round_to : int
            Number of decimals used to round results. Defaults to None

        Returns:
        --------
        DataFrame
            A DataFrame with the ELPD and standard error of the submodels and the reference model.
            The index of the DataFrame is the term names of the submodels, and the first row is the
            reference model.
        """
        # test that search has been previously run
        if not self._list_of_submodels:
            raise UserWarning("Please run search before comparing submodels.")

        if stats not in ["elpd", "mlpd", "gmpd"]:
            raise ValueError(
                "Please select one of the following statistics: 'elpd', 'mlpd', or 'gmpd'."
            )

        if relative_to not in ["reference", "full"]:
            raise ValueError("Please select either 'reference' or 'full' for relative_to.")

        if relative_to == "reference":
            base_elpd = self.reference_model.elpd
            base_elpd_se = self.reference_model.elpd_se
        else:
            base_elpd = self._list_of_submodels[-1].elpd
            base_elpd_se = self._list_of_submodels[-1].elpd_se

        label_terms = []
        performance_info = {stats: [], "se": [], f"{stats}_diff": [], "dse": []}
        for k, submodel in enumerate(self._list_of_submodels):
            if k >= min_model_size:
                performance_info[stats].append(submodel.elpd)
                performance_info[f"{stats}_diff"].append(submodel.elpd - base_elpd)
                performance_info["se"].append(submodel.elpd_se)
                performance_info["dse"].append(self._dse(k, relative_to))

                if submodel.term_names:
                    label_terms.append(submodel.term_names[-1])
                else:
                    label_terms.append("Intercept")

        label_terms.append("reference")
        performance_info[stats].append(base_elpd)
        performance_info[f"{stats}_diff"].append(0)
        performance_info["se"].append(base_elpd_se)
        performance_info["dse"].append(0)  # Standard Error (SE) of reference model is always 0

        if stats in ["mlpd", "gmpd"]:
            performance_info[stats] = np.array(performance_info[stats])
            performance_info[f"{stats}_diff"] = np.array(performance_info[f"{stats}_diff"])
            performance_info["se"] = np.array(performance_info["se"])
            performance_info["dse"] = np.array(performance_info["dse"])

            performance_info[stats] = performance_info[stats] / self._observed_array.shape[0]
            performance_info["se"] = performance_info["se"] / self._observed_array.shape[0]
            performance_info[f"{stats}_diff"] = (
                performance_info[f"{stats}_diff"] / self._observed_array.shape[0]
            )
            performance_info["dse"] = performance_info["dse"] / self._observed_array.shape[0]

            if stats == "gmpd":
                performance_info[stats] = np.exp(performance_info[stats])
                performance_info[f"{stats}_diff"] = np.exp(performance_info[f"{stats}_diff"])
                # delta method
                performance_info["se"] = performance_info["se"] * performance_info[stats]
                performance_info["dse"] = (
                    performance_info["dse"] * performance_info[f"{stats}_diff"]
                )

        summary_df = DataFrame(performance_info, index=label_terms).iloc[::-1]

        if (round_to is not None) and (round_to not in ("None", "none")):
            summary_df = summary_df.round(round_to)

        return summary_df


def _get_base_terms(has_intercept, priors):
    """Extend the model term names to include dispersion terms."""

    base_terms = []
    # add intercept term if present
    if has_intercept:
        base_terms.append("Intercept")

    # add the auxiliary parameters
    if priors:
        aux_params = [f"{str(k)}" for k in priors]
        base_terms += aux_params
    return base_terms


def _check_interactions(term_names, method, require_lower_terms):
    """Check that interaction terms are not included without their main effects."""
    if method == "forward":
        if require_lower_terms:
            missing_terms = set()
            for term_name in term_names:
                if "|" in term_name:
                    missing_terms.update(
                        _missing_fixed_effect_for_group_term(term_name, term_names)
                    )

                fixed_part = _get_fixed_part(term_name)
                if ":" in fixed_part:
                    missing_terms.update(_missing_lower_order_terms(fixed_part, term_names))

            if missing_terms:
                raise ValueError(
                    "Interaction or group-specific terms detected in the model, but the "
                    f"following required lower-order terms are missing: {sorted(missing_terms)}.\n"
                    "Ensure that all required fixed-effect terms are included in the model.\n"
                    "If you are sure that you want to exclude them, set "
                    "require_lower_terms=False to disable this check."
                )


class SubModel:
    """Submodel dataclass.

    Attributes:
        model (bambi.Model): The submodel's associated Bambi model, from which we can
            extract a built pymc model.
        idata (InferenceData): The inference data object of the submodel containing the
            projected posterior draws and log-likelihood.
        loo (float): The optimization loss of the submodel
        size (int): The number of common terms in the model, not including the intercept
        elpd (float): The expected log pointwise p_get_clusterredictive density of the submodel
        elpd_se (float): The standard error of the expected log pointwise predictive
        elpd_dse (float): The standard error of the expected log pointwise predictive difference
            wrt to the reference model
        elpd_i (numpy.ndarray): The log pointwise predictive densities of the submodel
        term_names (list): The names of the terms in the model, including the intercept
        has_intercept (bool): Whether the model has an intercept term
        pareto_k (xarray.DataArray): Pareto k of the importance weights of each observation
    """

    def __init__(
        self, model, idata, loss, size, elpd, elpd_se, elpd_dse, elpd_i, term_names, has_intercept
    ):
        self.model = model
        self.idata = idata
        self.loss = loss
        self.size = size
        self.elpd = elpd
        self.elpd_se = elpd_se
        self.elpd_dse = elpd_dse
        self.elpd_i = elpd_i
        self.term_names = term_names
        self.has_intercept = has_intercept
        self.pareto_k = None

    def __repr__(self) -> str:
        """String representation of the submodel."""
        if self.has_intercept:
            intercept = ["Intercept"]
        else:
            intercept = []

        return f"{intercept + self.term_names}"


class RefModel:
    """Reference model dataclass.

    Attributes:
        model (bambi.Model): The reference Bambi model, from which we can
            extract a built pymc model.
        idata (InferenceData): The inference data object of the reference model containing the
            posterior draws and log-likelihood.
        elpd (float): The expected log pointwise predictive density of the reference model
        elpd_i (float): The log pointwise predictive densities of the reference model
        elpd_se (float): The standard error of the expected log pointwise predictive
        term_names (list): The names of the terms in the model, including the intercept
        has_intercept (bool): Whether the model has an intercept term
    """

    def __init__(self, model, idata, elpd, elpd_se, elpd_i, term_names):
        self.bambi_model = model
        self.idata = idata
        self.size = len(term_names)
        self.elpd = elpd
        self.elpd_se = elpd_se
        self.elpd_i = elpd_i
        self.term_names = term_names

    def __repr__(self) -> str:
        """String representation of the submodel."""
        return f"{self.term_names}"
