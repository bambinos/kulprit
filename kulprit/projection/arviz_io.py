"""Functions to interact with InferenceData objects"""

import warnings
import numpy as np
from sklearn.cluster import KMeans
from arviz_base import extract, from_dict
from arviz_stats import loo


def get_observed_data(idata, response_name):
    """Extract the observed data from the reference model."""
    return idata.observed_data, idata.observed_data.get(response_name).values


def get_new_datatree(posterior, observed_data, log_likelihood):
    return from_dict(
        {"posterior": posterior, "observed_data": observed_data, "log_likelihood": log_likelihood}
    )


def get_pps(idata, response_name, num_samples, num_clusters, rng):
    """Extract posterior predictive samples from the reference model.

    Returns
    -------
    pps_tuple : list of tuple
        Pairs of samples, ``(pps[i], pps[i - 1])``, for the projected posterior.
    ppc : list
        Samples or cluster representatives for the search.
    weights : array_like or int
        Weights of the cluster representatives, or 1 without clusters.
    pair_log_lik : array_like
        For each pair, the sum of the reference log-likelihoods of the draws of its two
        samples, with shape ``(num_samples, *observations)``.
    clusters : tuple of array_like
        The samples the search draws from, their reference log-likelihoods and their cluster
        labels (each sample is its own cluster without clustering). Used by the validated
        search.
    """
    if num_clusters is not None:
        if num_clusters <= 0:
            raise ValueError("The number of clusters must be positive.")

        if num_clusters > num_samples:
            warnings.warn(
                "The number of clusters is larger than the number of samples. "
                "Setting the number of cluster to the number of samples."
            )
            num_clusters = num_samples

    total_num_samples = idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]
    samples = extract(
        idata,
        group="posterior_predictive",
        var_names=[response_name],
        num_samples=total_num_samples,
        random_seed=rng,
    )
    pps = samples.values.T
    log_lik = extract(idata, group="log_likelihood", var_names=[response_name])
    log_lik = log_lik.sel(sample=samples["sample"]).values.T

    num_samples = min(num_samples, total_num_samples)

    pps_tuple = [(pps[i], pps[i - 1]) for i in range(0, num_samples)]
    pair_log_lik = np.array([log_lik[i] + log_lik[i - 1] for i in range(0, num_samples)])

    if num_clusters is None:
        ppc = pps[:num_samples]
        weights = 1
        clusters = (ppc, log_lik[:num_samples], np.arange(num_samples))
    else:
        ppc, weights, labels = _get_clusters(pps, num_clusters)
        clusters = (pps, log_lik, labels)

    return pps_tuple, ppc, weights, pair_log_lik, clusters


def compute_loo(submodel, refmodel, response_name, pair_log_lik):
    """Compute the PSIS-LOO-CV of a submodel and store it in the submodel.

    The importance ratios come from the reference model: a projected draw is not a posterior
    draw given the observations, but it is fitted to samples from two reference draws, so
    its ratio is the product of theirs.

    Parameters
    ----------
    submodel : SubModel
        The submodel, with the projected posterior and its log-likelihood.
    refmodel : RefModel
        The reference model.
    response_name : str
        The name of the response.
    pair_log_lik : array_like
        For each projected draw, the summed log-likelihood of its two reference draws, with
        shape ``(draws, *observations)``, from ``get_pps``.
    """
    log_lik = submodel.idata.log_likelihood[response_name]
    log_weights, pareto_k = log_lik.copy(data=pair_log_lik[None]).azstats.psislw(
        dim=["chain", "draw"]
    )
    elpd = loo(submodel.idata, pointwise=True, log_weights=log_weights, pareto_k=pareto_k)
    submodel.elpd = elpd.elpd
    submodel.elpd_se = elpd.se
    submodel.elpd_i = elpd.elpd_i
    submodel.pareto_k = elpd.pareto_k
    n_obs = len(elpd.elpd_i)
    submodel.elpd_dse = np.sqrt(n_obs * np.var(elpd.elpd_i - refmodel.elpd_i)).item()


def check_idata(idata, model, rng):
    # check compatibility between model and idata
    if not model.response_term.name == list(idata.observed_data.data_vars.variables)[0]:
        raise UserWarning("Incompatible model and inference data.")

    # check if we have the log_likelihood group
    if "log_likelihood" not in idata.children:
        warnings.warn(
            "log_likelihood group is missing from idata, it will be computed.\n"
            "To avoid this message, please compute the log likelihood with\n"
            "model.compute_log_likelihood(idata)"
        )
        model.compute_log_likelihood(idata)

    # check if we have the posterior_predictive group
    if "posterior_predictive" not in idata.children:
        model.predict(idata, kind="response", inplace=True, random_seed=rng)

    return idata


def _get_clusters(pps, num_clusters):
    """Get clusters of posterior predictive samples."""
    kmeans = KMeans(n_clusters=num_clusters, random_state=0).fit(pps)
    labels = kmeans.labels_

    representatives = []
    weights = np.zeros(num_clusters)
    for cluster_id in range(num_clusters):
        cluster_points = pps[labels == cluster_id]
        cluster_indices = np.where(labels == cluster_id)[0]

        centroid = kmeans.cluster_centers_[cluster_id]
        closest_index = cluster_indices[
            np.argmin(np.linalg.norm(cluster_points - centroid, axis=1))
        ]
        representatives.append(pps[closest_index])
        weights[cluster_id] = len(cluster_indices)

    weights /= weights.sum()

    return representatives, weights, labels
