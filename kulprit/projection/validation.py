"""Validated search: PSIS-LOO-CV with the search repeated in each fold, as in projpred."""

import numpy as np
from scipy.special import logsumexp
from xarray import DataArray

from kulprit.projection.search_strategies import _get_candidates


def fold_weights(num_obs, obs, alpha, rng):
    """Observation weights of the search of fold ``obs``: ``n`` times a Dirichlet(alpha)
    draw (ones if ``alpha`` is infinite), with the weight of ``obs`` set to zero."""
    if np.isfinite(alpha):
        gamma = rng.gamma(alpha, size=num_obs)
        weights = num_obs * gamma / gamma.sum()
    else:
        weights = np.ones(num_obs)
    weights[obs] = 0.0
    return weights


def loo_log_weights(log_lik):
    """PSIS-LOO log weights of the draws, with shape ``(draws, observations)``."""
    log_weights, _ = DataArray(log_lik, dims=["draw", "obs"]).azstats.psislw(dim="draw")
    return log_weights.transpose("draw", "obs").values


def draw_weights(log_lik, log_weights, obs_weights):
    """Weights of the reference draws in a fold.

    The PSIS-LOO weights of the left-out observation, moved to first order toward the
    posterior given the observation weights (projpred's ``perturb_refmodel``).

    Parameters
    ----------
    log_lik : array_like
        Reference log-likelihood, with shape ``(draws, observations)``.
    log_weights : array_like
        The PSIS-LOO log weights of the left-out observation, with shape ``(draws,)``.
    obs_weights : array_like
        The observation weights of the fold, zero for the left-out observation.
    """
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    shift = obs_weights - 1
    shift[obs_weights == 0] = 0.0
    change = log_lik @ shift
    weights = np.clip(weights * (1 + change - weights @ change), 0, None)
    return weights / weights.sum()


def cluster_targets(samples, labels, weights):
    """The cluster representatives and weights of a fold.

    The representative of a cluster is the member closest to the weighted mean of its
    members, and its weight is the summed weight of its members.
    """
    num_clusters = labels.max() + 1
    targets = []
    cluster_weights = np.zeros(num_clusters)
    for cluster in range(num_clusters):
        members = np.flatnonzero(labels == cluster)
        member_weights = weights[members]
        cluster_weights[cluster] = member_weights.sum()
        if cluster_weights[cluster] > 0:
            center = member_weights @ samples[members] / cluster_weights[cluster]
        else:
            center = samples[members].mean(axis=0)
        closest = np.argmin(np.linalg.norm(samples[members] - center, axis=1))
        targets.append(samples[members[closest]])
    return targets, cluster_weights / cluster_weights.sum()


def obs_elpd(log_lik, pair_log_lik):
    """PSIS-LOO ELPD of one observation from the log-likelihood of the projected draws and
    the summed reference log-likelihood of their two draws, as ``compute_loo``."""
    log_weights = loo_log_weights(pair_log_lik[:, None])[:, 0]
    return logsumexp(log_lik + log_weights) - logsumexp(log_weights)


def fold_path(project, ref_terms, max_terms, require_lower_terms):
    """Forward search on the cluster representatives, returning the terms of each size."""
    path = [[]]
    while len(path[-1]) < max_terms:
        candidates = _get_candidates(path[-1], ref_terms, require_lower_terms)
        losses = [project(candidate, clusters=True).loss for candidate in candidates]
        path.append(candidates[int(np.argmin(losses))])
    return path


def difference_estimate(fast_elpd_i, fold_elpd_i, folds):
    """Pointwise ELPD from the validated folds and the fast estimate of the others.

    For an observation that is not a fold, the fast estimate is shifted by the mean
    difference of the folds, so the sum is the difference estimator of Magnusson et al.
    (2020).

    Parameters
    ----------
    fast_elpd_i : array_like
        Pointwise ELPD of the full-data path, with shape ``(sizes, observations)``.
    fold_elpd_i : array_like
        Pointwise ELPD of the folds, with shape ``(sizes, folds)``.
    folds : array_like
        The left-out observation of each fold.
    """
    difference = fold_elpd_i - fast_elpd_i[:, folds]
    elpd_i = fast_elpd_i + difference.mean(axis=1, keepdims=True)
    elpd_i[:, folds] = fold_elpd_i
    return elpd_i


def subsampled_se(approx, values, folds):
    """Standard error of the difference estimator of a sum, including the uncertainty of
    subsampling (Magnusson et al., 2020), as projpred's ``.srs_diff_est_w``.

    Parameters
    ----------
    approx : array_like
        The fast estimate of every observation, with shape ``(observations,)``.
    values : array_like
        The validated value of each fold, with shape ``(folds,)``.
    folds : array_like
        The left-out observation of each fold.
    """
    num_obs, num_folds = approx.size, values.size
    # a common offset would make the sums of squares cancel
    shift = approx.mean()
    approx = approx - shift
    values = values - shift
    approx_folds = approx[folds]
    error = values - approx_folds
    total_approx = approx.sum()
    total_error = num_obs * error.mean()
    total = total_approx + total_error
    # variance of the estimate of the sum, from subsampling
    var_total = num_obs**2 * (1 - num_folds / num_obs) * error.var(ddof=1) / num_folds
    # variance of the observations, which gives the usual standard error
    var_obs = (
        (approx**2).sum()
        + num_obs * np.mean(error * (values + approx_folds))
        - (total_error**2 - var_total + 2 * total_approx * total - total_approx**2) / num_obs
    )
    return float(np.sqrt(var_total + var_obs))
