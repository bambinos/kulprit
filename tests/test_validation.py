"""Tests of the validated search."""

# pylint: disable=protected-access,redefined-outer-name
import numpy as np
import pandas as pd
import pytest
import bambi as bmb

from kulprit import ProjectionPredictive
from kulprit.projection.validation import difference_estimate, subsampled_se


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    data["y"] = data["a"] + 0.3 * data["b"] + rng.normal(size=60)
    model = bmb.Model("y ~ a + b + c", data)
    idata = model.fit(draws=250, tune=250, chains=2, random_seed=1, progressbar=False)
    model.compute_log_likelihood(idata)
    model.predict(idata, kind="response", inplace=True, random_seed=0)
    return model, idata


def projected(fitted, **kwargs):
    ppi = ProjectionPredictive(*fitted)
    ppi.project(**kwargs)
    return ppi


def elpds(ppi):
    return np.array([submodel.elpd for submodel in ppi])


def test_repeat(fitted):
    """Repeated calls give the same result; another seed does not."""
    ppi = projected(fitted)
    ppi.validate(nloo=20)
    first = elpds(ppi)
    ppi.validate(nloo=20)
    np.testing.assert_array_equal(elpds(ppi), first)
    ppi.validate(nloo=20, random_seed=1)
    assert not np.allclose(elpds(ppi), first)


def test_no_weights(fitted):
    """Without Dirichlet weights and with every fold, nothing is random."""
    ppi = projected(fitted)
    ppi.validate(alpha=np.inf)
    first = elpds(ppi)
    ppi.validate(alpha=np.inf, random_seed=1)
    np.testing.assert_allclose(elpds(ppi), first)
    assert sorted(ppi._fold_paths) == list(range(60))


def test_keeps_path(fitted):
    """The submodels keep the full-data path; the fold paths grow one term at a time."""
    ppi = projected(fitted)
    path = [submodel.term_names for submodel in ppi]
    ppi.validate(nloo=10)
    assert [submodel.term_names for submodel in ppi] == path
    for fold_path in ppi._fold_paths.values():
        assert [len(terms) for terms in fold_path] == list(range(len(path)))
        assert all(set(a) < set(b) for a, b in zip(fold_path, fold_path[1:]))


def test_obs_elpd(fitted):
    """The ELPD of one observation matches the pointwise PSIS-LOO-CV."""
    ppi = projected(fitted)
    pointwise = np.ravel(ppi._project(["a"], clusters=False).elpd_i)
    for obs in (0, 17, 59):
        np.testing.assert_allclose(ppi._project(["a"], clusters=False, obs=obs), pointwise[obs])


def test_needs_forward(fitted):
    ppi = projected(fitted, user_terms=[["a"], ["a", "b"]])
    with pytest.raises(ValueError, match="forward search"):
        ppi.validate()


def test_difference_estimate():
    rng = np.random.default_rng(0)
    fast = rng.normal(size=(2, 30))
    folds = np.array([3, 8, 21])
    values = fast[:, folds] + rng.normal(size=(2, 3))
    elpd_i = difference_estimate(fast, values, folds)
    np.testing.assert_array_equal(elpd_i[:, folds], values)
    np.testing.assert_allclose(
        elpd_i.sum(axis=1), fast.sum(axis=1) + 30 * (values - fast[:, folds]).mean(axis=1)
    )


def test_subsampled_se():
    """With every observation as a fold, it is the usual standard error."""
    rng = np.random.default_rng(0)
    approx = rng.normal(size=40)
    values = approx + rng.normal(scale=0.1, size=40)
    folds = np.arange(40)
    np.testing.assert_allclose(subsampled_se(approx, values, folds), np.sqrt(40 * np.var(values)))
    # with fewer folds the subsampling adds to it
    folds = np.arange(0, 40, 4)
    assert subsampled_se(approx, values[folds], folds) > np.sqrt(40 * np.var(values))
