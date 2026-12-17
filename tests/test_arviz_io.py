import numpy as np
import pandas as pd
import bambi as bmb
import pytest

from kulprit import ProjectionPredictive
from kulprit.projection.arviz_io import get_pps


@pytest.fixture(scope="module", name="rare_category")
def fixture_rare_category():
    """Bernoulli model with a category of 8 observations and a single success."""
    rng = np.random.default_rng(0)
    n = 400
    group = np.where(np.arange(n) < 8, "rare", rng.choice(["a", "b"], size=n))
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(x - 0.5))))
    y[:8] = 0
    y[0] = 1
    data = pd.DataFrame({"y": y, "x": x, "group": group})
    model = bmb.Model("y ~ x + group", data, family="bernoulli")
    idata = model.fit(draws=500, tune=500, chains=2, random_seed=1, progressbar=False)
    model.compute_log_likelihood(idata)
    model.predict(idata, kind="response", inplace=True, random_seed=0)
    return model, idata


def test_pair_log_lik(rare_category):
    """Each pair gets the summed log-likelihood of the draws of its two samples."""
    _, idata = rare_category
    pps, _, _, pair_log_lik, _ = get_pps(idata, "y", 50, None, np.random.default_rng(3))
    num_obs = idata.observed_data["y"].size
    draws = idata.posterior_predictive["y"].values.reshape(-1, num_obs)
    log_lik = idata.log_likelihood["y"].values.reshape(-1, num_obs)
    # the samples of 400 binary observations identify their draws
    draw_of = {draw.tobytes(): s for s, draw in enumerate(draws)}
    for (first, second), value in zip(pps, pair_log_lik):
        expected = log_lik[draw_of[first.tobytes()]] + log_lik[draw_of[second.tobytes()]]
        np.testing.assert_allclose(value, expected)


def test_rare_category_elpd(rare_category):
    """With every term, the submodel's ELPD matches the reference model's (the PSIS of
    the projected draws is 4.6 lower)."""
    model, idata = rare_category
    ppi = ProjectionPredictive(model, idata)
    ppi.project(user_terms=[["x", "group"]])
    assert ppi[0].elpd == pytest.approx(ppi.reference_model.elpd, abs=1)
