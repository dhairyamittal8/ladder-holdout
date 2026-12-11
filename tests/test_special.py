import math

import numpy as np
import pytest

from ladder_holdout import _special as sp

scipy_stats = pytest.importorskip("scipy.stats")


def test_norm_functions_match_scipy():
    x = np.linspace(-8, 8, 161)
    assert np.allclose(sp.norm_cdf(x), scipy_stats.norm.cdf(x), rtol=1e-13, atol=1e-300)
    assert np.allclose(sp.norm_sf(x), scipy_stats.norm.sf(x), rtol=1e-12, atol=1e-300)
    p = np.concatenate([[1e-12, 1e-6, 0.001, 0.0242, 0.0243], np.linspace(0.01, 0.99, 99), [0.9758, 0.999, 1 - 1e-9]])
    assert np.allclose(sp.norm_ppf(p), scipy_stats.norm.ppf(p), rtol=1e-12, atol=1e-12)
    assert sp.norm_ppf(0.0) == -math.inf and sp.norm_ppf(1.0) == math.inf


@pytest.mark.parametrize("df", [1, 2.5, 5, 30, 400])
def test_t_sf_matches_scipy(df):
    for t in (-6.0, -1.3, 0.0, 0.4, 2.0, 7.5):
        assert sp.t_sf(t, df) == pytest.approx(scipy_stats.t.sf(t, df), rel=1e-10, abs=1e-14)


@pytest.mark.parametrize("k", [1, 2, 3, 7, 50])
def test_chi2_sf_matches_scipy(k):
    for x in (0.01, 0.5, 2.0, 9.0, 40.0, 120.0):
        assert sp.chi2_sf(x, k) == pytest.approx(scipy_stats.chi2.sf(x, k), rel=1e-9, abs=1e-15)


def test_logsumexp():
    a = np.array([[1000.0, 1000.0], [-np.inf, 0.0]])
    assert sp.logsumexp(a, axis=1) == pytest.approx([1000 + math.log(2), 0.0])
