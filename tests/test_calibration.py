import numpy as np
import pytest

from ladder_holdout.calibration import calibration_test, corp_decomposition, one_vs_rest, pav, reliability_curve, spiegelhalter_z


def test_pav_small_example_and_properties():
    assert np.allclose(pav([1, 2, 3], [1, 0, 1]), [0.5, 0.5, 1.0])
    rng = np.random.default_rng(0)
    x = rng.random(500).round(2)  # many ties
    y = (rng.random(500) < x).astype(float)
    f = pav(x, y)
    o = np.argsort(x, kind="mergesort")
    assert (np.diff(f[o]) >= -1e-12).all()
    assert f.mean() == pytest.approx(y.mean())
    for v in np.unique(x):
        assert np.ptp(f[x == v]) == 0  # ties share one value


def test_pav_is_least_squares_among_monotone_fits():
    rng = np.random.default_rng(1)
    x = np.sort(rng.random(40))
    y = (rng.random(40) < x).astype(float)
    f = pav(x, y)
    sse = ((f - y) ** 2).sum()
    for _ in range(300):  # random monotone competitors never do better
        g = np.sort(np.clip(f + rng.normal(0, 0.05, 40), 0, 1))
        assert ((g - y) ** 2).sum() >= sse - 1e-12


@pytest.mark.parametrize("kind", ["brier", "log"])
def test_decomposition_identity_and_detection(kind):
    rng = np.random.default_rng(2)
    x = rng.beta(2, 3, 6000)
    y = (rng.random(6000) < x).astype(float)
    d = corp_decomposition(x, y, kind)
    assert d.score == pytest.approx(d.mcb - d.dsc + d.unc, abs=1e-12)
    assert d.mcb >= 0 and d.dsc >= 0
    bad = corp_decomposition(np.clip(x**2.0, 1e-6, 1), y, kind)
    assert bad.mcb > 5 * d.mcb
    assert bad.dsc == pytest.approx(d.dsc, rel=1e-9)  # a monotone distortion keeps discrimination, only calibration changes
    assert "MCB" in d.text()


def test_calibration_tests():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.05, 0.95, 3000)
    y = (rng.random(3000) < x).astype(float)
    assert calibration_test(x, y, reps=200).p_value > 0.01
    assert calibration_test(np.clip(x * 1.3, 0, 0.99), y, reps=200).p_value < 0.01
    z, p = spiegelhalter_z(x, y)
    assert p > 0.01
    assert spiegelhalter_z(np.clip(x * 1.3, 0, 0.99), y)[1] < 0.001


def test_reliability_curve_and_one_vs_rest():
    rng = np.random.default_rng(4)
    x = rng.uniform(0.1, 0.9, 800).round(2)
    y = (rng.random(800) < x).astype(float)
    r = reliability_curve(x, y, reps=50)
    assert len(r["forecast"]) == len(np.unique(x))
    assert (r["band_lo"] <= r["band_hi"]).all()
    pairs = one_vs_rest(np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]]), np.array([0, 2]))
    assert len(pairs) == 3 and pairs[2][1].tolist() == [0.0, 1.0]
