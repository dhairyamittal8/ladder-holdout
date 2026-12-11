import math

import numpy as np
import pytest

from ladder_holdout.sharpe import deflated_sharpe, expected_max_sharpe, min_track_record, pbo_cscv, probabilistic_sharpe


def test_expected_max_sharpe_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for n in (10, 100, 1000):
        mc = rng.normal(0, 0.1, (4000, n)).max(axis=1).mean()
        assert expected_max_sharpe(n, 0.01) == pytest.approx(mc, rel=0.05)
    assert expected_max_sharpe(1, 0.01) == 0.0


def test_psr_dsr_and_track_record():
    rng = np.random.default_rng(1)
    good = rng.normal(0.1, 1, 2000)
    assert probabilistic_sharpe(good) > 0.99
    d1 = deflated_sharpe(good, n_trials=1)
    d1000 = deflated_sharpe(good, n_trials=1000)
    assert d1000.dsr < d1.dsr and d1000.benchmark > 0
    assert "deflated" in d1000.text()
    assert min_track_record(good) < 2000
    assert math.isinf(min_track_record(-good))


def test_negative_skew_needs_a_longer_record():
    # Backing heavy favourites: many small wins, rare full losses (negative skew, fat tails). A normal series with
    # the same mean and sd needs fewer bets, so normal-theory confidence would be overstated.
    rng = np.random.default_rng(2)
    bets = np.where(rng.random(20000) < 0.955, 0.09, -1.0)
    sym = rng.normal(0, 1, 20000)
    sym = (sym - sym.mean()) / sym.std() * bets.std() + bets.mean()
    assert bets.mean() > 0
    assert min_track_record(bets) > 1.5 * min_track_record(sym)


def test_pbo_noise_vs_real_skill():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1, (1600, 50))
    r0 = pbo_cscv(noise, n_blocks=10)
    assert 0.3 < r0.pbo < 0.75
    skill = noise.copy()
    skill[:, 7] += 0.25
    r1 = pbo_cscv(skill, n_blocks=10)
    assert r1.pbo < 0.05
    assert r1.n_splits == math.comb(10, 5)
    with pytest.raises(ValueError):
        pbo_cscv(noise, n_blocks=7)
