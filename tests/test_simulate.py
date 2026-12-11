import math

import numpy as np
import pytest

from ladder_holdout.eprocess import devig
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, outcome_probs, simulate_league, true_gain


def test_outcome_probs_known_case():
    p = outcome_probs(np.array([1.5]), np.array([1.5]))[0]
    assert p.sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx(p[2])
    assert p[1] == pytest.approx(sum((math.exp(-1.5) * 1.5**k / math.factorial(k)) ** 2 for k in range(40)), abs=1e-6)


def test_league_looks_like_football():
    lg = simulate_league(20, 3, seed=0)
    assert len(lg.y) == 3 * 380
    rates = np.bincount(lg.y, minlength=3) / len(lg.y)
    assert 0.38 < rates[0] < 0.52 and 0.18 < rates[1] < 0.33
    assert np.allclose(lg.true_probs.sum(1), 1)
    assert (lg.home != lg.away).all()


def test_market_margin_and_power_devig_recovers_fair():
    lg = simulate_league(10, 1, seed=1)
    odds, fair = market_odds(lg.true_probs, margin=0.05, longshot_theta=1.12)
    assert np.allclose((1 / odds).sum(1), 1.05)
    assert np.allclose(devig(odds, "power", 1.12), fair)


def test_true_gain_sign():
    lg = simulate_league(20, 2, seed=2)
    _, fair = market_odds(lg.true_probs, noise_sd=0.2)
    sharp = noisy_forecast(lg.true_probs, 0.05, seed=3)
    blunt = noisy_forecast(lg.true_probs, 0.4, seed=4)
    assert true_gain(sharp, fair, lg.true_probs).mean() > 0 > true_gain(blunt, fair, lg.true_probs).mean()
    assert true_gain(lg.true_probs, fair, lg.true_probs).min() >= -1e-12  # truth never loses in expectation (Gibbs)
    y = draw_outcomes(lg.true_probs, seed=5)
    assert y.min() >= 0 and y.max() <= 2
