import numpy as np
import pytest

from ladder_holdout.audit import audit


def _simulate(n, edge, rng):
    """Bets at fair-ish odds; true win prob = market prob + edge (probability points)."""
    q = rng.uniform(0.3, 0.7, n)
    odds = 1.0 / q * 0.95  # 5% margin
    won = (rng.random(n) < np.clip(q + edge, 0.01, 0.99)).astype(float)
    return odds, won, q


def test_no_edge_records_rarely_look_significant():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(300):
        o, w, q = _simulate(400, 0.0, rng)
        hits += audit(o, w, close_prob=q, reps=200).edge_p_value < 0.05
    assert hits / 300 < 0.09  # nominal 5% (margin makes it conservative)


def test_real_edge_is_detected_with_enough_bets():
    rng = np.random.default_rng(2)
    o, w, q = _simulate(6000, 0.04, rng)
    a = audit(o, w, close_prob=q)
    assert a.edge_p_value < 0.01 and a.clv_mean_log < 0.06


def test_small_sample_positive_roi_is_not_significant():
    o = np.full(30, 2.1)
    w = np.array([1] * 17 + [0] * 13, dtype=float)
    q = np.full(30, 0.47)
    a = audit(o, w, close_prob=q)
    assert a.roi > 0 and a.edge_p_value > 0.05


def test_without_close_prob_no_edge_test():
    a = audit([2.0, 2.0, 2.0], [1, 0, 0])
    assert a.edge_p_value is None and "cannot separate skill from luck" in a.verdict


def test_validation():
    with pytest.raises(ValueError):
        audit([1.0, 2.0], [1, 0])
    with pytest.raises(ValueError):
        audit([2.0, 2.0], [1, 2])
