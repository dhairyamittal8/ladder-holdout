import math

import numpy as np
import pytest

from ladder_holdout.adapters import (
    holdout_commitment,
    max_log_loss,
    outcome_log_loss,
    scaled_paired_diffs,
    scaled_step,
)
from ladder_holdout.paired_gate import PairedGate


def test_outcome_log_loss_known_values_and_clipping():
    probs = np.array([[0.5, 0.3, 0.2], [0.98, 0.015, 0.005]])
    out = np.array([0, 2])
    ll = outcome_log_loss(probs, out)
    assert ll[0] == pytest.approx(-math.log(0.5))
    assert ll[1] == pytest.approx(max_log_loss())  # 0.005 clipped to 0.01


def test_input_validation():
    good = np.array([[0.5, 0.3, 0.2]])
    with pytest.raises(ValueError):
        outcome_log_loss(good, np.array([3]))
    with pytest.raises(ValueError):
        outcome_log_loss(np.array([[0.5, 0.3, 0.3]]), np.array([0]))
    with pytest.raises(ValueError):
        outcome_log_loss(good, np.array([0, 1]))


def test_scaled_diffs_in_range_and_sign():
    rng = np.random.default_rng(0)
    n = 500
    a = rng.dirichlet([2, 2, 2], size=n)
    b = rng.dirichlet([2, 2, 2], size=n)
    y = rng.integers(0, 3, size=n)
    d = scaled_paired_diffs(a, b, y)
    assert d.min() >= -1 and d.max() <= 1
    assert np.allclose(scaled_paired_diffs(a, a, y), 0.0)
    assert np.allclose(d, -scaled_paired_diffs(b, a, y))


def test_end_to_end_with_gate():
    rng = np.random.default_rng(1)
    n = 20000
    y = rng.integers(0, 3, size=n)
    base = np.full((n, 3), 1 / 3)
    better = base.copy()
    better[np.arange(n), y] += 0.05  # give the true outcome extra mass
    better /= better.sum(axis=1, keepdims=True)
    gate = PairedGate("c" * 64, n, scaled_step(0.004), 5)
    assert gate.query(scaled_paired_diffs(better, base, y)).accepted
    assert not gate.query(scaled_paired_diffs(base, base, y)).accepted


def test_commitment_changes_with_inputs():
    y = np.array([0, 1, 2, 1])
    ids = ["a", "b", "c", "d"]
    nonce = b"n" * 16
    d = holdout_commitment(ids, y, nonce)
    assert d == holdout_commitment(ids, y, nonce)
    assert d != holdout_commitment(ids[::-1], y, nonce)
    assert d != holdout_commitment(ids, np.array([0, 1, 2, 2]), nonce)


def test_binary_paired_diffs_sign_and_range():
    import numpy as np

    from ladder_holdout.adapters import binary_scaled_paired_diffs

    y = np.array([1, 0, 1, 0])
    good = np.array([0.9, 0.1, 0.8, 0.2])
    bad = np.array([0.5, 0.5, 0.5, 0.5])
    d = binary_scaled_paired_diffs(good, bad, y)
    assert (d < 0).all() and d.min() >= -1 and d.max() <= 1
    assert np.allclose(binary_scaled_paired_diffs(bad, bad, y), 0)
