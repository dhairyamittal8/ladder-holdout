import numpy as np
import pytest

from ladder_holdout import (
    LadderHoldout,
    commit,
    default_step,
    verify_commitment,
    verify_log,
)


def make(n=1000, k=50, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n)
    return LadderHoldout(labels, step=default_step(n), max_queries=k), labels, rng


def zero_one_losses(pred, labels):
    return (pred != labels).astype(float)


def test_commitment_roundtrip_and_binding():
    labels = np.array([0, 1, 1, 0, 1])
    nonce = b"n" * 16
    d = commit(labels, nonce)
    assert verify_commitment(labels, nonce, d)
    assert not verify_commitment(np.array([0, 1, 1, 0, 0]), nonce, d)
    assert not verify_commitment(labels, b"x" * 16, d)


def test_first_good_query_is_released_rounded():
    h, labels, _ = make()
    score = h.query(zero_one_losses(labels, labels))  # perfect predictor, loss 0
    assert score == pytest.approx(0.0, abs=h.step)
    assert score < 1.0


def test_small_improvements_are_not_released():
    h, labels, rng = make()
    first = h.query(zero_one_losses(1 - labels, labels))  # worst predictor, loss 1
    assert first == 1.0  # not better than 1.0 - step, nothing released
    # A candidate whose loss is only slightly lower than the best released value
    # must not change the released score.
    losses = np.full(len(labels), 1.0)
    losses[: int(len(labels) * h.step / 2)] = 0.0  # improvement < step
    assert h.query(losses) == 1.0


def test_released_score_is_monotone_nonincreasing():
    h, labels, rng = make(k=200)
    prev = 1.0
    for _ in range(200):
        pred = rng.integers(0, 2, size=len(labels))
        s = h.query(zero_one_losses(pred, labels))
        assert s <= prev + 1e-12
        prev = s


def test_budget_enforced():
    h, labels, _ = make(k=3)
    for _ in range(3):
        h.query(np.full(len(labels), 0.5))
    with pytest.raises(RuntimeError):
        h.query(np.full(len(labels), 0.5))


def test_rejects_bad_losses():
    h, labels, _ = make()
    with pytest.raises(ValueError):
        h.query(np.full(len(labels) - 1, 0.5))
    with pytest.raises(ValueError):
        h.query(np.full(len(labels), 1.5))


def test_log_chain_verifies_and_detects_tampering():
    h, labels, rng = make(k=20)
    for _ in range(20):
        h.query(zero_one_losses(rng.integers(0, 2, size=len(labels)), labels))
    log = h.log
    assert verify_log(log)
    tampered = [dict(e) for e in log]
    tampered[5]["released"] = 0.0
    assert not verify_log(tampered)
    dropped = log[:7] + log[8:]
    assert not verify_log(dropped)


def test_thresholdout_answers_with_training_mean_unless_it_disagrees():
    import numpy as np

    from ladder_holdout.ladder import ThresholdoutHoldout, verify_log

    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    th = ThresholdoutHoldout(labels, seed=1, budget=50)
    same = np.full(2000, 0.3)
    assert th.query(same, same) == pytest.approx(0.3)
    assert th.budget_left == 50
    a = th.query(np.full(2000, 0.5), np.full(2000, 0.1))  # training says 0.1, holdout says 0.5: overfit
    assert abs(a - 0.5) < 0.1 and th.budget_left == 49
    assert verify_log(th.log)
