import numpy as np
import pytest

from ladder_holdout import verify_log
from ladder_holdout.paired_gate import PairedGate

N = 5000


def gate(step=0.01, k=10):
    return PairedGate("c" * 64, N, step, k)


def test_accepts_clear_improvement_and_rounds_gain():
    g = gate(step=0.01)
    r = g.query(np.full(N, -0.0349))
    assert r.accepted
    assert r.released_gain == pytest.approx(0.03)  # rounded to a multiple of step


def test_rejects_small_or_negative_improvement_and_releases_zero():
    g = gate(step=0.01)
    for m in (-0.005, 0.0, 0.02):
        r = g.query(np.full(N, m))
        assert not r.accepted
        assert r.released_gain == 0.0


def test_rejections_are_indistinguishable():
    a, b = gate(), gate()
    ra = a.query(np.full(N, -0.009))
    rb = b.query(np.full(N, 0.4))
    assert (ra.accepted, ra.released_gain) == (rb.accepted, rb.released_gain)


def test_budget_and_input_validation():
    g = gate(k=2)
    g.query(np.zeros(N))
    g.query(np.zeros(N))
    with pytest.raises(RuntimeError):
        g.query(np.zeros(N))
    with pytest.raises(ValueError):
        gate().query(np.zeros(N - 1))
    with pytest.raises(ValueError):
        gate().query(np.full(N, 1.5))
    with pytest.raises(ValueError):
        PairedGate("c", N, 0.0, 5)


def test_log_chain_verifies_and_detects_tampering():
    g = gate(k=6)
    rng = np.random.default_rng(0)
    for _ in range(6):
        g.query(rng.normal(0, 0.05, N).clip(-1, 1))
    log = g.log
    # verify_log expects entries with prev/hash chaining over the body.
    assert len(log) == 6 and log[0]["prev"] == "0" * 64
    assert all(log[i]["prev"] == log[i - 1]["hash"] for i in range(1, 6))
    tampered = [dict(e) for e in log]
    tampered[2]["accepted"] = not tampered[2]["accepted"]
    assert verify_log(log)
    assert not verify_log(tampered)


def test_false_accept_rate_near_closed_form():
    from math import erfc, sqrt

    rng = np.random.default_rng(1)
    sigma = 0.05
    step = 3 * sigma / sqrt(N)
    trials = 4000
    hits = 0
    for _ in range(trials):
        g = PairedGate("c" * 64, N, step, 1)
        hits += g.query(rng.normal(0, sigma, N)).accepted
    expected = 0.5 * erfc(3 / sqrt(2))
    assert abs(hits / trials - expected) < 0.006


def test_numpy_scalar_step_is_logged_and_chained():
    """Regression: a numpy float step used to make `accepted` a numpy bool and break the JSON log."""
    import numpy as np

    from ladder_holdout import verify_log
    from ladder_holdout.paired_gate import PairedGate

    gate = PairedGate("c" * 64, n=50, step=np.float64(0.01), max_queries=2)
    res = gate.query(np.full(50, -0.05))
    assert res.accepted is True and isinstance(res.released_gain, float)
    gate.query(np.zeros(50))
    assert verify_log(gate.log)
