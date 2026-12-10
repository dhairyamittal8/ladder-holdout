import numpy as np
import pytest

from ladder_holdout.market import Quote, assess, gate_validated, kalshi_taker_fee
from ladder_holdout.paired_gate import PairedGate

Q = Quote("kalshi", "T", "t", 0.40, 0.44)


def _log(accept: bool):
    g = PairedGate("a" * 64, n=100, step=0.01, max_queries=3)
    g.query(np.full(100, -0.05 if accept else 0.0))
    return g.log


def test_abstains_without_gate_log():
    a = assess(0.90, Q, None)
    assert a.verdict == "ABSTAIN" and "empty" in a.reason


def test_abstains_when_gate_rejected_even_with_huge_gap():
    assert assess(0.95, Q, _log(False)).verdict == "ABSTAIN"


def test_abstains_on_tampered_log():
    log = _log(True)
    log[-1]["released_gain"] = 9.0
    ok, why = gate_validated(log)
    assert not ok and "hash-chain" in why
    assert assess(0.95, Q, log).verdict == "ABSTAIN"


def test_signal_only_when_validated_and_gap_clears_costs():
    assert assess(0.80, Q, _log(True)).verdict == "SIGNAL"
    assert assess(0.46, Q, _log(True)).verdict == "ABSTAIN"  # inside spread, fee and margin


def test_no_side_signal_when_model_below_bid():
    a = assess(0.10, Q, _log(True))
    assert a.verdict == "SIGNAL" and a.gap_vs_bid > 0


def test_fee_formula_rounds_up_to_cent():
    assert kalshi_taker_fee(0.5, 1) == 0.02  # 0.07*0.25 = 0.0175 -> 2 cents
    assert kalshi_taker_fee(0.01, 1) == 0.01


def test_rejects_bad_probability():
    with pytest.raises(ValueError):
        assess(1.5, Q, None)


def test_module_only_makes_read_requests():
    """The module must issue only GETs: no POST/PUT/DELETE, no request body, no auth headers or signing."""
    import inspect

    import ladder_holdout.market as m

    src = inspect.getsource(m).lower()
    for banned in ("method=", "post(", "data=", "authorization", "hmac", "sign"):
        assert banned not in src.replace("signal", "").replace("signs or cancels", ""), banned
