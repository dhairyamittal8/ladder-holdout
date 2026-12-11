import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ladder_holdout.eprocess import NullFamily
from ladder_holdout.ledger import PrecommitLedger, forecast_digest, verify_certificate

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def iso(dt):
    return dt.isoformat()


def build(n=60, seed=0, null=None):
    rng = np.random.default_rng(seed)
    led = PrecommitLedger("demo", null=null or NullFamily.power(0.9, 1.2, 7))
    events = []
    for i in range(n):
        start = T0 + timedelta(hours=3 * i)
        fair = rng.dirichlet([3, 2, 2])
        odds = 1 / (fair * 1.05)
        p = 0.7 * fair + 0.3 * rng.dirichlet([3, 2, 2])
        led.commit(f"m{i}", p, starts_at=iso(start), committed_at=iso(start - timedelta(hours=1)))
        y = int(rng.choice(3, p=fair))
        events.append((f"m{i}", y, odds))
    for eid, y, odds in events:
        led.settle(eid, y, odds=odds)
    return led


def test_round_trip_certificate_verifies_and_matches_claim():
    led = build()
    cert = led.certificate(issued_at=iso(T0 + timedelta(days=30)))
    v = verify_certificate(json.loads(json.dumps(cert)))
    assert v.ok, v.problems
    assert v.recomputed["events"] == 60
    assert v.recomputed["log_e"] == pytest.approx(cert["claimed"]["log_e"])
    assert "VALID" in v.text()


def test_commit_must_precede_start_and_be_unique():
    led = PrecommitLedger()
    with pytest.raises(ValueError):
        led.commit("a", [0.5, 0.5], starts_at=iso(T0), committed_at=iso(T0 + timedelta(minutes=1)))
    led.commit("a", [0.5, 0.5], starts_at=iso(T0), committed_at=iso(T0 - timedelta(minutes=1)))
    with pytest.raises(ValueError):
        led.commit("a", [0.6, 0.4], starts_at=iso(T0), committed_at=iso(T0 - timedelta(minutes=1)))
    with pytest.raises(ValueError):
        led.commit("b", [0.5, 0.6], starts_at=iso(T0))
    with pytest.raises(ValueError):
        led.commit("c", [0.5, 0.5], starts_at="2026-12-01T10:00:00")  # naive timestamp


def test_reveal_must_match_commitment():
    led = PrecommitLedger()
    r = led.commit("a", [0.7, 0.3], starts_at=iso(T0), committed_at=iso(T0 - timedelta(hours=1)))
    assert r.digest == forecast_digest("a", [0.7, 0.3], r.nonce_hex)
    with pytest.raises(ValueError):
        led.settle("a", 1, market_probs=[0.5, 0.5], probs=[0.6, 0.4], nonce_hex=r.nonce_hex)
    led.settle("a", 1, market_probs=[0.5, 0.5])
    with pytest.raises(ValueError):
        led.settle("a", 1, market_probs=[0.5, 0.5])


def test_tampering_is_detected():
    cert = build(20).certificate(issued_at=iso(T0 + timedelta(days=30)))
    bad = copy.deepcopy(cert)
    settle = next(e for e in bad["entries"] if e["kind"] == "settle")
    settle["outcome"] = (settle["outcome"] + 1) % 3
    assert not verify_certificate(bad).ok


def test_rewriting_a_forecast_and_rehashing_is_detected():
    cert = build(20).certificate(issued_at=iso(T0 + timedelta(days=30)))
    bad = copy.deepcopy(cert)
    # Forge: change a revealed forecast and recompute every hash so the chain is internally consistent.
    import hashlib

    for e in bad["entries"]:
        if e["kind"] == "settle":
            e["probs"] = [0.98, 0.01, 0.01] if e["outcome"] == 0 else e["probs"]
    head = "0" * 64
    for e in bad["entries"]:
        e["prev"] = head
        body = {k: v for k, v in e.items() if k != "hash"}
        e["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        head = e["hash"]
    bad["head"] = head
    v = verify_certificate(bad)
    assert not v.ok and any("does not match commitment" in p for p in v.problems)


def test_dropping_a_losing_event_is_detected():
    led = PrecommitLedger(null=NullFamily.point())
    led.commit("win", [0.9, 0.1], starts_at=iso(T0), committed_at=iso(T0 - timedelta(hours=1)))
    led.commit("loss", [0.9, 0.1], starts_at=iso(T0 + timedelta(hours=1)), committed_at=iso(T0 - timedelta(hours=1)))
    led.settle("win", 0, market_probs=[0.5, 0.5])
    early = verify_certificate(led.certificate(issued_at=iso(T0 + timedelta(hours=5))))
    assert early.ok and early.recomputed["pending"] == 1
    late = verify_certificate(led.certificate(issued_at=iso(T0 + timedelta(days=10))))
    assert not late.ok and any("never settled" in p for p in late.problems)


def test_settlement_order_cannot_be_gamed():
    led_a = build(40, seed=4)
    cert = led_a.certificate(issued_at=iso(T0 + timedelta(days=30)))
    v1 = verify_certificate(cert)
    # Same events, settled in reverse order: final e-value identical, and the verifier uses canonical order for the path.
    rng = np.random.default_rng(4)
    led_b = PrecommitLedger("demo", null=NullFamily.power(0.9, 1.2, 7))
    ev = []
    for i in range(40):
        start = T0 + timedelta(hours=3 * i)
        fair = rng.dirichlet([3, 2, 2])
        odds = 1 / (fair * 1.05)
        p = 0.7 * fair + 0.3 * rng.dirichlet([3, 2, 2])
        led_b.commit(f"m{i}", p, starts_at=iso(start), committed_at=iso(start - timedelta(hours=1)))
        ev.append((f"m{i}", int(rng.choice(3, p=fair)), odds))
    for eid, y, odds in reversed(ev):
        led_b.settle(eid, y, odds=odds)
    v2 = verify_certificate(led_b.certificate(issued_at=iso(T0 + timedelta(days=30))))
    assert v2.ok
    assert v2.recomputed["log_e"] == pytest.approx(v1.recomputed["log_e"])
    assert v2.recomputed["max_log_e"] == pytest.approx(v1.recomputed["max_log_e"])


def test_anchor_entries_are_allowed():
    led = build(5)
    h = led.anchor()
    led.note_anchor("git commit abc123 on GitHub", at=iso(T0 + timedelta(days=1)))
    assert led.entries[-1]["anchored_head"] == h
    assert verify_certificate(led.certificate(issued_at=iso(T0 + timedelta(days=2)))).ok


def test_anchors_make_commit_times_checkable():
    led = PrecommitLedger(null=NullFamily.point())
    led.commit("a", [0.6, 0.4], starts_at=iso(T0 + timedelta(hours=2)), committed_at=iso(T0))
    led.note_anchor("pushed git commit", at=iso(T0 + timedelta(hours=1)))  # published before "a" starts
    led.commit("b", [0.6, 0.4], starts_at=iso(T0 + timedelta(hours=3)), committed_at=iso(T0 + timedelta(hours=2, minutes=30)))
    led.settle("a", 0, market_probs=[0.5, 0.5])
    led.settle("b", 0, market_probs=[0.5, 0.5])
    cert = led.certificate(issued_at=iso(T0 + timedelta(days=1)))
    v = verify_certificate(cert)
    assert v.ok and v.recomputed["anchored_commits"] == 1 and len(v.recomputed["anchors"]) == 1
    strict = verify_certificate(cert, require_anchors=True)
    assert not strict.ok and any("not anchored" in p for p in strict.problems)
    led.note_anchor("late anchor", at=iso(T0 + timedelta(hours=5)))  # after "b" started: does not help "b"
    assert not verify_certificate(led.certificate(issued_at=iso(T0 + timedelta(days=1))), require_anchors=True).ok
