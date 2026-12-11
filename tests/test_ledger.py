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


def test_save_load_roundtrip_keeps_secrets_separate_and_detects_edits(tmp_path):
    import json as _json

    from ladder_holdout.eprocess import NullFamily

    led = PrecommitLedger(model_name="m", null=NullFamily.robust(), max_changes=1)
    rng = np.random.default_rng(0)
    for i in range(6):
        start = T0 + timedelta(hours=3 * i)
        led.commit(f"m{i}", rng.dirichlet([3, 2, 2]), starts_at=iso(start), committed_at=iso(start - timedelta(hours=1)))
    for i in range(4):
        led.settle(f"m{i}", int(rng.integers(3)), odds=[2.1, 3.4, 3.6])
    led.note_anchor("test")
    path = tmp_path / "led.json"
    led.save(path)
    pub = path.read_text()
    sec = _json.loads((tmp_path / "led.secrets.json").read_text())
    assert set(sec["pending"]) == {"m4", "m5"}
    assert sec["pending"]["m4"]["nonce"] not in pub  # unrevealed nonces never reach the public file
    back = PrecommitLedger.load(path)
    assert back.head == led.head and np.isclose(back.ep.log_e, led.ep.log_e)
    back.settle("m4", 1, odds=[2.1, 3.4, 3.6])  # the reloaded ledger can reveal from the secrets file
    v = verify_certificate(back.certificate(issued_at=iso(T0 + timedelta(hours=20))))
    assert v.ok, v.problems
    assert v.recomputed["pending"] == 1
    d = _json.loads(pub)
    d["entries"][3]["outcome"] = (d["entries"][3].get("outcome", 0) + 1) % 3
    path.write_text(_json.dumps(d))
    with pytest.raises(ValueError):
        PrecommitLedger.load(path)


def test_ledger_cli_end_to_end(tmp_path, capsys):
    from ladder_holdout.cli import main

    led = str(tmp_path / "book.json")
    assert main(["ledger", "init", led, "--model", "elo", "--null", "robust"]) == 0
    with pytest.raises(SystemExit):
        main(["ledger", "init", led])
    commits = tmp_path / "c.csv"
    commits.write_text("event_id,starts_at,model_h,model_d,model_a\n"
                       "a,2099-01-01T15:00:00+00:00,0.5,0.3,0.2\nb,2099-01-02T15:00:00+00:00,0.2,0.3,0.5\n")
    assert main(["ledger", "commit", led, "--csv", str(commits)]) == 0
    assert main(["ledger", "commit", led, "--event", "c", "--probs", "0.4,0.3,0.3", "--starts-at", "2099-01-03T15:00:00+00:00"]) == 0
    settles = tmp_path / "s.csv"
    settles.write_text("event_id,outcome,odds_h,odds_d,odds_a\na,0,1.9,3.5,4.2\nb,2,4.0,3.4,1.95\n")
    assert main(["ledger", "settle", led, "--csv", str(settles)]) == 0
    assert main(["ledger", "settle", led, "--event", "c", "--outcome", "1", "--odds", "2.5,3.2,2.9"]) == 0
    assert main(["ledger", "anchor", led, "--where", "git commit abc"]) == 0
    assert main(["ledger", "status", led]) == 0
    out = str(tmp_path / "cert.json")
    assert main(["ledger", "certify", led, "--out", out]) == 0
    assert main(["verify", out]) == 0
    text = capsys.readouterr().out
    assert "3 settled, 0 pending" in text and "VALID" in text


def test_timestamps_accept_z_suffix_and_require_a_timezone():
    from ladder_holdout.ledger import _ts

    assert _ts("2026-12-11T15:00:00Z") == _ts("2026-12-11T15:00:00+00:00")
    with pytest.raises(ValueError):
        _ts("2026-12-11T15:00:00")
