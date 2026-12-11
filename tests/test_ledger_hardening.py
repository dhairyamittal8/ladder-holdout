"""The verifier's clock, prices locked in before the event, and certificates that are malformed or forged."""
import copy
import hashlib
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ladder_holdout.eprocess import NullFamily
from ladder_holdout.ledger import PrecommitLedger, verify_certificate

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def iso(dt):
    return dt.isoformat()


def rehash(cert):
    head = "0" * 64
    for e in cert["entries"]:
        e["prev"] = head
        body = {k: v for k, v in e.items() if k != "hash"}
        e["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        head = e["hash"]
    cert["head"] = head
    return cert


def two_events(price_at_commit: bool):
    led = PrecommitLedger(null=NullFamily.point())
    kw = {"odds": [1.8, 2.1]} if price_at_commit else {}
    led.commit("a", [0.7, 0.3], starts_at=iso(T0), committed_at=iso(T0 - timedelta(hours=1)), **kw)
    led.commit("b", [0.6, 0.4], starts_at=iso(T0 + timedelta(days=1)), committed_at=iso(T0 - timedelta(hours=1)), **kw)
    return led


def test_backdated_issue_time_does_not_hide_a_dropped_loser():
    led = PrecommitLedger(null=NullFamily.point())
    for i, eid in enumerate(["loss", "win1", "win2"]):
        start = T0 + timedelta(days=5 * i)
        led.commit(eid, [0.9, 0.1], starts_at=iso(start), committed_at=iso(start - timedelta(hours=1)))
    led.settle("win1", 0, market_probs=[0.5, 0.5])
    led.settle("win2", 0, market_probs=[0.5, 0.5])
    # The producer claims the certificate was issued an hour after the loser started, inside the grace period...
    cert = led.certificate(issued_at=iso(T0 + timedelta(hours=1)))
    v = verify_certificate(cert)
    # ...but settled events that started ten days later show the producer was active well after the loser finished.
    assert not v.ok and any("never settled" in p for p in v.problems)


def test_verifier_clock_catches_a_dropped_last_event():
    led = PrecommitLedger(null=NullFamily.point())
    led.commit("win", [0.9, 0.1], starts_at=iso(T0), committed_at=iso(T0 - timedelta(hours=1)))
    led.commit("loss", [0.9, 0.1], starts_at=iso(T0 + timedelta(hours=1)), committed_at=iso(T0 - timedelta(hours=1)))
    led.settle("win", 0, market_probs=[0.5, 0.5])
    cert = led.certificate(issued_at=iso(T0 + timedelta(hours=5)))
    assert verify_certificate(cert).ok  # on the producer's word alone the loser is still in its grace period
    v = verify_certificate(cert, as_of=iso(T0 + timedelta(days=30)))
    assert not v.ok and any("never settled" in p for p in v.problems)
    assert v.recomputed["checked_as_of"].startswith("2026-12-31")


def test_price_locked_at_commit_is_used_and_cannot_be_changed():
    led = two_events(price_at_commit=True)
    with pytest.raises(ValueError, match="locked in"):
        led.settle("a", 0, odds=[1.5, 2.9])
    led.settle("a", 0)  # no price needed: the committed one is used
    led.settle("b", 1, odds=[1.8, 2.1])  # repeating the same price is fine
    v = verify_certificate(led.certificate(issued_at=iso(T0 + timedelta(days=2))), require_committed_prices=True)
    assert v.ok, v.problems
    assert v.recomputed["committed_prices"] == 2
    settle = next(e for e in led.entries if e["kind"] == "settle")
    assert "odds" not in settle  # the price lives in the commit entry only


def test_settle_time_prices_are_counted_and_can_be_required():
    led = two_events(price_at_commit=False)
    led.settle("a", 0, odds=[1.8, 2.1])
    led.settle("b", 1, odds=[1.8, 2.1])
    cert = led.certificate(issued_at=iso(T0 + timedelta(days=2)))
    assert verify_certificate(cert).recomputed["committed_prices"] == 0
    strict = verify_certificate(cert, require_committed_prices=True)
    assert not strict.ok and any("only at settlement" in p for p in strict.problems)


def test_forged_settlement_price_is_rejected():
    led = two_events(price_at_commit=True)
    led.settle("a", 0)
    led.settle("b", 1)
    bad = copy.deepcopy(led.certificate(issued_at=iso(T0 + timedelta(days=2))))
    s = next(e for e in bad["entries"] if e["kind"] == "settle")
    s["odds"] = [1.2, 6.0]  # a worse market after the fact, rehashed so the chain itself is consistent
    v = verify_certificate(rehash(bad))
    assert not v.ok and any("different price" in p for p in v.problems)


@pytest.mark.parametrize("mutate", [
    lambda c: next(e for e in c["entries"] if e["kind"] == "settle").__setitem__("outcome", 7),
    lambda c: next(e for e in c["entries"] if e["kind"] == "settle").__setitem__("outcome", "1"),
    lambda c: next(e for e in c["entries"] if e["kind"] == "settle").pop("odds"),
    lambda c: next(e for e in c["entries"] if e["kind"] == "settle").__setitem__("odds", [0.5, "x"]),
    lambda c: next(e for e in c["entries"] if e["kind"] == "commit").__setitem__("starts_at", "yesterday"),
    lambda c: c["entries"][0].__setitem__("null", {"bogus": 1}),
])
def test_malformed_certificates_are_invalid_not_crashes(mutate):
    led = two_events(price_at_commit=False)
    led.settle("a", 0, odds=[1.8, 2.1])
    led.settle("b", 1, odds=[1.8, 2.1])
    bad = copy.deepcopy(led.certificate(issued_at=iso(T0 + timedelta(days=2))))
    mutate(bad)
    v = verify_certificate(rehash(bad))
    assert not v.ok and v.problems


def test_garbage_inputs_are_invalid():
    assert not verify_certificate([]).ok
    assert not verify_certificate({"entries": "nope"}).ok
    assert not verify_certificate({"entries": [{"kind": "genesis"}]}).ok


def test_settle_needs_both_or_neither_of_probs_and_nonce():
    led = two_events(price_at_commit=False)
    with pytest.raises(ValueError, match="both"):
        led.settle("a", 0, odds=[1.8, 2.1], probs=[0.7, 0.3])
    with pytest.raises(ValueError, match="outcome"):
        led.settle("a", 2, odds=[1.8, 2.1])
    with pytest.raises(ValueError, match="odds"):
        led.settle("a", 0, odds=[1.8, 2.1, 3.0])


def test_commit_rejects_a_bad_price():
    led = PrecommitLedger(null=NullFamily.point())
    with pytest.raises(ValueError):
        led.commit("a", [0.5, 0.5], starts_at=iso(T0), committed_at=iso(T0 - timedelta(hours=1)), odds=[0.9, 2.0])
    with pytest.raises(ValueError):
        led.commit("a", [0.5, 0.5], starts_at=iso(T0), committed_at=iso(T0 - timedelta(hours=1)),
                   odds=[2.0, 2.0], market_probs=[0.5, 0.5])


def test_locked_prices_survive_save_and_load(tmp_path):
    led = two_events(price_at_commit=True)
    led.settle("a", 0)
    path = tmp_path / "l.json"
    led.save(path)
    back = PrecommitLedger.load(path)
    assert back.head == led.head
    back.settle("b", 1)
    assert verify_certificate(back.certificate(issued_at=iso(T0 + timedelta(days=2))), require_committed_prices=True).ok


def test_cli_verify_reports_malformed_json(tmp_path):
    from ladder_holdout.cli import run_verify

    p = tmp_path / "c.json"
    p.write_text("{not json")
    ok, text = run_verify(str(p))
    assert not ok and "INVALID" in text


def test_betting_cs_flags_an_empty_intersection_and_keeps_a_valid_interval():

    from ladder_holdout.eprocess import BettingCS, betting_cs_batch

    x = np.concatenate([np.full(400, 0.8), np.full(400, -0.8)])  # the mean jumps: no constant mean fits
    cs = BettingCS(alpha=0.05)
    for v in x:
        cs.update(v)
        lo, hi = cs.interval
        assert lo <= hi
    assert cs.empty
    b = betting_cs_batch(x[None, :], alpha=0.05)
    assert b[0, 0] <= b[0, 1]
    steady = BettingCS(alpha=0.05)
    for v in np.random.default_rng(0).uniform(-0.5, 0.7, 500):
        steady.update(v)
    assert not steady.empty


def test_empty_and_tiny_inputs_give_clear_errors():

    from ladder_holdout.eprocess import KellyWealthEProcess, MarketEProcess, bet_log_eprocess
    from ladder_holdout.referee import referee

    ep = MarketEProcess(null=NullFamily.point())
    assert len(ep.run(np.zeros((0, 2)), [], market_probs=np.zeros((0, 2)))) == 0 and ep.t == 0
    assert len(KellyWealthEProcess().run(np.zeros((0, 2)), [], np.zeros((0, 2)))) == 0
    with pytest.raises(ValueError, match="at least one"):
        bet_log_eprocess([], [])
    with pytest.raises(ValueError, match="at least three"):
        referee([[0.5, 0.5]], [0], odds=[[2.0, 2.0]])
    with pytest.raises(ValueError, match="unknown null"):
        referee([[0.5, 0.5]] * 3, [0, 1, 0], odds=[[2.0, 2.0]] * 3, null="powr")


def test_cli_locks_odds_at_commit_and_verifier_can_require_it(tmp_path, capsys):
    from ladder_holdout.cli import main

    led = str(tmp_path / "book.json")
    assert main(["ledger", "init", led, "--null", "power"]) == 0
    c = tmp_path / "c.csv"
    c.write_text("event_id,starts_at,model_h,model_d,model_a,odds_h,odds_d,odds_a\n"
                 "a,2099-01-01T15:00:00+00:00,0.5,0.3,0.2,1.9,3.5,4.2\nb,2099-01-02T15:00:00+00:00,0.2,0.3,0.5,4.0,3.4,1.95\n")
    assert main(["ledger", "commit", led, "--csv", str(c)]) == 0
    assert "price locked in" in capsys.readouterr().out
    assert main(["ledger", "settle", led, "--event", "a", "--outcome", "0"]) == 0
    assert main(["ledger", "settle", led, "--event", "b", "--outcome", "2", "--odds", "4.5,3.4,1.8"]) == 2
    assert "locked in" in capsys.readouterr().err
    assert main(["ledger", "settle", led, "--event", "b", "--outcome", "2"]) == 0
    cert = str(tmp_path / "cert.json")
    assert main(["ledger", "certify", led, "--out", cert]) == 0
    assert main(["verify", cert, "--require-committed-prices"]) == 0
    assert "prices locked in before the event: 2" in capsys.readouterr().out


def test_published_heads_catch_a_careful_forger(tmp_path):
    from ladder_holdout.cli import main

    led = PrecommitLedger(null=NullFamily.point())
    led.commit("a", [0.6, 0.4], starts_at=iso(T0 + timedelta(hours=2)), committed_at=iso(T0), market_probs=[0.5, 0.5])
    real = led.anchor()
    led.note_anchor("git", at=iso(T0 + timedelta(hours=1)))
    led.settle("a", 0)
    led.note_anchor("git", at=iso(T0 + timedelta(hours=5)))
    real2 = led.entries[-1]["anchored_head"]
    cert = led.certificate(issued_at=iso(T0 + timedelta(days=1)))
    assert verify_certificate(cert, require_anchors=True, published_heads=[real, real2]).ok
    bad = copy.deepcopy(cert)
    next(e for e in bad["entries"] if e["kind"] == "settle")["outcome"] = 1
    head = "0" * 64
    for e in bad["entries"]:  # rebuild every hash and anchor
        e["prev"] = head
        if e["kind"] == "anchor":
            e["anchored_head"] = head
        body = {k: v for k, v in e.items() if k != "hash"}
        e["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        head = e["hash"]
    bad["head"] = head
    assert verify_certificate(bad, require_anchors=True).ok  # internally consistent
    v = verify_certificate(bad, require_anchors=True, published_heads=[real, real2])
    assert not v.ok and any("not published" in p for p in v.problems)
    f, h = tmp_path / "bad.json", tmp_path / "heads.txt"
    f.write_text(json.dumps(bad))
    h.write_text(f"commit 1: {real}\ncommit 2: {real2}\n")
    assert main(["verify", str(f), "--published", str(h)]) == 1


def test_asymptotic_cs_not_trusted_when_skewed():
    from ladder_holdout.eprocess import asymptotic_cs

    rare = np.full(150, -0.01)
    rare[[20, 90]] = 0.9  # two rare big gains: skewness about 8, Cochran's rule wants ~1,700 events
    a = asymptotic_cs(rare)
    assert not a["clt_ok"] and a["skewness"] > 5
    assert not asymptotic_cs(np.full(500, -0.01))["clt_ok"]  # no spread at all
    assert asymptotic_cs(np.random.default_rng(0).normal(0.0, 1.0, 300))["clt_ok"]
    assert not asymptotic_cs(np.random.default_rng(0).normal(0.0, 1.0, 60))["clt_ok"]  # below the minimum size


def test_referee_does_not_call_accuracy_from_untrusted_asymptotic_cs():
    from ladder_holdout.referee import _verdict as verdict

    acc = {"gain_cs_log_loss": [-0.1, 0.2], "gain_asymptotic_cs_log_loss": [0.01, 0.05], "gain_log_loss": 0.03,
           "gain_asymptotic_cs_trusted": False, "gain_skewness": 8.0}
    r = {"alpha": 0.05, "n": 150, "information": {"rejected_at_alpha": False, "max_log_e": 0.0, "anytime_p": 1.0,
         "lambda_posterior_mean": 0.5, "null_method": "point"}, "profit": None, "accuracy": acc}
    txt = verdict(r)
    assert "accuracy: undecided" in txt and "too skewed" in txt and "1600 events" in txt
    acc["gain_asymptotic_cs_trusted"] = True
    assert "model better (asymptotic CS only)" in verdict(r)
