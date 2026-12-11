"""Proof of edge, end to end, on SYNTHETIC football with a known truth.

A forecaster locks in each match forecast before kick-off (only a SHA-256 digest is published), reveals it after
the match, and the ledger keeps an anytime-valid score against the bookmaker. At the end it exports a certificate
that anyone can re-check offline. Then we play the cheater three ways and watch verification fail.

    python examples/proof_of_edge.py            # writes examples/out/certificate.json
    ladder-holdout verify examples/out/certificate.json

Everything here is simulated. Nothing is betting advice.
"""

import copy
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run straight from a clone
from ladder_holdout.eprocess import NullFamily  # noqa: E402
from ladder_holdout.ledger import PrecommitLedger, verify_certificate  # noqa: E402
from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
T0 = datetime(2026, 8, 15, 15, 0, tzinfo=timezone.utc)


def iso(t: datetime) -> str:
    return t.isoformat()


def rehash(cert: dict) -> dict:
    """What a careful cheater does after editing: rebuild every hash so the chain is internally consistent."""
    head = "0" * 64
    for k, ent in enumerate(cert["entries"]):
        ent["i"], ent["prev"] = k, head
        body = {key: v for key, v in ent.items() if key != "hash"}
        ent["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        head = ent["hash"]
    cert["head"] = head
    return cert


def show(v) -> None:
    lines = v.text().splitlines()
    print("  " + lines[0].split(":")[0] + (f": {lines[1].strip()}" if len(lines) > 1 else ""))


def main() -> None:
    league = simulate_league(n_teams=20, n_seasons=3, seed=11)
    truth, y = league.true_probs, league.y
    odds, _ = market_odds(truth, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=12)
    model = noisy_forecast(truth, 0.06, seed=13)  # sees the truth twice as clearly as the bookmaker

    led = PrecommitLedger(model_name="poisson-sharp-v1", null=NullFamily.power())
    rows_per_round = 10
    for i in range(len(y)):
        kickoff = T0 + timedelta(days=7 * (i // rows_per_round), minutes=i % rows_per_round)
        # the price is locked in with the forecast, so it cannot be swapped for a worse one after the result
        led.commit(f"m{i:04d}", model[i], starts_at=iso(kickoff), committed_at=iso(kickoff - timedelta(hours=20)), odds=odds[i])
        if i % rows_per_round == rows_per_round - 1:
            # once a week, publish the head somewhere with its own clock (here we only record where)
            led.note_anchor("git push of ledger head (simulated)", at=iso(kickoff - timedelta(hours=19)))
    first_reject = None
    for i in range(len(y)):
        led.settle(f"m{i:04d}", int(y[i]))
        if first_reject is None and led.ep.rejected:
            first_reject = i + 1

    cert = led.certificate(issued_at=iso(T0 + timedelta(days=400)))
    OUT.mkdir(exist_ok=True)
    (OUT / "certificate.json").write_text(json.dumps(cert))
    v = verify_certificate(cert, require_anchors=True, require_committed_prices=True)
    print(v.text())
    print(f"  evidence first reached e = 20 after {first_reject} of {len(y)} matches" if first_reject else "  never reached e = 20")
    print(f"  certificate written to {OUT / 'certificate.json'}\n")

    print("Cheat 1: change one revealed forecast to back the winner, then rebuild every hash")
    bad = copy.deepcopy(cert)
    s = next(e for e in bad["entries"] if e["kind"] == "settle")
    s["probs"] = [0.98 if k == s["outcome"] else 0.01 for k in range(3)]
    show(verify_certificate(rehash(bad)))

    print("Cheat 2: delete a losing match (commitment and result), then rebuild every hash")
    bad = copy.deepcopy(cert)
    loser = next(e for e in bad["entries"] if e["kind"] == "settle" and e["probs"][e["outcome"]] < 0.2)
    bad["entries"] = [e for e in bad["entries"] if e.get("event_id") != loser["event_id"]]
    show(verify_certificate(rehash(bad), require_anchors=True))

    print("Cheat 3: delete only the result of a losing match, keep its commitment")
    bad = copy.deepcopy(cert)
    bad["entries"] = [e for e in bad["entries"] if not (e["kind"] == "settle" and e["event_id"] == loser["event_id"])]
    show(verify_certificate(rehash(bad)))

    print("Cheat 4: reorder the results so the evidence peaks earlier, then rebuild every hash")
    bad = copy.deepcopy(cert)
    sett = [e for e in bad["entries"] if e["kind"] == "settle"]
    sett.sort(key=lambda e: -e["probs"][e["outcome"]])  # best calls first
    bad["entries"] = [e for e in bad["entries"] if e["kind"] != "settle"] + sett
    v4 = verify_certificate(rehash(bad))
    print(f"  still {'VALID' if v4.ok else 'INVALID'}, but the verifier re-sorts by kick-off: max log e {v4.recomputed['max_log_e']:.3f},"
          f" same as the honest file ({v.recomputed['max_log_e']:.3f})")

    print("Cheat 5: after the results, score the model against a softer market price, then rebuild every hash")
    bad = copy.deepcopy(cert)
    s = next(e for e in bad["entries"] if e["kind"] == "settle")
    s["odds"] = [o * 1.3 for o in odds[int(s["event_id"][1:])]]
    show(verify_certificate(rehash(bad)))


if __name__ == "__main__":
    main()
