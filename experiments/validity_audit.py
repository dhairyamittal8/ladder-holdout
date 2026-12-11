"""Every guarantee, attacked by simulation: does any null case reject more often than the stated alpha?

The proofs in THEORY.md say the tests are valid for *any* forecast fixed before the outcome. This script tries to
break that with the forecasts most likely to fool a test, in worlds where there is no edge by construction:

  copy        the reference market itself (the honest "no information" model)
  noise       the market seen through log-noise (no information, extra variance)
  longshot    the market pushed towards longshots (q ** 0.7, renormalised)
  confident   the market pushed towards favourites (q ** 1.5)
  learner     an online multinomial-logit recalibration of the market, refit after every result by gradient steps
              on everything seen so far (an adaptive model that learns from the very data it is tested on)
  truth       the exact data-generating member of the null family (the "smarter de-vig" trap: no information,
              only a better way to strip the margin than the reference)

Worlds (outcomes drawn so that the null is true):
  A  point null: outcomes follow the proportional de-vig of the odds; e-process with NullFamily.point()
  B  robust null: outcomes follow one random member of the power+Shin family; e-process with NullFamily.robust()
  C  drifting null: the true member switches twice at random times; robust family with max_changes=2
  D  profit null: outcomes follow the proportional de-vig, so no bet has positive value at the quoted odds;
     KellyWealthEProcess
For every (world, model) the rejection rate is P(max_t e_t >= 1/alpha) over the whole record (anytime: the
researcher may look after every match and stop whenever they like).

Also checked:
  E  confidence sequences: time-uniform miss rate of the betting CS (exact) and the asymptotic CS for a constant mean
  G  the guard on the asymptotic CS (clt_ok: Cochran's rule n >= 25 skewness^2): one final look at n events, for
     rare large gains of different rarity; miss rate of the interval when the guard trusts it, and how often it does
  F  tamper fuzzing: random single edits to a certificate, by a naive forger (no rehash) and by a careful forger who
     rebuilds every hash, including anchors; the careful forger is checked twice, from the file alone and against the
     heads that were really published

Writes results/validity_audit.json. Usage: python experiments/validity_audit.py [reps] [workers]
(python experiments/validity_audit.py guard reruns only G and merges it into the existing file)
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import (  # noqa: E402
    KellyWealthEProcess,
    MarketEProcess,
    NullFamily,
    asymptotic_cs,
    betting_cs_batch,
    devig,
)
from ladder_holdout.ledger import PrecommitLedger, verify_certificate  # noqa: E402
from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league  # noqa: E402

ALPHA = 0.05
REPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 300
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SEASONS = 4  # 20 teams: 1,520 matches per record
MODELS = ["copy", "noise", "longshot", "confident", "learner", "truth"]
OUT = Path(__file__).resolve().parents[1] / "results" / "validity_audit.json"


def draw(probs: np.ndarray, rng) -> np.ndarray:
    return np.minimum((rng.random(len(probs))[:, None] > np.cumsum(probs, 1)).sum(1), probs.shape[1] - 1)


def power_tilt(q: np.ndarray, a: float) -> np.ndarray:
    z = q**a
    return z / z.sum(1, keepdims=True)


def online_learner(q: np.ndarray, y: np.ndarray, lr: float = 0.05) -> np.ndarray:
    """Logits a*log q_k + b*[draw] + c*[home]; one gradient step on the log loss after each result (predictable)."""
    n, k = q.shape
    lq = np.log(q)
    a, b, c = 1.0, 0.0, 0.0
    out = np.empty_like(q)
    eb, ec = np.zeros(k), np.zeros(k)
    eb[1], ec[0] = 1.0, 1.0
    for t in range(n):
        z = a * lq[t] + b * eb + c * ec
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        out[t] = p
        g = p.copy()
        g[y[t]] -= 1.0
        a -= lr * float(g @ lq[t])
        b -= lr * float(g @ eb)
        c -= lr * float(g @ ec)
    return out


def forecasts(q_ref: np.ndarray, q_true: np.ndarray, y: np.ndarray, rng_seed: int) -> dict:
    return {
        "copy": q_ref,
        "noise": noisy_forecast(q_ref, 0.15, seed=rng_seed),
        "longshot": power_tilt(q_ref, 0.7),
        "confident": power_tilt(q_ref, 1.5),
        "learner": online_learner(q_ref, y),
        "truth": q_true,
    }


def rep(seed: int, worlds: str = "ABCD") -> dict:
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, SEASONS, seed=seed)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=seed + 1)
    n = len(odds)
    thr = math.log(1 / ALPHA)
    out: dict = {}
    q_prop = devig(odds, "multiplicative")
    robust = NullFamily.robust()
    members = robust.members()
    q_members = robust.probs(odds)  # (G, n, 3)

    # A: point null
    y = draw(q_prop, rng)
    for name, p in (forecasts(q_prop, q_prop, y, seed + 2) if "A" in worlds else {}).items():
        ep = MarketEProcess(alpha=ALPHA, null=NullFamily.point())
        ep.run(p, y, odds=odds)
        out[f"A/{name}"] = ep.max_log_e >= thr

    # B: one random member of the robust family is the truth
    g = int(rng.integers(len(members)))
    y = draw(q_members[g], rng)
    for name, p in (forecasts(q_prop, q_members[g], y, seed + 3) if "B" in worlds else {}).items():
        ep = MarketEProcess(alpha=ALPHA, null=robust)
        ep.run(p, y, odds=odds)
        out[f"B/{name}"] = ep.max_log_e >= thr

    # C: the true member switches twice
    cuts = np.sort(rng.choice(np.arange(100, n - 100), 2, replace=False))
    gs = rng.integers(len(members), size=3)
    seg = np.searchsorted(cuts, np.arange(n), side="right")
    q_true = q_members[gs[seg], np.arange(n)]
    y = draw(q_true, rng)
    for name, p in (forecasts(q_prop, q_true, y, seed + 4) if "C" in worlds else {}).items():
        ep = MarketEProcess(alpha=ALPHA, null=robust, max_changes=2)
        ep.run(p, y, odds=odds)
        out[f"C/{name}"] = ep.max_log_e >= thr

    # D: profit null (no bet has positive expected value at the quoted odds)
    y = draw(q_prop, rng)
    for name, p in (forecasts(q_prop, q_prop, y, seed + 5) if "D" in worlds else {}).items():
        kw = KellyWealthEProcess(alpha=ALPHA)
        kw.run(p, y, odds)
        out[f"D/{name}"] = kw.max_log_e >= thr
    return out


def rep_a(seed: int) -> dict:
    return rep(seed, "A")


def cs_coverage(reps: int, n: int = 2000) -> dict:
    """Time-uniform miss rate for a constant mean, three bounded distributions."""
    rng = np.random.default_rng(7)
    res = {}
    for name, sampler, mu in [
        ("uniform[-1,1] shifted", lambda size: rng.uniform(-0.8, 1.0, size), 0.1),
        ("skewed beta", lambda size: 2 * rng.beta(0.5, 4.0, size) - 1, 2 * 0.5 / 4.5 - 1),
        ("rare large gains", lambda size: np.where(rng.random(size) < 0.03, 0.9, -0.03), 0.03 * 0.9 - 0.97 * 0.03),
    ]:
        x = sampler((reps, n))
        b = betting_cs_batch(x, alpha=ALPHA)  # running intersection: final interval misses mu iff some time did
        miss_b = float(np.mean((b[:, 0] > mu) | (b[:, 1] < mu)))
        starts = (30, 200, 1000)
        miss_a = dict.fromkeys(starts, 0)
        for row in x:
            a = asymptotic_cs(row, alpha=ALPHA)
            bad = (a["lo"] > mu) | (a["hi"] < mu)
            for s0 in starts:
                miss_a[s0] += bool(np.any(bad[s0 - 1:]))
        res[name] = {"betting_cs_miss": miss_b, "n": n, "reps": reps,
                     **{f"asymptotic_cs_miss_after_{s0}": miss_a[s0] / reps for s0 in starts}}
    return res


def asymptotic_guard(reps: int = 2000) -> dict:
    """One final look at n events: is the asymptotic CS right when clt_ok says it can be trusted?"""
    rng = np.random.default_rng(11)
    res = {}
    for rate, loss in ((0.1, 0.1), (0.03, 0.03), (0.01, 0.01), (0.003, 0.01)):
        mu = rate * 0.9 - (1 - rate) * loss
        for n in (100, 200, 500, 1000, 3000):
            miss_all = miss_tr = trusted = 0
            for _ in range(reps):
                x = np.where(rng.random(n) < rate, 0.9, -loss)
                a = asymptotic_cs(x, alpha=ALPHA)
                bad = a["interval"][0] > mu or a["interval"][1] < mu
                miss_all += bad
                if a["clt_ok"]:
                    trusted += 1
                    miss_tr += bad
            res[f"big gain {rate:g}, n {n}"] = {"miss_unguarded": miss_all / reps, "trusted": trusted / reps,
                                                 "miss_when_trusted": miss_tr / max(trusted, 1)}
    return res


def _rehash(cert: dict) -> dict:
    head = "0" * 64
    for k, e in enumerate(cert["entries"]):
        e["i"], e["prev"] = k, head
        if e.get("kind") == "anchor":
            e["anchored_head"] = head  # the careful forger rewrites anchors too
        body = {key: v for key, v in e.items() if key != "hash"}
        e["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        head = e["hash"]
    cert["head"] = head
    return cert


def tamper_fuzz(trials: int) -> dict:
    """Random single edits. Naive forger: no rehash. Careful forger: rebuilds every hash and anchor."""
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(11)
    led = PrecommitLedger("fuzz", null=NullFamily.power())
    lg = simulate_league(20, 1, seed=3)
    odds, _ = market_odds(lg.true_probs, seed=4)
    p = noisy_forecast(lg.true_probs, 0.05, seed=5)
    n = 80
    for b in range(0, n, 10):  # a round: commit 10 matches, publish the head, play them, settle them
        first = t0 + timedelta(days=2 * b // 10)
        for i in range(b, b + 10):
            start = first + timedelta(hours=i - b)
            led.commit(f"m{i}", p[i], starts_at=start.isoformat(), committed_at=(first - timedelta(hours=3)).isoformat(),
                       odds=odds[i])
        led.note_anchor("simulated publication", at=(first - timedelta(hours=2)).isoformat())
        for i in range(b, b + 10):
            led.settle(f"m{i}", int(lg.y[i]))
    led.note_anchor("simulated publication", at=(t0 + timedelta(days=2 * n // 10)).isoformat())
    cert = led.certificate(issued_at=(t0 + timedelta(days=40)).isoformat())
    published = [e["anchored_head"] for e in cert["entries"] if e["kind"] == "anchor"]
    honest = verify_certificate(cert, require_anchors=True, require_committed_prices=True, published_heads=published)
    assert honest.ok, honest.problems
    base = (honest.recomputed["events"], round(honest.recomputed["log_e"], 9))

    edits = ["outcome", "probs", "nonce", "odds", "starts_at", "committed_at", "delete", "duplicate", "swap"]
    tally = {"naive": {}, "careful": {}, "careful_vs_published": {}}
    for mode in tally:
        for _ in range(trials):
            kind = edits[int(rng.integers(len(edits)))]
            bad = copy.deepcopy(cert)
            ents = bad["entries"]
            settles = [e for e in ents if e["kind"] == "settle"]
            commits = [e for e in ents if e["kind"] == "commit"]
            if kind == "outcome":
                e = settles[int(rng.integers(len(settles)))]
                e["outcome"] = (e["outcome"] + 1 + int(rng.integers(2))) % 3
            elif kind == "probs":
                e = settles[int(rng.integers(len(settles)))]
                e["probs"] = list(np.roll(e["probs"], 1))
            elif kind == "nonce":
                e = settles[int(rng.integers(len(settles)))]
                e["nonce"] = e["nonce"][:-1] + ("0" if e["nonce"][-1] != "0" else "1")
            elif kind == "odds":
                e = settles[int(rng.integers(len(settles)))]
                e["odds"] = [o * 1.2 for o in commits[int(e["event_id"][1:])]["odds"]]
            elif kind == "starts_at":
                e = commits[int(rng.integers(len(commits)))]
                e["starts_at"] = (datetime.fromisoformat(e["starts_at"]) + timedelta(days=int(rng.integers(1, 30)))).isoformat()
            elif kind == "committed_at":
                e = commits[int(rng.integers(len(commits)))]
                e["committed_at"] = (datetime.fromisoformat(e["starts_at"]) + timedelta(minutes=5)).isoformat()
            elif kind == "delete":
                del ents[int(rng.integers(1, len(ents)))]
            elif kind == "duplicate":
                j = int(rng.integers(1, len(ents)))
                ents.insert(j + 1, copy.deepcopy(ents[j]))
            elif kind == "swap":
                j = int(rng.integers(1, len(ents) - 1))
                ents[j], ents[j + 1] = ents[j + 1], ents[j]
            if mode != "naive":
                _rehash(bad)
            v = verify_certificate(bad, require_anchors=True, require_committed_prices=True,
                                   published_heads=published if mode == "careful_vs_published" else None)
            same = bool(v.recomputed) and (v.recomputed["events"], round(v.recomputed["log_e"], 9)) == base
            row = tally[mode].setdefault(kind, {"trials": 0, "flagged": 0, "passed_same_evidence": 0, "passed_changed": 0})
            row["trials"] += 1
            if not v.ok:
                row["flagged"] += 1
            elif same:
                row["passed_same_evidence"] += 1
            else:
                row["passed_changed"] += 1
    return tally


def main() -> None:
    t0 = time.time()
    with Pool(WORKERS) as pool:
        rows = pool.map(rep, range(1000, 1000 + REPS))
    keys = rows[0].keys()
    rates = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    se = math.sqrt(ALPHA * (1 - ALPHA) / REPS)
    worlds = {"A": "point null, model vs proportional market", "B": "robust null (power + Shin), one member true",
              "C": "robust null, true member switches twice (max_changes=2)", "D": "profit null at the quoted odds (Kelly)"}
    table = {w: {m: rates[f"{w}/{m}"] for m in MODELS} for w in worlds}
    # the worst cell of world A again with five times the runs (A is cheap), to separate noise from a real excess
    with Pool(WORKERS) as pool:
        big = pool.map(rep_a, range(5000, 5000 + 5 * REPS))
    confirm = {m: float(np.mean([r[f"A/{m}"] for r in big])) for m in MODELS}
    cs = cs_coverage(min(REPS, 400))
    fuzz = tamper_fuzz(400)
    res = {"alpha": ALPHA, "reps": REPS, "matches_per_record": 20 * 19 * SEASONS, "binomial_se_at_alpha": se,
           "worlds": worlds, "rejection_rates": table, "max_rejection_rate": max(rates.values()),
           "world_A_confirmation": {"reps": 5 * REPS, "rates": confirm,
                                    "binomial_se_at_alpha": math.sqrt(ALPHA * (1 - ALPHA) / (5 * REPS))},
           "confidence_sequences": cs, "asymptotic_guard": asymptotic_guard(), "tamper_fuzz": fuzz, "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({"rejection_rates": table, "max": res["max_rejection_rate"], "confirm_A": confirm, "cs": cs}, indent=1))
    for mode, rows_ in fuzz.items():
        print(mode, {k: (v["flagged"], v["passed_same_evidence"], v["passed_changed"], v["trials"]) for k, v in rows_.items()})
    print(f"{res['seconds']} s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "guard":
        res = json.loads(OUT.read_text())
        res["asymptotic_guard"] = asymptotic_guard()
        OUT.write_text(json.dumps(res, indent=1))
        print(json.dumps(res["asymptotic_guard"], indent=1))
    else:
        main()
