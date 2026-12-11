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
  H  the calibration e-process: outcomes drawn from the model's own probabilities (football-like, very sharp, very
     flat, and an adaptive model that leans on the results so far); rejection rate over the whole record, and its
     power when the model is really over- or underconfident
  I  the per-match hull null (HullEProcess): at every match the bookmaker's truth is a member of the power+Shin
     family or a mixture of members, chosen afresh. Two adversaries: one draws random mixture weights for every
     match; the other is the worst case, which sees the bettor's wealth and bets for every belief and picks, at
     every match, the member that maximises the bettor's expected wealth after the match (the best response, since
     that expectation is linear in the mixture weights). Models as above but "truth" (the adversary is the truth),
     the learner included.
  F  tamper fuzzing: random single edits to a certificate, by a naive forger (no rehash) and by a careful forger who
     rebuilds every hash, including anchors; the careful forger is checked twice, from the file alone and against the
     heads that were really published

Writes results/validity_audit.json. Usage: python experiments/validity_audit.py [reps] [workers]
(python experiments/validity_audit.py guard, calibration or hull reruns only G, H or I and merges it in)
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
    CALIBRATION_SHIFTS,
    CalibrationEProcess,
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


def _calibration_forecasts(kind: str, n: int, rng) -> np.ndarray | None:
    """Forecasts fixed before each outcome. None means 'adaptive': built inside the loop from past results."""
    if kind == "football":
        lg = simulate_league(20, 2, seed=int(rng.integers(1 << 30)))
        q = lg.true_probs
        return q[np.arange(n) % len(q)]
    if kind == "sharp":
        return rng.dirichlet([0.3, 0.3, 0.3], size=n)
    if kind == "flat":
        return rng.dirichlet([20.0, 20.0, 20.0], size=n)
    return None


def _calibration_rep(args) -> tuple[bool, bool, bool]:
    """One calibrated record: (tempering test rejected, wide test rejected, wide test named an outcome)."""
    kind, seed, n = args
    rng = np.random.default_rng(seed)
    p = _calibration_forecasts(kind, n, rng)
    if p is None:  # adaptive: a confident guess at whatever has won most often so far
        counts = np.ones(3)
        p = np.empty((n, 3))
        y = np.empty(n, dtype=int)
        for t in range(n):
            f = counts / counts.sum()
            p[t] = 0.5 * f ** 3 / (f ** 3).sum() + 0.5 * rng.dirichlet([2.0, 2.0, 2.0])
            y[t] = rng.choice(3, p=p[t])
            counts[y[t]] += 1
    else:
        y = draw(p, rng)
    thr = math.log(1 / ALPHA)
    plain = CalibrationEProcess(alpha=ALPHA)
    plain.run(p, y)
    wide = CalibrationEProcess(alpha=ALPHA, shifts=CALIBRATION_SHIFTS)
    wide.run(p, y)
    return plain.max_log_e >= thr, wide.max_log_e >= thr, "outcome_flag" in wide.summary()


def _calibration_power(args) -> tuple[bool, float, bool, bool]:
    kind, seed, n = args
    rng = np.random.default_rng(seed)
    p = _calibration_forecasts("football", n, rng)
    t = p ** 0.8 if kind == "over" else p ** 1.25 if kind == "under" else p * np.exp([0.0, 0.25, 0.0])
    y = draw(t / t.sum(axis=1, keepdims=True), rng)
    plain = CalibrationEProcess(alpha=ALPHA)
    plain.run(p, y)
    wide = CalibrationEProcess(alpha=ALPHA, shifts=CALIBRATION_SHIFTS)
    wide.run(p, y)
    f = wide.summary().get("outcome_flag")
    return plain.rejected, plain.beta_mean, wide.rejected, bool(f) and f["outcome"] == 1 and f["direction"] == "underrated"


def calibration_audit(reps: int = 1000, n: int = 1500) -> dict:
    """H: false alarms of CalibrationEProcess (tempering only, and with per-outcome offsets as the referee runs it)
    when the model is calibrated, and power when it is not."""
    res: dict = {"null_tempering": {}, "null_with_offsets": {}, "named_an_outcome_under_null": {}, "power": {},
                 "events": n, "reps": reps, "binomial_se_at_alpha": math.sqrt(ALPHA * (1 - ALPHA) / reps)}
    with Pool(WORKERS) as pool:
        for i, kind in enumerate(("football", "sharp", "flat", "adaptive")):
            rows = pool.map(_calibration_rep, [(kind, 20_000 + 10_000 * i + r, n) for r in range(reps)])
            res["null_tempering"][kind] = float(np.mean([r[0] for r in rows]))
            res["null_with_offsets"][kind] = float(np.mean([r[1] for r in rows]))
            res["named_an_outcome_under_null"][kind] = float(np.mean([r[2] for r in rows]))
        labels = {"over": "overconfident (truth = p ** 0.8)", "under": "underconfident (truth = p ** 1.25)",
                  "draw": "underrates draws (truth = p * exp(0.25) on the draw)"}
        for i, kind in enumerate(labels):
            m = max(reps // 4, 50)
            rows = pool.map(_calibration_power, [(kind, 70_000 + 10_000 * i + r, n) for r in range(m)])
            res["power"][labels[kind]] = {"tempering_detected": float(np.mean([r[0] for r in rows])),
                                          "mean_suggested_tempering": float(np.mean([r[1] for r in rows])),
                                          "with_offsets_detected": float(np.mean([r[2] for r in rows])),
                                          "with_offsets_named_the_draw": float(np.mean([r[3] for r in rows]))}
    res["max_null_rejection_rate"] = max(max(res["null_tempering"].values()), max(res["null_with_offsets"].values()))
    return res


def _hull_rep(seed: int) -> dict:
    from ladder_holdout.numeraire import numeraire

    rng = np.random.default_rng(seed)
    lg = simulate_league(20, SEASONS, seed=seed)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=seed + 1)
    n, thr = len(odds), math.log(1 / ALPHA)
    q_prop = devig(odds, "multiplicative")
    Q = np.maximum(NullFamily.robust().probs(odds), 1e-12)  # (G, n, 3)
    lams = np.linspace(0.0, 1.0, 11)[1:]  # lam = 0 bets nothing; it keeps weight 1/11 in the mixture
    Qt = Q.transpose(1, 0, 2)
    out = {}
    fixed = {"copy": q_prop, "noise": noisy_forecast(q_prop, 0.15, seed=seed + 2), "longshot": power_tilt(q_prop, 0.7),
             "confident": power_tilt(q_prop, 1.5)}

    def tables(p):  # (lams, n, 3) the bets 1 + lam (E - 1) as HullEProcess makes them; they ignore the outcomes
        return 1.0 + lams[:, None, None] * (numeraire(p, Q)[None] - 1.0)

    for adversary in ("mixture", "worst"):
        for name in [*fixed, "learner"]:
            logw = np.zeros(len(lams))
            best = 0.0
            if name != "learner":
                E_all = tables(fixed[name])
            a, b, c = 1.0, 0.0, 0.0  # the online learner of world A, refit after every result
            for t in range(n):
                if name == "learner":
                    z = a * np.log(q_prop[t]) + np.array([0.0, b, 0.0]) + np.array([c, 0.0, 0.0])
                    p = np.exp(z - z.max())
                    p /= p.sum()
                    E = 1.0 + lams[:, None] * (numeraire(p[None], Q[:, t:t + 1])[0][None] - 1.0)
                else:
                    E = E_all[:, t]
                if adversary == "worst":
                    v = np.exp(logw - logw.max()) @ E  # expected wealth after the match, up to a constant, is Q[g] . v
                    pi = Qt[t, int(np.argmax(Q[:, t] @ v))]
                else:
                    pi = rng.dirichlet(np.full(Q.shape[0], 0.3)) @ Q[:, t]
                y = int(min((rng.random() > np.cumsum(pi)).sum(), 2))
                logw += np.log(E[:, y])
                best = max(best, float(np.logaddexp.reduce(np.r_[0.0, logw]) - math.log(len(lams) + 1)))
                if name == "learner":
                    g = p.copy()
                    g[y] -= 1.0
                    a -= 0.05 * float(g @ np.log(q_prop[t]))
                    b -= 0.05 * float(g[1])
                    c -= 0.05 * float(g[0])
            out[f"{adversary}/{name}"] = best >= thr
    return out


def hull_audit(reps: int = 400) -> dict:
    """I: false alarms of the per-match hull null against a random per-match mixture and a worst-case adversary."""
    with Pool(WORKERS) as pool:
        rows = pool.map(_hull_rep, range(90_000, 90_000 + reps))
    rates = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    table = {adv: {m: rates[f"{adv}/{m}"] for m in [*MODELS[:4], "learner"]} for adv in ("mixture", "worst")}
    return {"reps": reps, "matches": 20 * 19 * SEASONS, "null": "robust (power + Shin), per match",
            "rejection_rates": table, "max_rejection_rate": max(rates.values()),
            "binomial_se_at_alpha": math.sqrt(ALPHA * (1 - ALPHA) / reps)}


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
           "confidence_sequences": cs, "asymptotic_guard": asymptotic_guard(),
           "calibration": calibration_audit(), "hull": hull_audit(), "tamper_fuzz": fuzz, "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({"rejection_rates": table, "max": res["max_rejection_rate"], "confirm_A": confirm, "cs": cs}, indent=1))
    for mode, rows_ in fuzz.items():
        print(mode, {k: (v["flagged"], v["passed_same_evidence"], v["passed_changed"], v["trials"]) for k, v in rows_.items()})
    print(f"{res['seconds']} s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("guard", "calibration", "hull"):
        key, fn = {"guard": ("asymptotic_guard", asymptotic_guard),
                   "calibration": ("calibration", calibration_audit), "hull": ("hull", hull_audit)}[sys.argv[1]]
        res = json.loads(OUT.read_text())
        res[key] = fn()
        OUT.write_text(json.dumps(res, indent=1))
        print(json.dumps(res[key], indent=1))
    else:
        main()
