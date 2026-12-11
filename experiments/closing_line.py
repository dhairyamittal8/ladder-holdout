"""Closing line value, made anytime-valid: how much faster is it than testing on results, and is it honest?

Professional bettors trust closing line value (does the price move towards the bet before kick-off?) because it
needs no results and so has far less noise. ClosingLineEProcess turns it into a test with Ville's guarantee.

No-edge worlds: the fair price is an exact martingale from the open to the close. Each event's closing price is the
opening price moved by +v or -v with equal chance, where v = c (w - q_open) for a random direction w, so the move has
mean zero whatever the model does. Models: the opening price itself, the opening price plus noise, and a model that
pushes towards longshots or favourites. Records of 1,520 matches, checked after every match.

Power world: the truth is fixed, the opening price sees it through log-noise 0.2, and the close is halfway from the
opening price to the truth (log scale) plus a little fresh noise, so the close knows more. The model sees the truth
through log-noise 0.1. Compared: the closing-line test, the information test against the opening price and the
information test against the closing price (results drawn from the truth).

Writes results/closing_line.json. Usage: python experiments/closing_line.py [reps] [workers]
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import ClosingLineEProcess, MarketEProcess  # noqa: E402
from ladder_holdout.simulate import noisy_forecast, simulate_league  # noqa: E402

ALPHA = 0.05
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OUT = Path(__file__).resolve().parents[1] / "results" / "closing_line.json"
BAR = np.log(1 / ALPHA)


def tilt(q, a):
    t = q ** a
    return t / t.sum(axis=1, keepdims=True)


def martingale_close(qo: np.ndarray, rng) -> np.ndarray:
    w = rng.dirichlet(np.ones(qo.shape[1]), size=len(qo))
    d = w - qo
    with np.errstate(divide="ignore", invalid="ignore"):
        room = np.where(d > 0, qo / d, np.inf).min(axis=1)  # keeps qo - c d >= 0
    c = 0.5 * np.minimum(1.0, room)[:, None]
    sign = np.where(rng.random(len(qo)) < 0.5, 1.0, -1.0)[:, None]
    return qo + sign * c * d


def first(path) -> int | None:
    hit = np.flatnonzero(np.asarray(path) >= BAR)
    return int(hit[0]) + 1 if hit.size else None


def one(args):
    kind, seed = args
    rng = np.random.default_rng(seed)
    truth = simulate_league(n_seasons=4, seed=seed).true_probs
    if kind == "null":
        qo = noisy_forecast(truth, 0.15, seed + 1)
        qc = martingale_close(qo, rng)
        models = {"the opening price": qo, "opening price plus noise": noisy_forecast(qo, 0.15, seed + 2),
                  "pushed towards longshots": tilt(qo, 0.8), "pushed towards favourites": tilt(qo, 1.25)}
        out = {}
        for name, p in models.items():
            e = ClosingLineEProcess(alpha=ALPHA)
            out[name] = first(e.run(p, qo, qc)) is not None
        return kind, out
    qo = noisy_forecast(truth, 0.2, seed + 1)
    lc = np.log(truth) + 0.5 * (np.log(qo) - np.log(truth)) + rng.normal(0, 0.03, truth.shape)
    qc = np.exp(lc) / np.exp(lc).sum(axis=1, keepdims=True)
    p = noisy_forecast(truth, 0.1, seed + 2)
    y = (rng.random(len(truth))[:, None] > np.cumsum(truth, axis=1)[:, :-1]).sum(axis=1)
    cl = ClosingLineEProcess(alpha=ALPHA)
    a = MarketEProcess(alpha=ALPHA)
    b = MarketEProcess(alpha=ALPHA)
    return kind, {"closing line": first(cl.run(p, qo, qc)),
                  "information vs the opening price": first(a.run(p, y, market_probs=qo)),
                  "information vs the closing price": first(b.run(p, y, market_probs=qc))}


def main() -> None:
    t0 = time.time()
    jobs = [("null", 30_000 + i) for i in range(REPS)] + [("power", 40_000 + i) for i in range(REPS)]
    with Pool(WORKERS) as pool:
        res = pool.map(one, jobs)
    false_alarms: dict = {}
    hits: dict = {}
    for kind, out in res:
        for name, v in out.items():
            if kind == "null":
                false_alarms[name] = false_alarms.get(name, 0) + int(v)
            else:
                hits.setdefault(name, []).append(v)
    power = {}
    for name, v in hits.items():
        got = [t for t in v if t is not None]
        power[name] = {"detected": len(got) / REPS, "median_events": int(np.median(got)) if got else None,
                       "p80_events": int(np.percentile(got, 80)) if got else None}
    result = {"alpha": ALPHA, "reps": REPS, "matches_per_record": int(len(simulate_league(n_seasons=4).y)),
              "false_alarms": {k: v / REPS for k, v in false_alarms.items()}, "power": power,
              "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
