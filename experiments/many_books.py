"""Beating one bookmaker is not beating the market: the trap of copying the sharp book, and the many-book referee.

A model that simply reads the sharpest bookmaker's price (or follows its line moves) "carries information" against a
softer bookmaker, and a single-book test will say so with growing confidence. That is true and useless: the
information was already in the market. The many-book referee (`referee(odds={book: odds, ...})`) asks the model to
beat every bookmaker at once; its evidence is the running minimum of the per-book e-processes, valid under the null
"at least one of these bookmakers is calibrated".

World: the truth is the sharp book's own fair price (its power de-vig at theta = 1.08, so a longshot bias is present
and the proportional de-vig is wrong), and results are drawn from it; a soft book quotes that truth seen through log-noise with a 6% margin.
Models (no information beyond the sharp book by construction): the sharp book's proportional de-vig, the same plus
noise, and a blend of the two books. Power: the truth is exogenous, both books see it through noise, the model is
the truth.

Writes results/many_books.json. Usage: python experiments/many_books.py [reps] [workers]
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import MarketEProcess, NullFamily, devig  # noqa: E402
from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league  # noqa: E402

ALPHA = 0.05
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OUT = Path(__file__).resolve().parents[1] / "results" / "many_books.json"
BAR = np.log(1 / ALPHA)


def odds_from(q: np.ndarray, margin: float, theta: float = 1.0) -> np.ndarray:
    """Odds whose power de-vig at theta returns q exactly: implied pi with pi ** theta proportional to q."""
    pi = q ** (1.0 / theta)
    pi = pi / pi.sum(axis=1, keepdims=True) * margin
    return 1.0 / np.minimum(pi, 0.995)  # no book quotes odds at or below 1; affects only extreme mismatches


def path(p, y, o) -> np.ndarray:
    e = MarketEProcess(alpha=ALPHA, null=NullFamily.power())
    return e.run(p, y, odds=o)


def one(args):
    kind, seed = args
    lg = simulate_league(n_seasons=4, seed=seed)
    truth, y = lg.true_probs, lg.y
    if kind == "null":
        sharp = odds_from(truth, 1.02, theta=1.08)
        truth = devig(sharp, "power", 1.08)  # the sharp book is calibrated under its power member 1.08, exactly
        rng = np.random.default_rng(seed + 3)
        y = (rng.random(len(truth))[:, None] > np.cumsum(truth, axis=1)[:, :-1]).sum(axis=1)
        soft, _ = market_odds(truth, noise_sd=0.25, margin=0.06, seed=seed + 1)
        copy = devig(sharp, "multiplicative")
        models = {"copy the sharp book": copy,
                  "sharp book plus noise": noisy_forecast(copy, 0.1, seed + 2),
                  "blend of the two books": 0.5 * copy + 0.5 * devig(soft, "multiplicative")}
    else:
        sharp, _ = market_odds(truth, noise_sd=0.15, margin=0.02, seed=seed + 1)
        soft, _ = market_odds(truth, noise_sd=0.25, margin=0.06, seed=seed + 2)
        models = {"the truth": truth}
    out = {}
    for name, p in models.items():
        a, b = path(p, y, soft), path(p, y, sharp)
        both = np.minimum(a, b)
        out[name] = {"soft only": bool(a.max() >= BAR), "every book": bool(both.max() >= BAR)}
    return kind, out


def main() -> None:
    t0 = time.time()
    jobs = [("null", 10_000 + i) for i in range(REPS)] + [("power", 20_000 + i) for i in range(REPS)]
    with Pool(WORKERS) as pool:
        res = pool.map(one, jobs)
    table: dict = {}
    for kind, out in res:
        for name, r in out.items():
            cell = table.setdefault(kind, {}).setdefault(name, {"soft only": 0, "every book": 0})
            for k, v in r.items():
                cell[k] += v
    for kind in table:
        for name in table[kind]:
            table[kind][name] = {k: v / REPS for k, v in table[kind][name].items()}
    result = {"alpha": ALPHA, "reps": REPS, "null": "power de-vig family (41 members) for each book",
              "matches_per_record": int(len(simulate_league(n_seasons=4).y)),
              "rates_of_information_yes": table, "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
