"""Every price: at which odds does following the model pay, and where does it cost? Is the check honest?

dominance.murphy compares two yes/no bettors at every price theta (decimal odds 1/theta): one backs an outcome
whenever the model's probability is above theta, the other whenever the market's is. Prices are pooled into six
odds bands per outcome, plus everything pooled ("all"), and certified with e-BH in both directions.

1. No-edge worlds (the market's fair price is the truth): the model is the truth seen through log-noise of a given
   size. Any band certified "better" is a false discovery. Records of 2,280 matches (six seasons).
2. Odds and the margin: the bookmaker's odds come from the truth through power de-vig with exponent 1.08 and a 5%
   margin; the model is the truth plus noise. The check must beat all 66 power and Shin de-vig members.
3. Overconfidence: the truth against a noisy market (log-noise 0.35), and models that sharpen the truth by a factor
   t (t = 1 is the truth, t = 1.6 is overconfident). Records of 4,560 matches. Reported: how often the information
   test says yes (log score, against the market), how often "all" says better, and how often some band is certified
   worse (favourites and longshots for the overconfident model).

Writes results/every_price.json. Usage: python experiments/every_price.py [reps] [workers]
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.dominance import murphy  # noqa: E402
from ladder_holdout.eprocess import MarketEProcess, devig  # noqa: E402
from ladder_holdout.simulate import noisy_forecast, simulate_league  # noqa: E402

ALPHA = 0.05
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OUT = Path(__file__).resolve().parents[1] / "results" / "every_price.json"


def sharpen(r, t):
    lg = np.log(np.clip(r, 1e-12, 1)) * t
    e = np.exp(lg - lg.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def null_rep(args):
    seed, sd = args
    lg = simulate_league(n_seasons=6, seed=seed)
    p = noisy_forecast(lg.true_probs, sd, seed=10_000 + seed) if sd > 0 else lg.true_probs
    m = murphy(p, lg.y, market_probs=lg.true_probs)
    return m["n_better"] + int(m["rows"][-1]["better"]), m["n_better"] + m["n_worse"] + int(m["rows"][-1]["better"]) + int(m["rows"][-1]["worse"])


def odds_rep(seed):
    lg = simulate_league(n_seasons=6, seed=seed)
    r = lg.true_probs
    # odds whose power de-vig with exponent 1.08 gives back the truth: o_k = 1 / r_k^(1/1.08), scaled to a 5% margin
    pi = r ** (1 / 1.08)
    odds = 1 / np.minimum(pi / pi.sum(axis=1, keepdims=True) * 1.05, 0.995)
    truth = devig(odds, "power", 1.08)
    rng = np.random.default_rng(20_000 + seed)
    y = np.array([rng.choice(3, p=x) for x in truth])
    p = noisy_forecast(truth, 0.15, seed=30_000 + seed)
    m = murphy(p, y, odds=odds)
    false = m["n_better"] + int(m["rows"][-1]["better"])
    return false, m["n_better"] + m["n_worse"] + int(m["rows"][-1]["better"]) + int(m["rows"][-1]["worse"])


def over_rep(args):
    seed, t = args
    lg = simulate_league(n_seasons=12, seed=seed)
    r = lg.true_probs
    q = noisy_forecast(r, 0.35, seed=40_000 + seed)
    p = sharpen(r, t)
    e = MarketEProcess(alpha=ALPHA)
    e.run(p, lg.y, market_probs=q)
    m = murphy(p, lg.y, market_probs=q)
    fav_or_long = [x for x in m["rows"][:-1] if x["worse"] and (x["prices"][0] >= 0.65 or x["prices"][1] <= 0.20)]
    return (bool(e.max_log_e >= np.log(1 / ALPHA)), bool(m["rows"][-1]["better"]), m["n_better"], m["n_worse"],
            bool(fav_or_long))


def main():
    t0 = time.time()
    out = {"alpha": ALPHA, "reps": REPS}
    with Pool(WORKERS) as pool:
        null = {}
        for sd in (0.0, 0.1, 0.3, 0.6):
            res = np.array(pool.map(null_rep, [(s, sd) for s in range(REPS)]))
            null[str(sd)] = {"any_false_better": float(np.mean(res[:, 0] > 0)),
                             "fdr_estimate": float(np.mean(np.where(res[:, 1] > 0, res[:, 0] / np.maximum(res[:, 1], 1), 0)))}
        out["market_is_truth"] = null
        print("market is the truth", null, flush=True)
        res = np.array(pool.map(odds_rep, range(REPS)))
        out["odds_power_1_08"] = {"any_false_better": float(np.mean(res[:, 0] > 0)),
                                  "fdr_estimate": float(np.mean(np.where(res[:, 1] > 0, res[:, 0] / np.maximum(res[:, 1], 1), 0)))}
        print("odds", out["odds_power_1_08"], flush=True)
        over = {}
        for t in (1.0, 1.3, 1.6, 2.0):
            res = pool.map(over_rep, [(s, t) for s in range(REPS)])
            a = np.array(res, dtype=float)
            over[str(t)] = {"information_yes": float(a[:, 0].mean()), "all_better": float(a[:, 1].mean()),
                            "mean_bands_better": float(a[:, 2].mean()), "mean_bands_worse": float(a[:, 3].mean()),
                            "favourite_or_longshot_band_worse": float(a[:, 4].mean())}
            print("sharpen", t, over[str(t)], flush=True)
        out["overconfidence"] = over
    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
