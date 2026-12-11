"""What if matches on the same matchday move together? False alarms of the per-event test, and the batch-robust fix.

The per-event information test (MarketEProcess) multiplies one betting factor per match. That is a test martingale
if, under the null, each result follows the market given everything before it, including the other results of
the same matchday. Matches played at the same time can move together (weather, a refereeing directive, a common
shock), and the market's prices do not condition on each other's results.

Worlds: outcomes have exactly the proportional de-vig of the odds as their marginal distribution (the null is true
match by match), joined on each matchday by a Gaussian copula with correlation rho: U_i = Phi(sqrt(rho) Z_day +
sqrt(1 - rho) e_i), and the result is home, draw or away as U_i falls in [0, q_home), [q_home, q_home + q_draw) or
above. rho = 0 is independence; positive rho makes home wins (and away wins) cluster within a day.

Models (all fixed before the matchday): the market itself, the market plus noise, the market pushed towards
longshots or favourites, and a "homer" that adds 0.15 to every home side's log-odds and takes it from the away side.
The homer leans the same way on every match, so its betting factors move together when results do.

Power: the market is the truth seen through noise and the model is the truth (a real edge), rho = 0 and 0.3.

Writes results/matchday_dependence.json. Usage: python experiments/matchday_dependence.py [reps] [workers]
"""

from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout._special import norm_cdf  # noqa: E402
from ladder_holdout.eprocess import BatchMarketEProcess, MarketEProcess, NullFamily, devig  # noqa: E402
from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league  # noqa: E402

ALPHA = 0.05
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
RHOS = (0.0, 0.1, 0.3, 0.6)
OUT = Path(__file__).resolve().parents[1] / "results" / "matchday_dependence.json"


def tilt(q: np.ndarray, a: float) -> np.ndarray:
    t = q ** a
    return t / t.sum(axis=1, keepdims=True)


def copula_outcomes(q: np.ndarray, rounds: np.ndarray, rho: float, rng) -> np.ndarray:
    z = rng.normal(size=int(rounds.max()) + 1)[rounds]
    u = np.asarray(norm_cdf(math.sqrt(rho) * z + math.sqrt(1 - rho) * rng.normal(size=len(rounds))))
    return np.minimum((u[:, None] > np.cumsum(q, axis=1)).sum(axis=1), q.shape[1] - 1)


def first_cross(path, bar: float) -> int | None:
    hit = np.flatnonzero(np.asarray(path) >= bar)
    return int(hit[0]) + 1 if hit.size else None


def null_rep(args) -> dict:
    rho, seed = args
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, 4, seed=seed)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=seed + 1)
    q = devig(odds, "multiplicative")
    y = copula_outcomes(q, lg.round_index, rho, rng)
    homer = q * np.exp([0.15, 0.0, -0.15])
    models = {"copy": q, "noise": noisy_forecast(q, 0.15, seed=seed + 2), "longshot": tilt(q, 0.7),
              "confident": tilt(q, 1.5), "homer": homer / homer.sum(axis=1, keepdims=True)}
    thr = math.log(1 / ALPHA)
    out = {}
    for name, p in models.items():
        ep = MarketEProcess(alpha=ALPHA, null=NullFamily.point())
        ep.run(p, y, odds=odds)
        bp = BatchMarketEProcess(alpha=ALPHA, null=NullFamily.point())
        bp.run(p, y, lg.round_index, odds=odds)
        out[f"per_event/{name}"] = ep.max_log_e >= thr
        out[f"batch/{name}"] = bp.max_log_e >= thr
    return out


def power_rep(args) -> dict:
    rho, seed = args
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, 6, seed=seed)
    truth = lg.true_probs
    odds, _ = market_odds(truth, noise_sd=0.12, margin=0.05, longshot_theta=1.0, seed=seed + 1)
    y = copula_outcomes(truth, lg.round_index, rho, rng)
    bar = math.log(1 / ALPHA)
    ep = MarketEProcess(alpha=ALPHA, null=NullFamily.point())
    bp = BatchMarketEProcess(alpha=ALPHA, null=NullFamily.point())
    return {"per_event": first_cross(ep.run(truth, y, odds=odds), bar),
            "batch": first_cross(bp.run(truth, y, lg.round_index, odds=odds), bar)}


def summarise(times: list, horizon: int) -> dict:
    t = np.sort([horizon + 1 if x is None else x for x in times])
    med = int(t[len(t) // 2])
    return {"detected": float(np.mean([x is not None for x in times])), "median_events": None if med > horizon else med}


def main() -> None:
    t0 = time.time()
    res: dict = {"alpha": ALPHA, "reps": REPS, "matches_per_record": 1520, "matches_per_matchday": 10,
                 "binomial_se_at_alpha": math.sqrt(ALPHA * (1 - ALPHA) / REPS), "false_alarms": {}, "power": {}}
    with Pool(WORKERS) as pool:
        for rho in RHOS:
            rows = pool.map(null_rep, [(rho, 1000 + r) for r in range(REPS)])
            res["false_alarms"][f"rho {rho:g}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            print(rho, res["false_alarms"][f"rho {rho:g}"], flush=True)
        for rho in (0.0, 0.3):
            rows = pool.map(power_rep, [(rho, 9000 + r) for r in range(max(REPS // 2, 50))])
            res["power"][f"rho {rho:g}"] = {k: summarise([r[k] for r in rows], 2280) for k in ("per_event", "batch")}
            print(rho, res["power"][f"rho {rho:g}"], flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"{res['seconds']} s")


if __name__ == "__main__":
    main()
