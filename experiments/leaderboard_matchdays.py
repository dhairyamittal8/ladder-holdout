"""The leaderboard when matches on the same matchday move together: per-event settling against settling by matchday.

Same worlds as experiments/matchday_dependence.py: every result follows the market's fair price exactly, joined on
each matchday of 10 by a Gaussian copula with correlation rho, so no model has an edge. Three models with no
information join the board at the start (a home bias, a push towards longshots, an overconfident sharpening); a
fourth model, the truth, joins in the power worlds, where the market sees the truth through noise.

For each board (per event, or settled by matchday with batch=) we count runs with any false certification, and in
the power worlds the share of runs where the truth was certified.

Writes results/leaderboard_matchdays.json. Usage: python experiments/leaderboard_matchdays.py [reps] [workers]
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from matchday_dependence import copula_outcomes, tilt  # noqa: E402

from ladder_holdout.eprocess import NullFamily, devig  # noqa: E402
from ladder_holdout.multiple import Leaderboard  # noqa: E402
from ladder_holdout.simulate import market_odds, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
RHOS = (0.0, 0.3, 0.6)
OUT = Path(__file__).resolve().parents[1] / "results" / "leaderboard_matchdays.json"


def board_run(models: dict, y, q, rounds, batched: bool, scope: str) -> dict:
    b = Leaderboard(null=NullFamily.point(), scope=scope)
    for name in models:
        b.submit(name)
    for i in range(len(y)):
        b.event(int(y[i]), {n: p[i] for n, p in models.items()}, market_probs=q[i],
                batch=int(rounds[i]) if batched else None)
    b.flush()
    return {r["model"]: r["certified"] for r in b.table()}


def rep(args) -> dict:
    rho, seed = args
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, 4, seed=seed)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=seed + 1)
    q = devig(odds, "multiplicative")
    y = copula_outcomes(q, lg.round_index, rho, rng)
    homer = q * np.exp([0.15, 0.0, -0.15])
    null_models = {"homer": homer / homer.sum(axis=1, keepdims=True), "longshot": tilt(q, 0.7),
                   "confident": tilt(q, 1.5)}
    # power world: the market is the truth seen through noise, the model is the truth
    truth = lg.true_probs
    o2, _ = market_odds(truth, noise_sd=0.15, margin=0.05, longshot_theta=1.0, seed=seed + 2)
    q2 = devig(o2, "multiplicative")
    y2 = copula_outcomes(truth, lg.round_index, rho, rng)
    out = {}
    for scope in ("model", "board"):
        for batched in (False, True):
            key = f"{scope}/{'matchday' if batched else 'per event'}"
            c = board_run(null_models, y, q, lg.round_index, batched, scope)
            out[key + "/false"] = any(c.values())
            out[key + "/power"] = board_run({"truth": truth}, y2, q2, lg.round_index, batched, scope)["truth"]
    return {"rho": rho, **out}


def main() -> None:
    t0 = time.time()
    jobs = [(rho, 40_000 + i) for rho in RHOS for i in range(REPS)]
    with Pool(WORKERS) as pool:
        res = pool.map(rep, jobs, chunksize=4)
    table = {}
    for rho in RHOS:
        rows = [r for r in res if r["rho"] == rho]
        keys = [k for k in rows[0] if k != "rho"]
        table[str(rho)] = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out = {"reps": REPS, "matches": 1520, "matchday_size": 10, "alpha": 0.05, "null": "point (fair price given)",
           "table": table, "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=1))
    for rho, row in table.items():
        print(f"rho {rho}: " + ", ".join(f"{k} {v:.1%}" for k, v in row.items()))


if __name__ == "__main__":
    main()
