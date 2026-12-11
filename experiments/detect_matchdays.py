"""The late-edge detector when results on a matchday move together: per event against settled by matchday.

No-edge worlds as in experiments/matchday_dependence.py (every result follows the market's fair price, joined on
each matchday of 10 by a Gaussian copula with correlation rho); the model leans to the home side on every match.
Late-edge worlds: the market is the truth until the middle of the record, then sees it through noise, while the
model sees the truth through noise before and almost exactly after; outcomes follow the truth with the same copula.
Records of 12 seasons (4,560 matches, change at 2,280). Detectors: horizon = the record (4,560 matches, or its 456 matchdays), alpha = 0.05, point null.

Writes results/detect_matchdays.json. Usage: python experiments/detect_matchdays.py [reps] [workers]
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

from matchday_dependence import copula_outcomes  # noqa: E402

from ladder_holdout.detect import detect  # noqa: E402
from ladder_holdout.eprocess import devig  # noqa: E402
from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
RHOS = (0.0, 0.3, 0.6)
OUT = Path(__file__).resolve().parents[1] / "results" / "detect_matchdays.json"


def rep(args) -> dict:
    rho, seed = args
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, 12, seed=seed)
    rounds = lg.round_index
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=seed + 1)
    q = devig(odds, "multiplicative")
    y = copula_outcomes(q, rounds, rho, rng)
    homer = q * np.exp([0.15, 0.0, -0.15])
    homer /= homer.sum(axis=1, keepdims=True)
    out = {"rho": rho}
    out["false/per event"] = detect(homer, y, market_probs=q)["alarmed"]
    out["false/by matchday"] = detect(homer, y, market_probs=q, batches=rounds)["alarmed"]
    truth = lg.true_probs
    cut = len(truth) // 2
    mkt = truth.copy()
    mkt[cut:] = noisy_forecast(truth, 0.15, seed=seed + 2)[cut:]
    model = noisy_forecast(truth, 0.15, seed=seed + 3)
    model[cut:] = noisy_forecast(truth, 0.02, seed=seed + 4)[cut:]
    y2 = copula_outcomes(truth, rounds, rho, rng)
    for key, kw in (("per event", {}), ("by matchday", {"batches": rounds})):
        r = detect(model, y2, market_probs=mkt, **kw)
        found = r["alarmed"] and r["alarm_at"] >= cut
        out[f"late edge found/{key}"] = found
        out[f"delay/{key}"] = (r["alarm_at"] - cut) if found else None
        out[f"early alarm/{key}"] = r["alarmed"] and r["alarm_at"] < cut
    return out


def main() -> None:
    t0 = time.time()
    jobs = [(rho, 50_000 + i) for rho in RHOS for i in range(REPS)]
    with Pool(WORKERS) as pool:
        res = pool.map(rep, jobs, chunksize=8)
    table = {}
    for rho in RHOS:
        rows = [r for r in res if r["rho"] == rho]
        row = {}
        for k in rows[0]:
            if k == "rho":
                continue
            if k.startswith("delay/"):
                d = [r[k] for r in rows if r[k] is not None]
                row[k] = float(np.median(d)) if d else None
            else:
                row[k] = float(np.mean([r[k] for r in rows]))
        table[str(rho)] = row
    out = {"reps": REPS, "matches": 4560, "matchday_size": 10, "alpha": 0.05, "change_at": 2280, "table": table,
           "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=1))
    for rho, row in table.items():
        print(f"rho {rho}: " + ", ".join(f"{k} {v:.1%}" if v is not None and v <= 1 else f"{k} {v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
