"""Two ways to fool yourself that a model beats the market, and whether each test survives them.

Scenario 1, peeking. The market is right (outcomes are drawn from its fair price) and the model has no extra
information. A researcher checks a Diebold-Mariano test every 20 matches from match 100 on and stops as soon as p < 0.05. The
e-process is checked after every single match.

Scenario 2, choosing the margin removal. Bookmaker odds carry a 5% margin and a favourite-longshot bias. The
truth is the bookmaker's own belief, recovered exactly by the power de-vig with theta = 1.1. The "model" is that
same belief: it has zero information beyond the market, it just strips the margin better than the proportional
method. Every test that benchmarks against proportional de-vigging calls this an edge. The margin-robust
e-process should not.

Simulated football: 20 teams, 12 double round-robin seasons (4,560 matches), Poisson goals, drifting strengths.
Writes results/peeking.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import MarketEProcess, NullFamily, devig  # noqa: E402
from ladder_holdout.inference import diebold_mariano  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league  # noqa: E402

ALPHA = 0.05
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
LOOK_EVERY = 20
MODEL_NOISE = 0.02
FIRST_LOOK = 100
SEASONS = 12
THETA = 1.1


def logloss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))


def run_rep(seed: int) -> dict:
    lg = simulate_league(20, SEASONS, seed=seed)
    odds, fair = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=THETA, seed=seed + 10_000)
    y = draw_outcomes(fair, seed=seed + 20_000)  # null: the market's own belief is the truth
    n = len(y)
    looks = np.arange(FIRST_LOOK, n + 1, LOOK_EVERY)

    # Scenario 1: fair price given directly; model = fair price plus small noise (no extra information)
    model = noisy_forecast(fair, MODEL_NOISE, seed=seed + 30_000)
    d1 = logloss(model, y) - logloss(fair, y)
    dm_fixed_1 = diebold_mariano(d1, np.zeros(n)).p_a_better < ALPHA
    dm_peek_1 = any(diebold_mariano(d1[:k], np.zeros(k)).p_a_better < ALPHA for k in looks)
    e1 = MarketEProcess(alpha=ALPHA)
    e1.run(model, y, market_probs=fair)

    # Scenario 2: odds with margin and longshot bias; model = the market's own belief (perfect de-vig, nothing else)
    prop = devig(odds, "multiplicative")
    d2 = logloss(fair, y) - logloss(prop, y)
    dm_fixed_2 = diebold_mariano(d2, np.zeros(n)).p_a_better < ALPHA
    e2_point = MarketEProcess(alpha=ALPHA, null=NullFamily.point())
    e2_point.run(fair, y, odds=odds)
    e2_robust = MarketEProcess(alpha=ALPHA, null=NullFamily.power(0.85, 1.25, 41))
    e2_robust.run(fair, y, odds=odds)
    return {
        "s1_dm_fixed": dm_fixed_1, "s1_dm_peek": dm_peek_1, "s1_eprocess": e1.rejected,
        "s2_dm_fixed": dm_fixed_2, "s2_e_point": e2_point.rejected, "s2_e_robust": e2_robust.rejected,
        "s2_theta_hat": e2_robust.theta_hat,
    }


def main() -> None:
    t0 = time.time()
    rows = [run_rep(s) for s in range(REPS)]
    keys = [k for k in rows[0] if k != "s2_theta_hat"]
    rate = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    se = {k: math.sqrt(rate[k] * (1 - rate[k]) / REPS) for k in keys}
    out = {
        "synthetic": True, "reps": REPS, "alpha": ALPHA, "matches_per_rep": 20 * 19 * SEASONS, "look_every": LOOK_EVERY, "first_look": FIRST_LOOK, "model_noise_s1": MODEL_NOISE,
        "true_longshot_theta": THETA, "false_positive_rate": rate, "se": se,
        "theta_hat_mean": float(np.mean([r["s2_theta_hat"] for r in rows])), "seconds": round(time.time() - t0, 1),
    }
    path = Path(__file__).resolve().parents[1] / "results" / "peeking.json"
    path.write_text(json.dumps(out, indent=1))
    for k in keys:
        print(f"{k:14s} false positive rate {rate[k]:.3f} (se {se[k]:.3f})")
    print(f"theta_hat mean {out['theta_hat_mean']:.3f}; {out['seconds']}s")


if __name__ == "__main__":
    main()
