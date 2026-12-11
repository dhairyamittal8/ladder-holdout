"""When the bookmaker's margin removal is not one fixed formula: drifting bias and a different de-vig method.

The margin-robust null of v0.4 assumes one de-vig member (power method, one theta) fits the whole record. Real
books change how they shade longshots between seasons, and some are closer to Shin's model than to the power
method. Then a "model" that is nothing but the bookmaker's own belief can look like an edge again. This experiment
measures that and the two fixes:

  robust null   power and Shin de-vig families together (NullFamily.robust(), 66 members)
  drift null    the null member may switch up to C times over the record (MarketEProcess(max_changes=C));
                the denominator is the best member path, found by a Viterbi step per match. "_season" variants
                allow switches only at season starts (periods=season labels), which costs much less power

Scenarios (each 12 seasons = 4,560 simulated matches, 5% margin):
  drift   the bookmaker's power theta changes at the start of 3 random seasons, each new theta uniform in
          [0.95, 1.25]; the "model" is the bookmaker's own belief (no information)
  drift_mid  the same, but the changes fall at random matches, not season starts (tests the season-only null
          when its assumption is wrong)
  shin    the truth is the Shin de-vig (z = 0.04) of the quoted odds; "model" = that truth (no information)
  edge    a real model (noise 0.06 against a 0.12-noise bookmaker) under drifting theta: what does each fix
          cost in power?

Reports the rejection rate at alpha = 0.05 for each null. Writes results/drifting_margin.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import MarketEProcess, NullFamily, devig  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEASONS = 12
MARGIN = 0.05
CHANGES = 3

NULLS = {
    "point": (NullFamily.point(), 0, False),
    "power": (NullFamily.power(), 0, False),
    "robust": (NullFamily.robust(), 0, False),
    "power_drift3": (NullFamily.power(), 3, False),
    "power_drift3_season": (NullFamily.power(), 3, True),
    "robust_drift3_season": (NullFamily.robust(), 3, True),
    "power_drift10": (NullFamily.power(), 10, False),
}
SEASON_LEN = 380


def quote(fair: np.ndarray, theta: np.ndarray) -> np.ndarray:
    pi = fair ** (1.0 / theta[:, None])
    pi = pi / pi.sum(1, keepdims=True) * (1.0 + MARGIN)
    return 1.0 / np.minimum(pi, 0.995)


def theta_path(n: int, rng, at_season_start: bool = True) -> np.ndarray:
    if at_season_start:
        cuts = np.sort(rng.choice(np.arange(1, n // SEASON_LEN), CHANGES, replace=False)) * SEASON_LEN
    else:
        cuts = np.sort(rng.choice(np.arange(200, n - 200), CHANGES, replace=False))
    vals = rng.uniform(0.95, 1.25, CHANGES + 1)
    th = np.empty(n)
    for j, (a, b) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, n])):
        th[a:b] = vals[j]
    return th


def rates(model, y, odds) -> dict:
    out = {}
    season = np.arange(len(y)) // SEASON_LEN
    for name, (fam, c, by_season) in NULLS.items():
        e = MarketEProcess(null=fam, max_changes=c)
        e.run(model, y, odds=odds, periods=season if by_season else None)
        out[name] = e.rejected
    return out


def one_rep(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, SEASONS, seed=seed)
    n = len(lg.y)
    th = theta_path(n, rng)
    fair = noisy_forecast(lg.true_probs, 0.12, seed=seed + 1)
    odds = quote(fair, th)
    res = {}
    # drift: the bookmaker's belief is the truth; the model is that belief
    y = draw_outcomes(fair, seed=seed + 2)
    res["drift"] = rates(fair, y, odds)
    odds_m = quote(fair, theta_path(n, rng, at_season_start=False))
    y_m = draw_outcomes(fair, seed=seed + 6)
    res["drift_mid"] = rates(fair, y_m, odds_m)
    # shin: the quoted odds are Shin-shaded; truth and model are the Shin de-vig
    odds_s = quote(fair, np.full(n, 1.1))
    truth_s = devig(odds_s, "shin", 0.04)
    y_s = draw_outcomes(truth_s, seed=seed + 3)
    res["shin"] = rates(truth_s, y_s, odds_s)
    # edge: real information, drifting theta
    y_e = draw_outcomes(lg.true_probs, seed=seed + 4)
    model = noisy_forecast(lg.true_probs, 0.06, seed=seed + 5)
    res["edge"] = rates(model, y_e, odds)
    return res


def main() -> None:
    t0 = time.time()
    rows = [one_rep(s) for s in range(REPS)]
    out = {"synthetic": True, "reps": REPS, "matches": 380 * SEASONS, "theta_changes": CHANGES, "alpha": 0.05,
           "nulls": {k: {"family": v[0].method, "members": len(v[0].params), "max_changes": v[1], "season_only": v[2]}
                     for k, v in NULLS.items()},
           "rejection_rate": {}}
    for sc in ("drift", "drift_mid", "shin", "edge"):
        out["rejection_rate"][sc] = {k: float(np.mean([r[sc][k] for r in rows])) for k in NULLS}
        print(sc, json.dumps(out["rejection_rate"][sc]))
    out["seconds"] = round(time.time() - t0, 1)
    (Path(__file__).resolve().parents[1] / "results" / "drifting_margin.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
