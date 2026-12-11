"""A bookmaker that changes its margin removal on every match: the per-match hull null (HullEProcess).

The margin-robust nulls before this one let the bookmaker's de-vig member change a few times over the record
(max_changes). A bookmaker who re-shades every single match (a different favourite-longshot tilt per fixture, per
league, per kick-off time) breaks them: with no switches the bookmaker's own belief looks like an edge, and allowing
many switches costs most of the power. HullEProcess bets with the numeraire e-variable of the convex hull of the
family at every match, so its null is "at every match the truth is some member, or some mixture of members, picked
with hindsight of everything before it". See THEORY.md section 2b.

Worlds (12 seasons = 4,560 simulated matches, 5% margin; the bookmaker's own belief has noise 0.12):
  per_match      the power theta is drawn afresh for every match, uniform in [0.95, 1.25]; the "model" is the
                 bookmaker's own belief, so it has no information
  per_match_mix  every match is shaded either by the power method (theta in [0.95, 1.25]) or by Shin's (z in
                 [0, 0.08]), half and half; truth and "model" are that match's de-vig of the quoted odds
  drift          theta changes at the start of 3 random seasons (as in drifting_margin.py); no information
  edge_per_match a real model (noise 0.06) against the per-match bookmaker
  edge_constant  a real model against a bookmaker with one theta (1.1) throughout: what the hull costs when the
                 simple null was true all along

Nulls compared:
  hull_power, hull_robust      HullEProcess with the power family (41 members) or power and Shin (66)
  power                        one power member for the whole record (MarketEProcess)
  power_drift3_season          up to 3 switches, at season starts only
  power_drift10                up to 10 switches anywhere
Writes results/per_match_null.json. Usage: python experiments/per_match_null.py [reps] [processes]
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

from ladder_holdout.eprocess import MarketEProcess, NullFamily, devig  # noqa: E402
from ladder_holdout.numeraire import HullEProcess  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 200
PROCS = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 4
SEASONS = 12
SEASON_LEN = 380
MARGIN = 0.05
ALPHA = 0.05
NULLS = ("hull_power", "hull_robust", "power", "power_drift3_season", "power_drift10")


def quote(fair: np.ndarray, theta: np.ndarray) -> np.ndarray:
    pi = fair ** (1.0 / theta[:, None])
    pi = pi / pi.sum(1, keepdims=True) * (1.0 + MARGIN)
    return 1.0 / np.minimum(pi, 0.995)


def season_theta(n: int, rng) -> np.ndarray:
    cuts = np.sort(rng.choice(np.arange(1, n // SEASON_LEN), 3, replace=False)) * SEASON_LEN
    vals = rng.uniform(0.95, 1.25, 4)
    th = np.empty(n)
    for j, (a, b) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, n])):
        th[a:b] = vals[j]
    return th


def rates(model, y, odds) -> dict:
    out = {}
    season = np.arange(len(y)) // SEASON_LEN
    for name in NULLS:
        if name.startswith("hull"):
            e = HullEProcess(alpha=ALPHA, null=NullFamily.power() if name == "hull_power" else NullFamily.robust())
            e.run(model, y, odds=odds)
        else:
            c = {"power": 0, "power_drift3_season": 3, "power_drift10": 10}[name]
            e = MarketEProcess(alpha=ALPHA, null=NullFamily.power(), max_changes=c)
            e.run(model, y, odds=odds, periods=season if name.endswith("season") else None)
        out[name] = bool(e.max_log_e >= math.log(1 / ALPHA))
    return out


def one_rep(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, SEASONS, seed=seed)
    n = len(lg.y)
    fair = noisy_forecast(lg.true_probs, 0.12, seed=seed + 1)
    th_match = rng.uniform(0.95, 1.25, n)
    odds_pm = quote(fair, th_match)
    res = {"per_match": rates(fair, draw_outcomes(fair, seed=seed + 2), odds_pm)}
    # half the matches Shin-shaded: the quoted odds are those whose Shin de-vig at z is the bookmaker's belief
    shin = rng.random(n) < 0.5
    odds_mix = quote(fair, th_match)
    truth_mix = fair.copy()
    z = rng.uniform(0.0, 0.08, n)
    for i in np.flatnonzero(shin):
        truth_mix[i] = devig(odds_mix[i:i + 1], "shin", float(z[i]))[0]
    res["per_match_mix"] = rates(truth_mix, draw_outcomes(truth_mix, seed=seed + 3), odds_mix)
    res["drift"] = rates(fair, draw_outcomes(fair, seed=seed + 6), quote(fair, season_theta(n, rng)))
    model = noisy_forecast(lg.true_probs, 0.06, seed=seed + 5)
    y_e = draw_outcomes(lg.true_probs, seed=seed + 4)
    res["edge_per_match"] = rates(model, y_e, odds_pm)
    res["edge_constant"] = rates(model, y_e, quote(fair, np.full(n, 1.1)))
    return res


def main() -> None:
    t0 = time.time()
    with Pool(PROCS) as pool:
        rows = pool.map(one_rep, range(REPS))
    out = {"synthetic": True, "reps": REPS, "matches": SEASON_LEN * SEASONS, "alpha": ALPHA, "margin": MARGIN,
           "rejection_rate": {}}
    for world in rows[0]:
        out["rejection_rate"][world] = {k: float(np.mean([r[world][k] for r in rows])) for k in NULLS}
        print(world, json.dumps(out["rejection_rate"][world]))
    out["seconds"] = round(time.time() - t0, 1)
    (Path(__file__).resolve().parents[1] / "results" / "per_match_null.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
