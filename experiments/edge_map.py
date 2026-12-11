"""Where is the edge? Slicing a record into segments, honestly.

Known-truth leagues, 12 seasons (4,560 matches). In the "local edge" world the bookmaker is sharp (its fair
price is the truth) except on matches with a strong true favourite (true probability >= 0.6, about a fifth of
matches), where it sees the truth through noise of sd 0.2. The model sees the truth on those matches (noise
0.03) and copies the bookmaker elsewhere. In the "no edge" world the bookmaker is sharp everywhere and the model
is a decent but redundant forecaster (noise 0.1). Odds carry a 5% margin and a longshot bias (power 1.1); the
information test uses the margin-robust union null.

edge_map's 22 default segments here (all; which outcome the model leans to; favourite strength; disagreement size;
one per season)
are tested three ways: the usual analyst's slice-and-look (a one-sided t-test per segment of the log-loss gain over
the proportionally de-vigged price, p < 0.05), each segment's e-value on its own at e >= 20, and the map's
weighted e-BH (half the budget on the whole record). A segment's null is true exactly when it contains no match where the bookmaker is noisy, so false
certifications are counted against the truth. Writes results/edge_map.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.edgemap import default_segments, edge_map  # noqa: E402
from ladder_holdout._special import norm_sf  # noqa: E402
from ladder_holdout.eprocess import devig  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEASONS = 12


def world(edge: bool, seed: int):
    lg = simulate_league(20, SEASONS, seed=seed)
    t = lg.true_probs
    strong = t.max(1) >= 0.6
    fair = np.where(strong[:, None], noisy_forecast(t, 0.2, seed=seed + 1), t) if edge else t
    pi = fair ** (1 / 1.1)
    odds = 1 / np.minimum(pi / pi.sum(1, keepdims=True) * 1.05, 0.995)
    y = draw_outcomes(t, seed=seed + 2)
    if edge:
        model = np.where(strong[:, None], noisy_forecast(t, 0.03, seed=seed + 3), fair)
    else:
        model = noisy_forecast(t, 0.1, seed=seed + 3)
    noisy = strong if edge else np.zeros(len(y), dtype=bool)
    return model, y, odds, noisy, [i // 380 + 1 for i in range(len(y))]


def one(edge: bool, seed: int) -> dict:
    model, y, odds, noisy, periods = world(edge, seed)
    r = edge_map(model, y, odds=odds, periods=periods)
    q = devig(odds, "multiplicative")
    segs = default_segments(model / model.sum(1, keepdims=True), q, periods=periods)
    null = {name: not noisy[mask].any() for name, mask in segs.items()}
    rows = {row["segment"]: row for row in r["rows"]}
    gain = np.log(model[np.arange(len(y)), y]) - np.log(q[np.arange(len(y)), y])
    ttest = {}
    for n in rows:
        g = gain[segs[n]]
        z = g.mean() / (g.std(ddof=1) / np.sqrt(len(g)))
        ttest[n] = bool(norm_sf(z) < 0.05)
    naive = {n: rows[n]["e_value"] >= 20 for n in rows}
    ebh = {n: rows[n]["certified"] for n in rows}
    out = {}
    for name, rej in (("t_test_each", ttest), ("each_at_20", naive), ("edge_map", ebh)):
        fals = sum(rej[n] and null[n] for n in rows)
        tot = sum(rej.values())
        out[name] = {"fdp": fals / max(tot, 1), "any_false": fals > 0, "certified": tot,
                     "strong_fav_segment": rej["market favourite >= 0.60"], "all": rej["all"],
                     "weak_fav_segment": rej["market favourite < 0.45"]}
    return out


def main() -> None:
    t0 = time.time()
    res = {"synthetic": True, "reps": REPS, "seasons": SEASONS, "segments": 22, "alpha": 0.05, "worlds": {}}
    for edge in (False, True):
        rows = [one(edge, 1000 * edge + s) for s in range(REPS)]
        w = {}
        for m in ("t_test_each", "each_at_20", "edge_map"):
            w[m] = {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0][m]}
        res["worlds"]["local_edge" if edge else "no_edge"] = w
        print("local_edge" if edge else "no_edge", json.dumps(w))
    res["seconds"] = round(time.time() - t0, 1)
    (Path(__file__).resolve().parents[1] / "results" / "edge_map.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
