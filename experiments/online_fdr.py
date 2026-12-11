"""An always-open leaderboard: 150 models submitted over ten seasons, certified while the season runs.

Two leagues are played side by side, 20 teams each, ten seasons (380 rounds, 3,800 matches per league).
League A has an efficient market (its fair price is the truth), so no model trading against it has an edge.
League B's market sees the truth through noise (sd 0.12), so a model that sees the truth more sharply has one.

150 models are submitted at random rounds in the first 70% of the run, one at a time, the way an agent or a
research team keeps trying ideas. 128 are for league A (no edge possible): small tilts of the market ("these teams
are underrated", "draws are mispriced") and independent noisy views of the truth (sd 0.05 to 0.3, good forecasters
with nothing the market lacks). 22 are for league B with a real edge (noise sd 0.03, 0.06 or 0.09). Every model is
scored only on matches after its submission, by its own margin-free e-process against its league's market. All
league-A models are scored on the same matches, so their evidence is strongly dependent.

The board looks after every round. Methods, all at alpha = 0.05:
  each at 20         certify a model once its own e-value reaches 20 (each test is valid on its own)
  online Bonferroni  certify model j once e_j >= 150 / alpha (alpha spent equally, family-wise control)
  e-LOND             asynchronous e-LOND on the current e-values, default shares (number of models not fixed);
                     valid here because every null model trades league A, whose outcomes the league-B models
                     cannot predict (the "board" scope of ladder_holdout.multiple)
  e-LOND, m known    the same with equal shares 1/150
  e-LOND per model   e-LOND on the step-adjusted running maximum (the "model" scope: valid for each model's own
                     null, "this model adds nothing to its market", even when sharp models trade the same market)
  e-BH at the end    batch e-BH on the final e-values after the last round (not live)
Reported: FDR (mean share of certified models that have no edge), the chance of at least one false certification,
power (share of real-edge models certified) and the median number of rounds from submission to certification.
Writes results/online_fdr.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import MarketEProcess  # noqa: E402
from ladder_holdout.multiple import OnlineEFDR, e_bh, lond_adjust, uniform_gamma  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEASONS = 10
M, M_EDGE = 150, 22
ALPHA = 0.05
TILT = 0.03
METHODS = ("each_at_20", "online_bonferroni", "e_lond", "e_lond_m_known", "e_lond_model", "e_lond_model_m_known",
           "e_bh_end")


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def tilt(market, home, away, rng):
    lm = np.log(market)
    kind = rng.integers(3)
    if kind == 0:
        eff = rng.normal(0, TILT, int(max(home.max(), away.max())) + 1)
        lm = lm.copy()
        lm[:, 0] += eff[home] - eff[away]
        lm[:, 2] += eff[away] - eff[home]
    elif kind == 1:
        lm = lm + rng.normal(0, TILT / 2, 3)[None, :]
    else:
        lm = lm * (1 + rng.normal(0, TILT / 2))
    return softmax(lm)


def simulate(seed: int):
    """Every model's log e-value at the end of each round (0 before it is submitted), submission rounds, edge flags."""
    rng = np.random.default_rng(seed)
    la = simulate_league(20, SEASONS, seed=seed)
    lb = simulate_league(20, SEASONS, seed=seed + 50_000)
    mkt_a = la.true_probs  # efficient
    mkt_b = noisy_forecast(lb.true_probs, 0.12, seed=seed + 1)
    ya = draw_outcomes(la.true_probs, seed=seed + 2)
    yb = draw_outcomes(lb.true_probs, seed=seed + 3)
    rounds = int(la.round_index.max()) + 1
    edge = np.zeros(M, dtype=bool)
    edge[rng.choice(M, M_EDGE, replace=False)] = True
    sub = np.sort(rng.integers(0, int(0.7 * rounds), M))  # submission rounds, in order
    paths = np.zeros((M, rounds))  # log e at the end of each round (0 before submission)
    for j in range(M):
        start = sub[j]
        if edge[j]:
            lg, mkt, y = lb, mkt_b, yb
            model = noisy_forecast(lb.true_probs, [0.03, 0.06, 0.09][j % 3], seed=seed * 1000 + j)
        else:
            lg, mkt, y = la, mkt_a, ya
            if j % 2:
                model = tilt(mkt_a, la.home, la.away, rng)
            else:
                model = noisy_forecast(la.true_probs, float(rng.uniform(0.05, 0.3)), seed=seed * 1000 + j)
        use = lg.round_index >= start
        e = MarketEProcess(alpha=ALPHA)
        path = e.run(model[use], y[use], market_probs=mkt[use])
        r = lg.round_index[use]
        last = np.searchsorted(r, np.arange(start, rounds), side="right") - 1  # last match index of each round
        paths[j, start:] = path[last]
    return paths, sub, edge, rounds


def one_rep(seed: int) -> dict:
    paths, sub, edge, rounds = simulate(seed)
    # live boards: hypothesis j exists from its submission round on
    certs = {k: np.full(M, -1) for k in METHODS}
    boards = {"e_lond": OnlineEFDR(ALPHA), "e_lond_m_known": OnlineEFDR(ALPHA, uniform_gamma(M))}
    model_boards = {"e_lond_model": OnlineEFDR(ALPHA), "e_lond_model_m_known": OnlineEFDR(ALPHA, uniform_gamma(M))}
    runmax = np.maximum.accumulate(paths, axis=1)
    added = 0
    for t in range(rounds):
        while added < M and sub[added] <= t:
            for b in (*boards.values(), *model_boards.values()):
                b.add()
            added += 1
        if added == 0:
            continue
        cur = np.exp(np.minimum(paths[:added, t], 700.0))
        for name, b in boards.items():
            for j in b.update(cur):
                certs[name][j] = t
        mx = np.exp(np.minimum(runmax[:added, t], 700.0))
        for name, b in model_boards.items():
            for j in b.update(lond_adjust(mx, np.array(b.shares), ALPHA)):
                certs[name][j] = t
        for j in np.nonzero((certs["each_at_20"][:added] < 0) & (cur >= 1 / ALPHA))[0]:
            certs["each_at_20"][j] = t
        for j in np.nonzero((certs["online_bonferroni"][:added] < 0) & (cur >= M / ALPHA))[0]:
            certs["online_bonferroni"][j] = t
    final = e_bh(np.exp(np.minimum(paths[:, -1], 700.0)), ALPHA)
    certs["e_bh_end"] = np.where(final, rounds - 1, -1)
    out = {}
    for k, c in certs.items():
        rej = c >= 0
        out[k] = {"fdp": float((rej & ~edge).sum() / max(rej.sum(), 1)), "any_false": bool((rej & ~edge).any()),
                  "power": float((rej & edge).sum() / M_EDGE), "certified": int(rej.sum()),
                  "delays": (c[rej & edge] - sub[rej & edge]).tolist()}
    return out


def main() -> None:
    t0 = time.time()
    rows = [one_rep(s) for s in range(REPS)]
    res = {"synthetic": True, "reps": REPS, "models": M, "real_edge_models": M_EDGE, "alpha": ALPHA, "seasons": SEASONS,
           "rounds": 380, "methods": {}}
    for k in METHODS:
        d = [x for r in rows for x in r[k]["delays"]]
        res["methods"][k] = {
            "fdr": float(np.mean([r[k]["fdp"] for r in rows])),
            "p_any_false": float(np.mean([r[k]["any_false"] for r in rows])),
            "power": float(np.mean([r[k]["power"] for r in rows])),
            "mean_certified": float(np.mean([r[k]["certified"] for r in rows])),
            "median_rounds_to_certify": float(np.median(d)) if d else None,
        }
        print(k, json.dumps(res["methods"][k]))
    res["seconds"] = round(time.time() - t0, 1)
    (Path(__file__).resolve().parents[1] / "results" / "online_fdr.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
