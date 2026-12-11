"""The garden of forking paths: an agent tries 200 betting-model ideas on one backtest and reports the best.

World A (null). The market's fair price is the truth. The agent builds 200 plausible-looking variants ("this team
is underrated at home", "draws are underpriced in this league", ...): each is the market price tilted by a random
team or outcome effect. None has any edge. It backtests all of them on 6 seasons (2,280 matches) and keeps the
variant with the best log loss. What does each referee say about the winner?

World B (one real idea). The market sees the truth with noise; 199 variants are still noise, one variant blends in
a forecaster that genuinely knows more. Does each referee find it?

Referees:
  naive DM      Diebold-Mariano p < 0.05 for the in-sample winner, ignoring the search
  Bonferroni    the same test at 0.05 / 200
  Hansen SPA    consistent p < 0.05, accounts for the whole search and for correlation between variants
  DSR           deflated Sharpe ratio of the winner's per-match gains > 0.95, n_trials = 200
  forward       the winner is committed before the next 6 seasons and run through the margin-free e-process
                (the proof-of-edge route); rejects if e >= 20 at any time
Also reported: the probability of backtest overfitting (CSCV) across the 200 variants.
Writes results/agent_search.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import MarketEProcess  # noqa: E402
from ladder_holdout.inference import diebold_mariano, spa_test  # noqa: E402
from ladder_holdout.sharpe import deflated_sharpe, pbo_cscv  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
M = 200
SEASONS = 6  # per period; the forward period is another 6 seasons
BOOT = 400
TILT = 0.03  # small tweaks, as real "ideas" usually are: each costs little in expectation, so luck can make one look good


def logloss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def variants(market, home, away, rng, m):
    """m no-information tilts of the market: random team strength tweaks and outcome biases."""
    out = []
    n_teams = int(max(home.max(), away.max())) + 1
    lm = np.log(market)
    for _ in range(m):
        kind = rng.integers(3)
        z = lm.copy()
        if kind == 0:  # "these teams are underrated"
            eff = rng.normal(0, TILT, n_teams)
            z[:, 0] += eff[home] - eff[away]
            z[:, 2] += eff[away] - eff[home]
        elif kind == 1:  # "draws / home wins are mispriced"
            z += rng.normal(0, TILT / 2, 3)[None, :]
        else:  # "favourites are under/over-priced": temperature tilt
            z *= 1 + rng.normal(0, TILT / 2)
        out.append(softmax(z))
    return out


def one_rep(seed: int, world: str) -> dict:
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, 2 * SEASONS, seed=seed)
    n = len(lg.y) // 2
    if world == "null":
        market = noisy_forecast(lg.true_probs, 0.0, seed=seed)  # market = truth
        truth = market
    else:
        truth = lg.true_probs
        market = noisy_forecast(truth, 0.12, seed=seed + 1)
    y = draw_outcomes(truth, seed=seed + 2)
    cands = variants(market, lg.home, lg.away, rng, M)
    if world == "edge":
        cands[-1] = 0.5 * market + 0.5 * noisy_forecast(truth, 0.06, seed=seed + 3)
    tr, te = slice(0, n), slice(n, 2 * n)
    L_mk = logloss(market[tr], y[tr])
    L = np.stack([logloss(c[tr], y[tr]) for c in cands], axis=1)
    gains = L_mk[:, None] - L
    best = int(np.argmax(gains.mean(0)))
    p_dm = diebold_mariano(L[:, best], L_mk).p_a_better
    spa = spa_test(L_mk, L, reps=BOOT, seed=seed)
    sr = gains.mean(0) / gains.std(0, ddof=1)
    dsr = deflated_sharpe(gains[:, best], n_trials=M, trial_sharpes=sr).dsr
    pbo = pbo_cscv(gains, n_blocks=10).pbo
    e = MarketEProcess()
    e.run(cands[best][te], y[te], market_probs=market[te])
    return {"naive": p_dm < 0.05, "bonferroni": p_dm < 0.05 / M, "spa": spa.p_consistent < 0.05, "dsr": dsr > 0.95,
            "forward": e.rejected, "pbo": pbo, "picked_real_idea": world == "edge" and best == M - 1,
            "in_sample_gain": float(gains[:, best].mean())}


def main() -> None:
    t0 = time.time()
    out = {"synthetic": True, "reps": REPS, "variants": M, "tilt_sd": TILT, "matches_backtest": 380 * SEASONS, "matches_forward": 380 * SEASONS, "worlds": {}}
    for world in ("null", "edge"):
        rows = [one_rep(s, world) for s in range(REPS)]
        summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out["worlds"][world] = summ
        print(world, json.dumps(summ))
    out["seconds"] = round(time.time() - t0, 1)
    (Path(__file__).resolve().parents[1] / "results" / "agent_search.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
