"""How many matches does it take to prove a real edge over the market?

Known-truth football (20 teams, 12 seasons, 4,560 matches). The bookmaker sees the truth through log-probability
noise of sd 0.12 and quotes odds with a 5% margin and a favourite-longshot bias (power 1.1). The model sees the
truth through its own, independent noise of sd `model_noise`. Smaller noise = more information = a real edge.

For each noise level we report:
- the exact expected gain per match (in log-loss units) of the model alone and of the best fixed blend with the
  market, computed from the true probabilities;
- the margin-robust e-process (power de-vig family 0.85 to 1.25, so the bias is not handed to it): share of runs
  that reach e >= 20 within the season block, and the median number of matches needed when it does;
- the margin-inclusive Kelly-wealth e-process (can a bettor make money at the quoted odds, 5% margin and all?);
- a single fixed-n Diebold-Mariano test of the model alone against the oracle de-vigged market (given the true
  bias for free, its best case) at three sample sizes.

The tests answer different questions. Diebold-Mariano asks "is the model alone more accurate than the market?";
the information e-process asks "is the market missing information that this model has?"; the Kelly test asks
"is that information worth more than the bookmaker's margin?". A model with the *same* noise as the market still adds information (the errors are independent), so a blend beats
the market even though the model alone does not: the e-process finds that, a model-alone DM test cannot.
Writes results/power.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.eprocess import KellyWealthEProcess, MarketEProcess, NullFamily  # noqa: E402
from ladder_holdout.inference import diebold_mariano  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league, true_gain  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
NOISES = [1.0, 0.18, 0.12, 0.09, 0.06, 0.03]
MARKET_NOISE = 0.12
DM_NS = [1000, 2280, 4560]
LAMS = np.linspace(0, 1, 41)


def logloss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))


def main() -> None:
    t0 = time.time()
    out = {"synthetic": True, "reps": REPS, "market_noise": MARKET_NOISE, "margin": 0.05, "longshot_theta": 1.1, "rows": []}
    for noise in NOISES:
        rej, stop, dm, g_alone, g_blend, lam_post = [], [], {k: [] for k in DM_NS}, [], [], []
        k_rej, k_logw = [], []
        for s in range(REPS):
            lg = simulate_league(20, 12, seed=s)
            odds, fair = market_odds(lg.true_probs, noise_sd=MARKET_NOISE, longshot_theta=1.1, seed=s + 10_000)
            y = draw_outcomes(lg.true_probs, seed=s + 20_000)
            model = noisy_forecast(lg.true_probs, noise, seed=s + 30_000)
            g_alone.append(true_gain(model, fair, lg.true_probs).mean())
            g_blend.append(max(true_gain(lam * model + (1 - lam) * fair, fair, lg.true_probs).mean() for lam in LAMS))
            e = MarketEProcess(null=NullFamily.power(0.85, 1.25, 41))
            path = e.run(model, y, odds=odds)
            hit = np.nonzero(path >= np.log(20))[0]
            rej.append(len(hit) > 0)
            if len(hit):
                stop.append(int(hit[0]) + 1)
            lam_post.append(e.lam_mean)
            kw = KellyWealthEProcess()
            kw.run(model, y, odds)
            k_rej.append(kw.rejected)
            k_logw.append(kw.summary()["best_bettor"]["log_wealth"])
            d = logloss(model, y) - logloss(fair, y)
            for k in DM_NS:
                dm[k].append(diebold_mariano(d[:k], np.zeros(k)).p_a_better < 0.05)
        row = {
            "model_noise": noise,
            "true_gain_alone_per_match": float(np.mean(g_alone)),
            "true_gain_best_blend_per_match": float(np.mean(g_blend)),
            "eprocess_power": float(np.mean(rej)),
            "eprocess_median_matches": float(np.median(stop)) if stop else None,
            "eprocess_lambda_posterior_mean": float(np.mean(lam_post)),
            "kelly_profit_test_power": float(np.mean(k_rej)),
            "kelly_best_bettor_log_wealth_mean": float(np.mean(k_logw)),
            "dm_power": {str(k): float(np.mean(v)) for k, v in dm.items()},
        }
        out["rows"].append(row)
        print(json.dumps(row))
    out["seconds"] = round(time.time() - t0, 1)
    (Path(__file__).resolve().parents[1] / "results" / "power.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
