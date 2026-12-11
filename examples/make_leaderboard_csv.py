"""Write examples/out/leaderboard.csv: twelve models submitted at different times against one bookmaker.

    python examples/make_leaderboard_csv.py
    ladder-holdout leaderboard examples/out/leaderboard.csv --max-models 12

Six simulated seasons (2,280 matches). The bookmaker sees the truth with noise 0.15, a 5% margin and shaded
longshots. Two models see the truth more sharply (noise 0.04 and 0.03): real information. Ten are small tilts of
the bookmaker's own prices ("home teams are underrated", "draws are mispriced"): no information at all, the kind of
idea that looks good on one backtest. Models join at different rounds; their cells are empty before they join.
Synthetic data, so the right answer is known.
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ladder_holdout.eprocess import devig  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league  # noqa: E402


def main(path: Path = ROOT / "examples" / "out" / "leaderboard.csv") -> Path:
    rng = np.random.default_rng(31)
    lg = simulate_league(20, 6, seed=31)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.15, margin=0.05, longshot_theta=1.1, seed=32)
    y = draw_outcomes(lg.true_probs, seed=33)
    base = np.log(devig(odds, "multiplicative"))
    models, joins = {}, {}
    models["sharp_a"], joins["sharp_a"] = noisy_forecast(lg.true_probs, 0.04, seed=34), 0
    models["sharp_b"], joins["sharp_b"] = noisy_forecast(lg.true_probs, 0.03, seed=35), 400
    for i in range(10):
        z = base + rng.normal(0, 0.03, 3)[None, :]
        models[f"idea_{i + 1:02d}"] = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        joins[f"idea_{i + 1:02d}"] = int(rng.integers(0, 1500))
    sfx = ["h", "d", "a"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "outcome", *(f"m.{m}.{k}" for m in models for k in sfx), *(f"odds_{k}" for k in sfx)])
        for t in range(len(y)):
            cells = []
            for m, p in models.items():
                cells += [f"{v:.6f}" for v in p[t]] if t >= joins[m] else ["", "", ""]
            w.writerow([f"season{t // 380 + 1}", int(y[t]), *cells, *(f"{v:.4f}" for v in odds[t])])
    print(f"wrote {path} ({len(y)} matches, {len(models)} models)")
    return path


if __name__ == "__main__":
    main()
