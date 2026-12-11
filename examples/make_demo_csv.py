"""Write examples/out/demo_forecasts.csv: a simulated sharp model against a 5%-margin bookmaker, in the CLI format.

    python examples/make_demo_csv.py
    ladder-holdout referee examples/out/demo_forecasts.csv

Six simulated seasons (2,280 matches). The bookmaker sees the truth with noise 0.12 and shades longshots; the model
sees it with noise 0.04. Synthetic data, so the right answer is known: the model has real information.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league  # noqa: E402


def main(path: Path = ROOT / "examples" / "out" / "demo_forecasts.csv") -> Path:
    lg = simulate_league(20, 6, seed=21)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=22)
    model = noisy_forecast(lg.true_probs, 0.04, seed=23)
    y = draw_outcomes(lg.true_probs, seed=24)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "outcome", "model_h", "model_d", "model_a", "odds_h", "odds_d", "odds_a"])
        for t in range(len(y)):
            w.writerow([f"season{t // 380 + 1}", int(y[t]), *(f"{v:.6f}" for v in model[t]), *(f"{v:.4f}" for v in odds[t])])
    print(f"wrote {path} ({len(y)} matches)")
    return path


if __name__ == "__main__":
    main()
