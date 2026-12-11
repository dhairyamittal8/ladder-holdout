"""Real data, no cost: does a free Elo model beat the closing market, and what would naive edge-chasing have done?

Data: football-data.co.uk, six leagues, 2019-20 to 2024-25 (public CSVs, cached in data_cache/).
Split: development = matches before 2023-07-01 (everything is tuned here: Elo fit, gate step);
       holdout = 2023-24 and 2024-25 (committed, touched once per candidate through the gate).
Incumbent "best": Pinnacle closing odds with the margin removed.
Candidates: Elo-softmax model, and Elo blended into the market at weights 0.1 and 0.3.
Naive policy: bet 1 unit on any outcome where model probability x average closing odds > 1 + threshold.
Outputs results/real_market_gate.json. Nothing here is betting advice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ladder_holdout.adapters import (  # noqa: E402
    holdout_commitment,
    max_log_loss,
    outcome_log_loss,
    scaled_paired_diffs,
    scaled_step,
)
from ladder_holdout.football_data import devig, load  # noqa: E402
from ladder_holdout.paired_gate import PairedGate  # noqa: E402

SPLIT = np.datetime64("2023-07-01")
K, HOME_ADV, START = 18.0, 65.0, 1500.0


def elo_diffs(d):
    """Sequential Elo: rating difference (home + advantage - away) before each match."""
    r: dict[str, float] = {}
    out = np.zeros(len(d))
    for i, (h, a, y) in enumerate(zip(d["HomeTeam"], d["AwayTeam"], d["y"])):
        rh, ra = r.get(h, START), r.get(a, START)
        diff = rh + HOME_ADV - ra
        out[i] = diff
        e = 1.0 / (1.0 + 10 ** (-diff / 400.0))
        s = 1.0 if y == 0 else 0.5 if y == 1 else 0.0
        r[h] = rh + K * (s - e)
        r[a] = ra - K * (s - e)
    return out


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_softmax(x, y, iters=3000, lr=0.5):
    """3-class softmax on features [1, x] by plain gradient descent (no extra dependencies)."""
    X = np.stack([np.ones_like(x), x], axis=1)
    W = np.zeros((2, 3))
    Y = np.eye(3)[y]
    for _ in range(iters):
        P = softmax(X @ W)
        W -= lr * X.T @ (P - Y) / len(x)
    return W


def predict(W, x):
    return softmax(np.stack([np.ones_like(x), x], axis=1) @ W)


def blend(market, model, a):
    p = market ** (1 - a) * model**a
    return p / p.sum(axis=1, keepdims=True)


def roi(model_p, odds, y, threshold):
    """Flat 1-unit stake on every outcome with model_p * odds > 1 + threshold. Returns (n_bets, roi, per-bet pnl)."""
    pnl = []
    for k in range(3):
        mask = model_p[:, k] * odds[:, k] > 1.0 + threshold
        pnl.append(np.where(y[mask] == k, odds[mask, k] - 1.0, -1.0))
    pnl = np.concatenate(pnl) if pnl else np.array([])
    return int(len(pnl)), float(pnl.mean()) if len(pnl) else float("nan"), pnl


def boot_ci(x, reps=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(reps)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    d = load(cache_dir=Path(__file__).resolve().parent.parent / "data_cache")
    y = d["y"].to_numpy()
    pin = devig(d[["PSH", "PSD", "PSA"]].to_numpy())
    avg_odds = d[["AvgH", "AvgD", "AvgA"]].to_numpy()
    dev = (d["date"].to_numpy() < SPLIT)
    hold = ~dev
    x = elo_diffs(d)
    W = fit_softmax(x[dev] / 400.0, y[dev])
    elo_p = predict(W, x / 400.0)
    cands = {"elo": elo_p, "blend_0.1": blend(pin, elo_p, 0.1), "blend_0.3": blend(pin, elo_p, 0.3)}

    # step from DEVELOPMENT noise only: 4 standard errors of the paired difference at holdout size
    n_hold = int(hold.sum())
    res = {"n_dev": int(dev.sum()), "n_holdout": n_hold, "mean_log_loss_holdout": {"pinnacle": float(outcome_log_loss(pin[hold], y[hold]).mean())}, "candidates": {}}
    ids = [f"{a}-{b}-{c}" for a, b, c in zip(d["date"].dt.strftime("%Y%m%d")[hold], d["HomeTeam"][hold], d["AwayTeam"][hold])]
    commitment = holdout_commitment(ids, y[hold], nonce=b"demo-nonce-not-secret")
    for name, p in cands.items():
        dev_diff = outcome_log_loss(p[dev], y[dev]) - outcome_log_loss(pin[dev], y[dev])
        step_ll = 4.0 * dev_diff.std(ddof=1) / np.sqrt(n_hold)
        gate = PairedGate(commitment, n_hold, scaled_step(step_ll), max_queries=10)
        diffs = scaled_paired_diffs(p[hold], pin[hold], y[hold])
        g = gate.query(diffs)
        hold_gain = float(-(outcome_log_loss(p[hold], y[hold]) - outcome_log_loss(pin[hold], y[hold])).mean())
        res["mean_log_loss_holdout"][name] = float(outcome_log_loss(p[hold], y[hold]).mean())
        entry = {"step_log_loss": float(step_ll), "gate_accepted": bool(g.accepted), "released_gain_log_loss": float(g.released_gain * max_log_loss()),
                 "true_holdout_gain_vs_pinnacle": hold_gain, "naive_betting": {}}
        for thr in (0.0, 0.05):
            n_b, r, pnl = roi(p[hold], avg_odds[hold], y[hold], thr)
            lo, hi = boot_ci(pnl) if n_b else (float("nan"), float("nan"))
            entry["naive_betting"][f"threshold_{thr}"] = {"bets": n_b, "roi": r, "roi_ci95": [lo, hi]}
        res["candidates"][name] = entry
    out = Path(__file__).resolve().parent.parent / "results" / "real_market_gate.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
