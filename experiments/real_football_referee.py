"""The v0.4 referee on real football: free Elo models against Pinnacle's closing line.

Data: football-data.co.uk, six leagues, 2019-20 to 2024-25 (free CSVs, cached in data_cache/).
Development = matches before 2023-07-01 (Elo fitted and every model choice made here).
Holdout     = 2023-24 and 2024-25, scored once per question below.

1. referee() for the Elo model and two blends against Pinnacle closing odds, margin-robust (power) null:
   does the model carry information the sharp close lacks? could it profit at Pinnacle's odds? is it more accurate?
2. The same against the *average* of all bookmakers: soft books are a weaker benchmark.
3. Data snooping: a grid of 45 Elo variants (K x home advantage x blend weight) is tried on the holdout.
   Hansen's SPA test asks whether the best of them really beats Pinnacle; the model confidence set lists every
   variant (plus Pinnacle) that cannot be told apart from the best.

    python experiments/real_football_referee.py            # needs internet once to fill data_cache/
    python experiments/real_football_referee.py --smoke    # same pipeline on simulated data in the same format

Writes results/real_football_referee.json (or results/real_football_referee_smoke.json). Not betting advice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from ladder_holdout.eprocess import devig  # noqa: E402
from ladder_holdout.inference import model_confidence_set, spa_test  # noqa: E402
from ladder_holdout.referee import referee  # noqa: E402

SPLIT = np.datetime64("2023-07-01")
KS = (10.0, 18.0, 30.0)
HOME_ADVS = (45.0, 65.0, 85.0)
BLENDS = (0.1, 0.2, 0.3, 0.5, 1.0)


def elo_diffs(home, away, y, k: float, home_adv: float, start: float = 1500.0) -> np.ndarray:
    r: dict[str, float] = {}
    out = np.zeros(len(y))
    for i, (h, a, res) in enumerate(zip(home, away, y)):
        rh, ra = r.get(h, start), r.get(a, start)
        diff = rh + home_adv - ra
        out[i] = diff
        e = 1.0 / (1.0 + 10 ** (-diff / 400.0))
        s = 1.0 if res == 0 else 0.5 if res == 1 else 0.0
        r[h] = rh + k * (s - e)
        r[a] = ra - k * (s - e)
    return out


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_softmax(x, y, iters: int = 3000, lr: float = 0.5):
    X = np.stack([np.ones_like(x), x], axis=1)
    W = np.zeros((2, 3))
    Y = np.eye(3)[y]
    for _ in range(iters):
        W -= lr * X.T @ (softmax(X @ W) - Y) / len(x)
    return W


def blend(market, model, a: float):
    p = market ** (1 - a) * model**a
    return p / p.sum(axis=1, keepdims=True)


def smoke_frame():
    """Simulated league in football-data.co.uk's column layout, so the pipeline can be tested offline."""
    import pandas as pd

    from ladder_holdout.simulate import market_odds, simulate_league

    lg = simulate_league(20, 6, seed=31)
    pin, _ = market_odds(lg.true_probs, noise_sd=0.08, margin=0.025, longshot_theta=1.05, seed=32)
    avg, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.06, longshot_theta=1.12, seed=33)
    n = len(lg.y)
    dates = np.datetime64("2019-08-01") + (np.arange(n) * 2190 // n).astype("timedelta64[D]")
    return pd.DataFrame({"date": dates, "HomeTeam": [f"T{h}" for h in lg.home], "AwayTeam": [f"T{a}" for a in lg.away],
                         "y": lg.y, "PSH": pin[:, 0], "PSD": pin[:, 1], "PSA": pin[:, 2],
                         "AvgH": avg[:, 0], "AvgD": avg[:, 1], "AvgA": avg[:, 2]})


def slim(r: dict) -> dict:
    keep = {"information": ("anytime_p", "max_log_e", "rejected_at_alpha", "lambda_posterior_mean", "null_best_member"),
            "profit": ("anytime_p", "max_log_e", "rejected_at_alpha", "best_bettor"),
            "accuracy": ("gain_log_loss", "gain_cs_log_loss", "gain_asymptotic_cs_log_loss", "dm_stat", "dm_p_two_sided")}
    out = {k: ({f: r[k][f] for f in fs} if r[k] is not None else None) for k, fs in keep.items()}
    out["reliability_brier"] = r["reliability_brier"]
    out["verdict"] = r["verdict"]
    return out


def main(smoke: bool = False, boot: int = 2000, write: bool = True) -> dict:
    if smoke:
        d = smoke_frame()
    else:
        from ladder_holdout.football_data import load

        d = load(cache_dir=ROOT / "data_cache")
    y = d["y"].to_numpy().astype(int)
    pin_odds = d[["PSH", "PSD", "PSA"]].to_numpy(float)
    avg_odds = d[["AvgH", "AvgD", "AvgA"]].to_numpy(float)
    pin = devig(pin_odds)
    dev = d["date"].to_numpy() < SPLIT
    hold = ~dev
    home, away = d["HomeTeam"].to_numpy(), d["AwayTeam"].to_numpy()

    variants: dict[str, np.ndarray] = {}
    for k in KS:
        for ha in HOME_ADVS:
            x = elo_diffs(home, away, y, k, ha) / 400.0
            W = fit_softmax(x[dev], y[dev])
            p = softmax(np.stack([np.ones_like(x), x], axis=1) @ W)
            for a in BLENDS:
                variants[f"elo_k{k:g}_h{ha:g}_w{a:g}"] = blend(pin, p, a) if a < 1 else p
    main_model = variants["elo_k18_h65_w1"]

    out: dict = {"data": "simulated smoke test" if smoke else "football-data.co.uk, 6 leagues, 2019-20 to 2024-25",
                 "n_dev": int(dev.sum()), "n_holdout": int(hold.sum()), "referee": {}}
    for name, key in (("elo vs pinnacle close", "elo_k18_h65_w1"), ("blend 0.3 vs pinnacle close", "elo_k18_h65_w0.3"),
                      ("blend 0.1 vs pinnacle close", "elo_k18_h65_w0.1")):
        out["referee"][name] = slim(referee(variants[key][hold], y[hold], odds=pin_odds[hold], null="power"))
    out["referee"]["elo vs average bookmaker"] = slim(referee(main_model[hold], y[hold], odds=avg_odds[hold], null="power"))

    names = list(variants)
    ll = lambda p: -np.log(np.clip(p[np.arange(len(p)), y[hold]], 0.01, 1.0))  # noqa: E731
    bench = ll(pin[hold])
    losses = np.stack([ll(variants[nm][hold]) for nm in names], axis=1)
    spa = spa_test(bench, losses, reps=boot, seed=1)
    best = names[int(np.argmin(losses.mean(axis=0)))]
    out["data_snooping"] = {"variants_tried": len(names), "best_variant": best,
                            "best_gain_log_loss": float(bench.mean() - losses.mean(axis=0).min()),
                            "spa": {"p_consistent": spa.p_consistent, "p_lower": spa.p_lower, "p_upper": spa.p_upper,
                                    "reality_check_p": spa.p_reality_check}}
    mcs = model_confidence_set(np.column_stack([bench, losses]), alpha=0.1, reps=boot, seed=2)
    all_names = ["pinnacle_close"] + names
    out["model_confidence_set_90"] = sorted(all_names[i] for i in mcs.included)
    tag = "_smoke" if smoke else ""
    if write:
        (ROOT / "results" / f"real_football_referee{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    if not write:
        return out
    for name, r in out["referee"].items():
        print(f"== {name}\n{r['verdict']}")
    print(f"== data snooping: best of {len(names)} variants {best}, SPA p (consistent) {spa.p_consistent:.3f}")
    print(f"== 90% model confidence set: {len(out['model_confidence_set_90'])} of {len(all_names)} kept")
    return out


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
