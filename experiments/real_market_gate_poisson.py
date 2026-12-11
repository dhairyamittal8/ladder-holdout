"""Stronger free model through the same gate: an online Poisson attack/defence rating model.

Each team has an attack and a defence rating updated after every match by a gradient step on the Poisson log-likelihood
(a goals-based cousin of Elo). 1X2 probabilities come from independent Poisson goals up to 10 each. The learning rate and home
advantage are tuned on development matches only (before 2023-07-01); the holdout is touched once per candidate through the gate.
Incumbent: Pinnacle closing odds, margin removed. Writes results/real_market_gate_poisson.json. Not betting advice.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "experiments"))
import real_market_gate as g  # noqa: E402

from ladder_holdout.adapters import (  # noqa: E402
    holdout_commitment,
    max_log_loss,
    outcome_log_loss,
    scaled_paired_diffs,
    scaled_step,
)
from ladder_holdout.audit import audit  # noqa: E402
from ladder_holdout.football_data import devig, load  # noqa: E402
from ladder_holdout.paired_gate import PairedGate  # noqa: E402

MAXG = 11
FACT = np.array([math.factorial(k) for k in range(MAXG)], dtype=float)


def poisson_1x2(lh: float, la: float):
    k = np.arange(MAXG)
    ph = np.exp(-lh) * lh**k / FACT
    pa = np.exp(-la) * la**k / FACT
    m = np.outer(ph, pa)
    p = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
    return p / p.sum()


def run_model(d, lr: float, ha: float, mu: float):
    att: dict[str, float] = {}
    dfn: dict[str, float] = {}
    out = np.zeros((len(d), 3))
    for i, (h, a, hg, ag) in enumerate(zip(d["HomeTeam"], d["AwayTeam"], d["FTHG"], d["FTAG"])):
        ah, dh = att.get(h, 0.0), dfn.get(h, 0.0)
        aa, da = att.get(a, 0.0), dfn.get(a, 0.0)
        lh = math.exp(mu + ha + ah - da)
        la = math.exp(mu + aa - dh)
        out[i] = poisson_1x2(lh, la)
        eh, ea = hg - lh, ag - la  # gradient of Poisson log-likelihood wrt log-rate
        att[h] = ah + lr * eh
        dfn[a] = da - lr * eh
        att[a] = aa + lr * ea
        dfn[h] = dh - lr * ea
    return out


def main():
    d = load(cache_dir=root / "data_cache").dropna(subset=["FTHG", "FTAG"]).reset_index(drop=True)
    y = d["y"].to_numpy()
    pin = devig(d[["PSH", "PSD", "PSA"]].to_numpy())
    odds = d[["AvgH", "AvgD", "AvgA"]].to_numpy()
    dev = d["date"].to_numpy() < g.SPLIT
    hold = ~dev
    mu = float(np.log(np.concatenate([d["FTHG"][dev], d["FTAG"][dev]]).mean()))
    grid = {}
    best = None
    for lr in (0.01, 0.02, 0.04):
        for ha in (0.15, 0.25, 0.30):
            p = run_model(d, lr, ha, mu)
            ll = float(outcome_log_loss(p[dev], y[dev]).mean())
            grid[f"lr={lr},ha={ha}"] = ll
            if best is None or ll < best[0]:
                best = (ll, lr, ha, p)
    _, lr, ha, pois = best
    cands = {"poisson": pois, **{f"blend_{a}": g.blend(pin, pois, a) for a in (0.1, 0.3, 0.5)}}
    n_hold = int(hold.sum())
    ids = [f"{a}-{b}-{c}" for a, b, c in zip(d["date"].dt.strftime("%Y%m%d")[hold], d["HomeTeam"][hold], d["AwayTeam"][hold])]
    commitment = holdout_commitment(ids, y[hold], nonce=b"demo-nonce-not-secret")
    res = {"tuned_on_development": {"lr": lr, "home_adv_log": ha, "grid_dev_log_loss": grid}, "n_dev": int(dev.sum()), "n_holdout": n_hold,
           "holdout_log_loss": {"pinnacle": float(outcome_log_loss(pin[hold], y[hold]).mean())}, "candidates": {}}
    for name, p in cands.items():
        dd = outcome_log_loss(p[dev], y[dev]) - outcome_log_loss(pin[dev], y[dev])
        step_ll = 4.0 * dd.std(ddof=1) / math.sqrt(n_hold)
        gate = PairedGate(commitment, n_hold, scaled_step(step_ll), max_queries=10)
        r = gate.query(scaled_paired_diffs(p[hold], pin[hold], y[hold]))
        gain = float(-(outcome_log_loss(p[hold], y[hold]) - outcome_log_loss(pin[hold], y[hold])).mean())
        bets = [(odds[i, k], int(y[i] == k), pin[i, k]) for k in range(3) for i in np.where(hold & (p[:, k] * odds[:, k] > 1.0))[0]]
        a = audit(*(np.array(bets)[:, j] for j in (0, 1)), close_prob=np.array(bets)[:, 2]) if len(bets) > 30 else None
        res["holdout_log_loss"][name] = float(outcome_log_loss(p[hold], y[hold]).mean())
        res["candidates"][name] = {"step_log_loss": float(step_ll), "gate_accepted": bool(r.accepted), "released_gain_log_loss": float(r.released_gain * max_log_loss()),
                                   "true_holdout_gain_vs_pinnacle": gain,
                                   "naive_bets": None if a is None else {"bets": a.n, "roi": a.roi, "roi_ci95": list(a.roi_ci95), "p_no_edge": a.edge_p_value, "clv_mean_log": a.clv_mean_log}}
    (root / "results" / "real_market_gate_poisson.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
