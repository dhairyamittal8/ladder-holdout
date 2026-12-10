"""Measured per-match noise of paired log-loss differences on real data (replaces an assumed sd). Free public data.

Bookmaker-vs-bookmaker pairs approximate how different two close models are; the base-rate pair is a large-difference case.
Writes results/real_noise.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from ladder_holdout.adapters import outcome_log_loss  # noqa: E402
from ladder_holdout.football_data import devig, load  # noqa: E402

d = load(cache_dir=root / "data_cache").dropna(subset=["B365H", "B365D", "B365A"]).reset_index(drop=True)
y = d["y"].to_numpy()
P = {"pinnacle": devig(d[["PSH", "PSD", "PSA"]].to_numpy()), "bet365": devig(d[["B365H", "B365D", "B365A"]].to_numpy()), "avg": devig(d[["AvgH", "AvgD", "AvgA"]].to_numpy())}
base = np.zeros((len(d), 3))
for _, idx in d.groupby("Div").indices.items():
    c = np.full(3, 10.0)
    for i in sorted(idx):
        base[i] = c / c.sum(); c[y[i]] += 1
P["base_rate"] = base
L = {k: outcome_log_loss(v, y) for k, v in P.items()}
n = len(y)
out = {"n_matches": n, "pairs": {}}
for a in ("bet365", "avg", "base_rate"):
    diff = L[a] - L["pinnacle"]
    sd = float(diff.std(ddof=1)); se = sd / np.sqrt(n)
    out["pairs"][f"{a}_minus_pinnacle"] = {"mean_diff": float(diff.mean()), "sd": sd, "step_4se": 4 * se, "mde80_at_4se": 4.8416 * se}
(root / "results" / "real_noise.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
