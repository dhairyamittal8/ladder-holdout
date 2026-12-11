"""Audit the naive Elo betting record from real_market_gate.py with the bet-log auditor (real public data, no cost)."""
import csv
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "experiments"))
import real_market_gate as g  # noqa: E402

from ladder_holdout.audit import audit  # noqa: E402
from ladder_holdout.football_data import devig, load  # noqa: E402

d = load(cache_dir=root / "data_cache")
y = d["y"].to_numpy()
pin = devig(d[["PSH", "PSD", "PSA"]].to_numpy())
odds = d[["AvgH", "AvgD", "AvgA"]].to_numpy()
dev = d["date"].to_numpy() < g.SPLIT
x = g.elo_diffs(d)
p = g.predict(g.fit_softmax(x[dev] / 400.0, y[dev]), x / 400.0)
rows = []
for k in range(3):
    m = (~dev) & (p[:, k] * odds[:, k] > 1.0)
    for i in np.where(m)[0]:
        rows.append((i, k, odds[i, k], int(y[i] == k), pin[i, k]))
# Calendar order, with the match index, so sequential tests see the bets as a bettor would and two bets on one match
# can be told apart. (The file shipped up to v0.4.0 was written in outcome blocks, home then draw then away, with no
# match column; see the README's real-record section.)
order = np.argsort(d["date"].to_numpy(), kind="stable")
rank = np.empty(len(order), dtype=int)
rank[order] = np.arange(len(order))
rows.sort(key=lambda r: (rank[r[0]], r[1]))
out = root / "examples" / "naive_elo_bets.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["match", "outcome", "odds", "won", "close_prob"])
    w.writerows((int(rank[i]), k, f"{o:.2f}", won, f"{q:.4f}") for i, k, o, won, q in rows)
r = np.array(rows)
print(audit(r[:, 0], r[:, 1], close_prob=r[:, 2]).text())
