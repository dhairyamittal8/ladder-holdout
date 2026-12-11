"""Slicing the real betting record by price: is there an edge on favourites, or on longshots?

examples/naive_elo_bets.csv (5,040 real bets, closing odds, Pinnacle's de-margined closing probability). Slices by
decimal odds, fixed before looking: all, below 2, 2 to 3, 3 to 5, 5 and above. For each slice: the one-sided
bet-log e-process (do the picks win more often than the close says?) read at the end, its running maximum (what a
reader who checked after every bet would have seen), and a one-sided z-test of the excess win rate. The slices are
certified together by e-BH at 5%. Writes results/real_bet_slices.json.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ladder_holdout._special import norm_sf  # noqa: E402
from ladder_holdout.eprocess import bet_log_eprocess  # noqa: E402
from ladder_holdout.multiple import e_bh  # noqa: E402


def main() -> None:
    rows = list(csv.DictReader(open(ROOT / "examples" / "naive_elo_bets.csv", newline="")))
    odds = np.array([float(r["odds"]) for r in rows])
    won = np.array([int(r["won"]) for r in rows])
    close = np.array([float(r["close_prob"]) for r in rows])
    slices = {"all": odds > 0, "odds below 2": odds < 2, "odds 2 to 3": (odds >= 2) & (odds < 3),
              "odds 3 to 5": (odds >= 3) & (odds < 5), "odds 5 and above": odds >= 5}
    out = []
    for name, m in slices.items():
        r = bet_log_eprocess(won[m], close[m], one_sided=True)
        d = won[m] - close[m]
        z = d.mean() / (d.std(ddof=1) / math.sqrt(m.sum()))
        out.append({"slice": name, "bets": int(m.sum()), "roi": float((won[m] * odds[m] - 1).mean()),
                    "excess_win_rate": float(d.mean()), "e_final": math.exp(r["log_e"]),
                    "e_max_while_watching": math.exp(r["max_log_e"]), "z_test_p_one_sided": float(norm_sf(z))})
    cert = e_bh(np.array([o["e_final"] for o in out]), 0.05)
    for o, c in zip(out, cert):
        o["certified_by_e_bh"] = bool(c)
    res = {"data": "examples/naive_elo_bets.csv (real)", "alpha": 0.05, "slices": out}
    (ROOT / "results" / "real_bet_slices.json").write_text(json.dumps(res, indent=1))
    for o in out:
        print(f"{o['slice']:<18} {o['bets']:>5} bets  ROI {o['roi']:+.3f}  e {o['e_final']:.3g}  "
              f"max e {o['e_max_while_watching']:.3g}  z-test p {o['z_test_p_one_sided']:.3f}  "
              f"{'CERTIFIED' if o['certified_by_e_bh'] else ''}")


if __name__ == "__main__":
    main()
