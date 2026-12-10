"""Bet-log auditor: is this betting record evidence of an edge, or just luck?

Input is a table of bets. Output is ROI with a bootstrap interval, a one-sided test against "no edge" (the true win probability is the
market's own fair probability), closing-line value, and how many bets you would need to detect the edge you appear to have.
It does not recommend bets or stakes. Research tooling, not financial advice.

CSV columns: odds (decimal odds you got), won (1/0), optional stake (default 1), optional close_prob (de-vigged closing probability of
the same outcome, from 0 to 1; needed for the edge test and CLV).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@dataclass(frozen=True)
class Audit:
    n: int
    staked: float
    profit: float
    roi: float
    roi_ci95: tuple[float, float]
    edge_p_value: float | None  # one-sided: probability of a record this good if true win prob = close_prob
    clv_mean_log: float | None  # mean log(odds_taken * close_prob); > 0 means you beat the closing price on average
    clv_ci95: tuple[float, float] | None
    bets_needed_80: float | None  # bets to detect the observed per-bet edge with 80% power at the 5% level (rough)
    verdict: str

    def text(self) -> str:
        lines = [f"bets={self.n}  staked={self.staked:.1f}  profit={self.profit:+.2f}  ROI={self.roi:+.1%}  (95% CI {self.roi_ci95[0]:+.1%} to {self.roi_ci95[1]:+.1%})"]
        if self.edge_p_value is not None:
            lines.append(f"test vs 'no edge' (market is right): one-sided p={self.edge_p_value:.3f}")
            lines.append(f"closing-line value: mean log ratio {self.clv_mean_log:+.4f}  (95% CI {self.clv_ci95[0]:+.4f} to {self.clv_ci95[1]:+.4f})")
            if self.bets_needed_80 is not None:
                lines.append(f"bets needed to detect an edge this size with 80% power: about {self.bets_needed_80:,.0f}")
        lines.append(self.verdict)
        lines.append("Research output only. Not financial advice.")
        return "\n".join(lines)


def audit(odds, won, stake=None, close_prob=None, seed: int = 0, reps: int = 5000) -> Audit:
    odds = np.asarray(odds, dtype=float)
    won = np.asarray(won, dtype=float)
    stake = np.ones_like(odds) if stake is None else np.asarray(stake, dtype=float)
    if not (len(odds) == len(won) == len(stake)) or len(odds) < 2:
        raise ValueError("need at least 2 bets with equal-length odds, won and stake")
    if (odds <= 1).any() or (stake <= 0).any() or not np.isin(won, (0.0, 1.0)).all():
        raise ValueError("odds must be > 1, stakes > 0, won must be 0 or 1")
    pnl = stake * np.where(won == 1, odds - 1.0, -1.0)
    n, staked, profit = len(odds), float(stake.sum()), float(pnl.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (reps, n))
    rois = pnl[idx].sum(axis=1) / stake[idx].sum(axis=1)
    ci = (float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5)))
    p_val = clv = clv_ci = need = None
    if close_prob is not None:
        q = np.asarray(close_prob, dtype=float)
        if len(q) != n or (q <= 0).any() or (q >= 1).any():
            raise ValueError("close_prob must be in (0, 1), one per bet")
        mean0 = float((stake * (q * odds - 1.0)).sum())  # expected profit if the market is right
        var0 = float((stake**2 * q * (1 - q) * odds**2).sum())
        z = (profit - mean0) / math.sqrt(var0)
        p_val = _norm_sf(z)
        lr = np.log(odds * q)
        clv = float(lr.mean())
        boots = lr[idx].mean(axis=1)
        clv_ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        per_bet_edge = (profit - mean0) / staked
        sd_per_bet = math.sqrt(var0 / n) / float(stake.mean())
        if per_bet_edge > 0:
            need = ((1.645 + 0.8416) * sd_per_bet / per_bet_edge) ** 2
    if p_val is None:
        verdict = "No close_prob supplied, so no edge test was run. ROI alone cannot separate skill from luck."
    elif p_val < 0.01 and clv > 0:
        verdict = "Strong evidence against 'no edge', and you beat the closing price on average. Check for selection bias in which bets were logged."
    elif p_val < 0.05:
        verdict = "Some evidence against 'no edge' (p<0.05). Not conclusive: re-check with fresh bets and log every bet, not just the ones you remember."
    elif profit < 0:
        verdict = "No evidence of an edge, and the record is below break-even. This is what luck plus margin usually looks like."
    else:
        verdict = "No statistically meaningful edge yet. A positive ROI at this sample size is easily luck."
    return Audit(n, staked, profit, profit / staked, ci, p_val, clv, clv_ci, need, verdict)



def load_csv(path: str):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    odds = [float(r["odds"]) for r in rows]
    won = [float(r["won"]) for r in rows]
    stake = [float(r["stake"]) for r in rows] if "stake" in cols else None
    close = [float(r["close_prob"]) for r in rows] if "close_prob" in cols else None
    return odds, won, stake, close


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m ladder_holdout.audit", description="Is my betting record skill or luck? Reads a CSV of bets.")
    ap.add_argument("csv")
    a = ap.parse_args(argv)
    odds, won, stake, close = load_csv(a.csv)
    print(audit(odds, won, stake, close).text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
