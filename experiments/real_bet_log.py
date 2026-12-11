"""The full referee on a real betting record: 5,040 bets from the Elo model in experiments/real_market_gate.py.

Data: examples/naive_elo_bets.csv (one row per bet): decimal odds taken (average closing odds), won (1/0), and
close_prob (Pinnacle closing probability of the same outcome with the margin removed). The shipped file is in outcome
blocks (all home bets in match order, then draws, then aways), not in calendar order, and has no match id, so two
bets on one match cannot be told apart; experiments/audit_naive_bets.py now writes calendar order with a match column
when the source data can be downloaded. The sequential results below are for the file's order.

Questions, each answered with a method that stays valid however often you look:
1. Do these picks win more often than the sharp closing price says?          bet-log e-process + confidence sequence
2. Is the ROI distinguishable from losing the margin?                          betting confidence sequence on ROI
3. Is the closing price itself calibrated on the bets this model selects?     CORP decomposition + calibration test,
                                                                              tempering e-process (added later), and a
                                                                              logistic recalibration likelihood-ratio test
4. Is the Sharpe ratio real, and how long a record would prove it?             probabilistic Sharpe, min track record
Writes results/real_bet_log.json.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout.calibration import calibration_test, corp_decomposition  # noqa: E402
from ladder_holdout.eprocess import BettingCS, CalibrationEProcess, bet_log_eprocess  # noqa: E402
from ladder_holdout.sharpe import min_track_record, probabilistic_sharpe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> dict:
    rows = list(csv.DictReader(open(ROOT / "examples" / "naive_elo_bets.csv", newline="")))
    odds = np.array([float(r["odds"]) for r in rows])
    won = np.array([float(r["won"]) for r in rows])
    q = np.array([float(r["close_prob"]) for r in rows])
    n = len(won)
    pnl = np.where(won == 1, odds - 1, -1.0)

    one = bet_log_eprocess(won, q, one_sided=True)
    two = bet_log_eprocess(won, q, one_sided=False)

    cs_excess = BettingCS(lo=-1, hi=1)
    excess_path = [cs_excess.update(w - p) for w, p in zip(won, q)]
    cs_roi = BettingCS(lo=-1, hi=float(odds.max() - 1))
    roi_path = [cs_roi.update(x) for x in pnl]

    dec_close = corp_decomposition(q, won, "brier")
    dec_close_log = corp_decomposition(q, won, "log")
    cal = calibration_test(q, won, reps=500)
    dec_naive = corp_decomposition(np.clip(1 / odds, 0, 1), won, "brier")
    # added after the first version of this script: a test aimed at over/underconfidence (anytime), and a fixed-sample
    # logistic recalibration test, logit P(win) = a + b logit(q), H0: a = 0, b = 1 (likelihood ratio, chi-square 2 df)
    temper = CalibrationEProcess()
    temper.run(np.stack([q, 1 - q], axis=1), (1 - won).astype(int))
    xl = np.log(q / (1 - q))
    X = np.stack([np.ones(n), xl], axis=1)
    beta = np.zeros(2)
    for _ in range(50):
        pr = 1 / (1 + np.exp(-X @ beta))
        info = X.T @ (X * (pr * (1 - pr))[:, None])
        beta += np.linalg.solve(info, X.T @ (won - pr))
    pr = 1 / (1 + np.exp(-X @ beta))
    ll = lambda f: float(np.sum(won * np.log(f) + (1 - won) * np.log(1 - f)))  # noqa: E731
    lr = 2 * (ll(pr) - ll(q))
    se = np.sqrt(np.diag(np.linalg.inv(info)))

    out = {
        "data": "examples/naive_elo_bets.csv (real: football-data.co.uk closing odds, 6 leagues, holdout 2023-07 to 2025)",
        "n_bets": n,
        "roi": float(pnl.mean()),
        "roi_cs95_final": list(roi_path[-1]),
        "excess_win_rate": float((won - q).mean()),
        "excess_win_rate_cs95_final": list(excess_path[-1]),
        "eprocess_one_sided": {k: v for k, v in one.items() if k != "log_e_path"},
        "eprocess_two_sided": {k: v for k, v in two.items() if k != "log_e_path"},
        "corp_close_prob_brier": dec_close.__dict__,
        "corp_close_prob_log": dec_close_log.__dict__,
        "calibration_test_close_prob": cal.__dict__,
        "corp_raw_implied_brier": dec_naive.__dict__,
        "tempering_eprocess_close_prob": temper.summary(),
        "logistic_recalibration_close_prob": {"intercept": float(beta[0]), "slope": float(beta[1]),
                                              "se": se.tolist(), "lr_stat": lr, "p_value_chi2_2df": float(np.exp(-lr / 2)),
                                              "note": "fixed sample; H0 intercept 0 and slope 1"},
        "calibration_tests_run_on_this_record": 4,
        "probabilistic_sharpe_vs_0": probabilistic_sharpe(pnl),
        "sharpe_per_bet": float(pnl.mean() / pnl.std(ddof=1)),
        "min_track_record_95": min_track_record(pnl),
        "paths": {
            "log_e_one_sided": one["log_e_path"][:: max(1, n // 500)].tolist(),
            "excess_cs_lo": [p[0] for p in excess_path][:: max(1, n // 500)],
            "excess_cs_hi": [p[1] for p in excess_path][:: max(1, n // 500)],
            "running_excess": (np.cumsum(won - q) / np.arange(1, n + 1))[:: max(1, n // 500)].tolist(),
            "stride": max(1, n // 500),
        },
    }
    (ROOT / "results" / "real_bet_log.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"bets {n}, ROI {out['roi']:+.3%} (95% CS {roi_path[-1][0]:+.3f} to {roi_path[-1][1]:+.3f})")
    print(f"excess win rate vs closing price {out['excess_win_rate']:+.4f} (95% CS {excess_path[-1][0]:+.4f} to {excess_path[-1][1]:+.4f})")
    print(f"close calibrated on these picks? tempering e-process anytime p {temper.anytime_p:.3g} (beta {temper.beta_mean:.2f});"
          f" logistic slope {beta[1]:.3f} (se {se[1]:.3f}), LR p {np.exp(-lr / 2):.3g}; CORP p {cal.p_value:.3g}")
    print(f"one-sided e-process: max e {np.exp(one['max_log_e']):.3g}, anytime p {one['anytime_p']:.3g}; two-sided anytime p {two['anytime_p']:.3g}")
    print(dec_close.text("closing price on these bets"))
    print(cal.text())
    print(f"PSR(SR > 0) {out['probabilistic_sharpe_vs_0']:.4f}; min track record {out['min_track_record_95']}")
    return out


if __name__ == "__main__":
    main()
