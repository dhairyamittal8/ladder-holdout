# Changelog

## 0.4.0
Anytime-valid, tamper-evident proof of edge on top of the Ladder holdout.
- `MarketEProcess` (`eprocess.py`): test martingale against the market with a universal-portfolio numerator over the trust weight lambda; composite margin-robust null by universal inference over de-vig families (power, Shin, or their union via `NullFamily.union` / `NullFamily.robust`); optional drifting null member with at most C switches (`max_changes`, Viterbi denominator), restricted to period starts with `periods`.
- `KellyWealthEProcess`: margin-inclusive profit test with exact multi-outcome Kelly bettors at the quoted odds. `bet_log_eprocess` for a bet record against the closing price.
- `BettingCS` (hedged-capital confidence sequence, endpoints rounded outward), `betting_cs_batch` (vectorised over many sequences), `asymptotic_cs` (time-uniform CLT).
- `referee()` and `ladder-holdout referee`: information, profit and accuracy as three separate anytime-valid answers; accuracy is also checked against every de-vig member at once (intersection-union lower bound), so a better margin removal is not called "more accurate".
- `multiple.py`: batch `e_bh`, asynchronous e-LOND (`OnlineEFDR`, `default_gamma`, `uniform_gamma`), adjusters for a running maximum (`adjust_max`, `lond_adjust`) and a live `Leaderboard` of per-model e-processes with a board-wide or per-model null (`scope`); `ladder-holdout leaderboard` CLI; `experiments/online_fdr.py` (150 models, 500 runs).
- `edgemap.py`: `edge_map` and `ladder-holdout edgemap`, the margin-robust e-process inside segments fixed from pre-match information, certified by weighted e-BH (`e_bh(..., weights=)`); `experiments/edge_map.py` (300 runs per world, against per-slice t-tests).
- `detect.py`: `EdgeOnsetDetector` and `ladder-holdout detect`, a Shiryaev-Roberts e-detector for an edge that starts late, with P(false alarm within n events) <= alpha and an onset estimate; `experiments/edge_onset.py` (500 runs per world, against the day-one e-process and a rolling window).
- `report.py`: `html_report` and `ladder-holdout report`, one self-contained HTML page (three plain-language answers, evidence chart with hover readout, edge map, late-edge check, every number in a table, input fingerprint; light and dark). `referee(..., paths=True)` returns the evidence paths.
- `THEORY.md`: a proof of every validity claim, including the asynchronous e-LOND bound and the adjuster for per-model nulls.
- `PrecommitLedger.save` / `.load` (public chain and private secrets in separate files, every hash re-checked on load) and `ladder-holdout ledger init|commit|settle|anchor|status|certify` for a ledger kept over months.
- `PrecommitLedger` / `verify_certificate` (`ledger.py`) and `ladder-holdout verify`: commit-reveal SHA-256 forecasts, hash chain, anchors (`--require-anchors`), dropped-event and reorder checks, evidence recomputed from the file alone.
- Batch inference: Diebold-Mariano with HAC and HLN, stationary bootstrap with automatic block length, White Reality Check, Hansen SPA, model confidence set (`inference.py`); CORP decomposition and calibration test (`calibration.py`); PSR, DSR, MinTRL, PBO by CSCV (`sharpe.py`); special functions checked against scipy (`_special.py`).
- `ThresholdoutHoldout` (Dwork et al. 2015) with the same commitment and log as the Ladder.
- Known-truth league simulator (`simulate.py`) and experiments: peeking and margin choice, power, drifting margin, agent search over 200 ideas, Thresholdout vs Ladder, a real 5,040-bet record, a real-football battery (offline smoke mode), proof-of-edge demo with four cheats.
- Fix during development: the betting CS no longer rounds its endpoints inward.
- Ledger hardening after review: `commit(..., odds=/market_probs=)` locks the market price into the hashed chain before the event, and settlement must use it (`--require-committed-prices` demands it everywhere); the "finished but never settled" check uses the latest settled start time and the verifier's own clock (`as_of`, default now on the command line) instead of the unhashed `issued_at`; `verify_certificate` returns INVALID with a reason on any malformed certificate instead of raising; `settle` needs both or neither of `probs` and `nonce_hex` and checks the outcome and price shapes; `verify_certificate(..., published_heads=)` and `ladder-holdout verify --published` check anchors against the heads really published, which catches a forger who rebuilds every hash.
- Correction: `experiments/real_bet_log.py` now also runs the calibration e-process and a logistic recalibration test on the real 5,040-bet record. Both reject "the close is calibrated on these picks" (anytime p 0.0047; fixed-sample p 0.002; still below 0.05 after a Bonferroni factor of 4), so the README no longer says the close was calibrated on them: it overrates the longshots this model backs.
- Found while re-reading the real record: `examples/naive_elo_bets.csv` is in outcome blocks, not calendar order, and has no match id. The README now says so, and `experiments/audit_naive_bets.py` writes calendar order with a `match` column next time the data can be downloaded.
- Speed: the betting confidence sequences update only the part of the grid still inside the running intersection (identical results), the Kelly wealth e-process and `kelly_fractions_batch` are vectorised over events, and the detector de-vigs a batch once. The referee on 11,400 matches with the 66-member robust null went from 55 s to 2 s, the HTML report from 73 s to 12 s, and the test suite from 84 s to about 35 s.
- `CalibrationEProcess`: anytime test that outcomes follow the model's own probabilities, against tempered forecasts p^beta mixed over beta, with the supported tempering as a fix; the referee's fourth line and a fourth card in the report. Attacked in the validity audit (world H): worst false alarm 3.6% over four kinds of calibrated forecast, including an adaptive one; power 80% and 92% against p^0.8 and p^1.25 truths at 1,500 events.
- `CalibrationEProcess(shifts=...)`: per-outcome log-odds offsets beside tempering (half the prior weight kept on pure tempering, so at most a factor of 2 lost against it); the referee uses `CALIBRATION_SHIFTS` for two- and three-outcome markets and names an outcome it under- or overrates, with the CSV's column names (`labels=`). Underrated draws caught in 77% of simulated records against 25% before.
- Bad input now gives a one-line error and exit code 2 from the CLI instead of a traceback; the referee checks for non-finite probabilities and out-of-range outcomes up front and needs at least three events (the fixed-sample comparison needs three).
- `plan.py`: `plan` and `ladder-holdout plan`, a planner that simulates the referee on the model's own events (no outcomes needed) for a model that is exactly right, partly right or has no edge, and reports the chance of a yes within the horizon and the median and 80th percentile of the events needed, for information and profit, with an analytic growth-rate guide.
- `experiments/validity_audit.py` and `results/validity_audit.json`: an adversarial check of every guarantee (four no-edge worlds, six models including an online learner and the true de-vig, 400 records of 1,520 matches; the confidence sequences; 400 random certificate edits by a naive and a careful forger, with and without the published anchor heads).
- From the audit: the asymptotic CS could be far too narrow early when gains are rare and large. `asymptotic_cs` now returns `skewness` and `clt_ok` (Cochran's rule), and the referee and the report call accuracy from the asymptotic CS only when it passes, for the proportional market and for every de-vig member.
- The betting CS flags an empty running intersection (`empty`, `gain_cs_no_constant_mean`) and keeps the last non-empty interval; `referee` rejects an unknown null name and fewer than two events; `bet_log_eprocess` rejects an empty record; `MarketEProcess.run` accepts an empty batch.

## 0.3.1
- Event-clustered bootstrap intervals for the Kalshi calibration table and the holdout difference; README claims hedged accordingly (no bin shows a gap distinguishable from zero).
- `ladder-holdout gate` CLI for any model's predictions CSV (1x2 or binary), writes a verifiable gate log.

## 0.3.0
- Second market: Kalshi daily-high-temperature calibration test (`experiments/kalshi_calibration.py`), recalibration rejected by the gate; `binary_scaled_paired_diffs` adapter for yes/no markets.

## 0.2.1
- Poisson attack/defence ratings model run through the gate on real data (rejected); README table.
- `experiments/real_noise.py` reproduces the measured noise figures.
- `PairedGate` and `GateResult` exported from the package root; small cleanups in `audit.py`.

## 0.2.0
- Free real-data loader (`football_data.py`) and `experiments/real_market_gate.py`.
- Read-only Kalshi / Polymarket comparison (`market.py`) that abstains unless the gate validated the model.
- Bet-log auditor (`audit.py`): significance against "no edge", closing-line value, bets needed.
- Fix: `PairedGate` returned numpy booleans for numpy-typed steps and broke its JSON log (regression test added).

## 0.1.0
- Ladder holdout, SHA-256 commitment, hash-chained log, paired-difference gate, synthetic experiments.
- Matchday dependence: `BatchMarketEProcess` and `batch_bounds`, plus batch modes for `KellyWealthEProcess.run(..., batches=)`, `CalibrationEProcess.run(..., batches=)`, `edge_map(..., batches=)` and `referee(..., batches=)` (accuracy intervals on batch means). One betting factor per batch, valid however the results inside a batch depend on each other (THEORY.md 5c). The CLI reads an optional `batch` column. `experiments/matchday_dependence.py`: with results joined by a common shock (Gaussian copula, ρ up to 0.6), the per-match test's false alarms reach 39% for a model with a home lean; settled by matchday the worst is 3.3%, and power is nearly unchanged.
- Several bookmakers: `referee(odds={book: odds})`, `edge_map(odds={...})`, `html_report(odds={...})` and CSV columns `odds_<book>_<k>`. The model has to beat every book (running minimum of the per-book e-processes, THEORY.md 5d), accuracy is checked against every de-vig member of every book, and profit is tested at the best price across books (line shopping), with a count of events whose best prices guaranteed a profit. `experiments/many_books.py`: copying the sharp book "beats" the soft one in 100% of records and the market in 0% to 1%, while a real edge is still caught 96% of the time. The detector and planner use the first book.
- Anytime p-values too small for a float print as "below 1e-300" instead of 0.
- `ClosingLineEProcess`: closing line value as an anytime-valid test (null: the fair price is a martingale until the close; the bet is linear in the closing price with the largest stake that can never go negative), with batch mode and a confidence sequence for the average move; `referee(..., closing=)`, a fifth line and a fifth report card, CSV columns `close_<k>`. `experiments/closing_line.py`: worst false alarm 4.2% over four models; a yes after a median of 76 matches against 323 for the information test on results.

