# Changelog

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
