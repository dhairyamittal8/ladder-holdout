# ladder-holdout

A holdout oracle for autonomous research agents. It does three things:

1. **Commits** to the holdout labels before any query (SHA-256 of labels plus a secret nonce, revealed at the end).
2. **Answers through the Ladder** (Blum and Hardt, 2015): a new score is released only if it beats the best released score by more than `step`; otherwise the previous best is repeated.
3. **Logs every query** in a hash chain, so a published log can be checked for tampering or dropped entries.

The Ladder and reusable-holdout ideas are from the literature. What this repo adds is a small, tested implementation plus an experiment on how it behaves, aimed at agents that run many adaptive backtests.

## In plain English

Many people build a betting or forecasting model, test it on old data over and over, keep the version that looks best, and then believe the result. That is how a model that has no real skill can look brilliant: if you try enough versions, one will look good by luck. This project is a referee for that problem.

- You lock away a set of past results the model has never seen, and the lock is checkable.
- Each new model version gets a single yes or no: did it genuinely beat the incumbent, by more than normal noise?
- Every question asked is recorded in a log that can be checked for tampering.
- A bet-log auditor does the same job for a bettor's record: is it skill, or luck?
- A read-only tool compares your model to a live Kalshi or Polymarket price, and says "abstain" unless the model has earned trust.

What happened when I tested it on real data: simple football models (Elo, Poisson ratings) and a simple correction to Kalshi weather prices did not beat the market, and the referee said so. If you had bet on every disagreement, you would have lost about 14 to 16 percent of what you staked over thousands of bets. The value of the project is that it tells you that cheaply, before you risk money. It does not predict winners, and it is not betting advice.

## Install and try it

```bash
pip install -e ".[dev]"
pytest -q
python examples/quickstart.py
```

`examples/quickstart.py` commits to a (synthetic) holdout, submits a better and an unchanged model through `PairedGate`, and verifies the query log. Gate steps are in scaled units; use `scaled_step(step_in_log_loss)` to convert.

## Status

- Core: `ladder.py` (Ladder, commitment, hash-chained log), `paired_gate.py` (paired-difference gate), `adapters.py` (1X2 probabilities to scaled gate inputs).
- Real data, free: `football_data.py` loads public results and closing odds; `experiments/real_market_gate.py` runs the gate on them.
- Read-only market tool: `market.py` compares a model probability with a live Kalshi or Polymarket quote. It abstains unless the gate validated the model.
- `cli.py`: `ladder-holdout gate` for any model's predictions CSV.
- `audit.py`: bet-log auditor (significance, closing-line value, bets needed).
- 35 tests pass (`pytest`). CI runs them on Python 3.10 and 3.12. Everything runs with no API key and no paid service.
- Not wired into Soccer Quant yet.

## Real-data result: would a free model have beaten the market? (no)

`python experiments/real_market_gate.py` (downloads about 6 MB of public CSVs once). Six leagues, 2019-20 to 2024-25. Everything is tuned on matches before 2023-07-01 (9,401 matches); the committed holdout is the 4,608 matches after. The incumbent is Pinnacle closing odds with the margin removed. The gate step is 4 standard errors, estimated from development data only.

| Candidate | Holdout log loss (Pinnacle 0.9742) | True gain vs Pinnacle | Gate |
|---|---:|---:|---|
| Elo, softmax-calibrated | 1.0011 | -0.0269 | rejected |
| Elo blended into market, weight 0.1 | 0.9752 | -0.0010 | rejected |
| Elo blended into market, weight 0.3 | 0.9784 | -0.0042 | rejected |

Now the part the gate protects you from. If you had bet 1 unit on every outcome where model probability times average closing odds exceeded 1 on the holdout, you would have placed 5,040 bets with the Elo model and lost 14.2% of stake (95% bootstrap CI -18.5% to -9.8%). The blend at weight 0.1 with a 5% threshold shows +19.7% on 39 bets, with a confidence interval of -84% to +174%: a lucky-looking small sample that the gate correctly refuses to believe. Full numbers: `results/real_market_gate.json`.

A stronger free model, `experiments/real_market_gate_poisson.py`: an online Poisson attack/defence rating model with learning rate and home advantage tuned on development data only. Same split, same gate.

| Candidate | Holdout log loss (Pinnacle 0.9742) | True gain vs Pinnacle | Gate | Naive bets (ROI, p vs no edge) |
|---|---:|---:|---|---|
| Poisson ratings | 0.9983 | -0.0241 | rejected | 4,866 bets, -15.8%, p = 1.000 |
| Poisson blended into market, 0.1 | 0.9752 | -0.0010 | rejected | 382 bets, -32.7% |
| Poisson blended into market, 0.3 | 0.9782 | -0.0040 | rejected | 2,434 bets, -19.8% |
| Poisson blended into market, 0.5 | 0.9823 | -0.0081 | rejected | 3,705 bets, -18.1% |

The Poisson model is slightly better than Elo (0.9983 against 1.0011) and still clearly worse than the closing market. Blending in more of it makes the forecast worse, not better.

This is one simple model on one data source. It shows the tool behaves sensibly on real data; it does not show that no edge exists anywhere.

## Second market: Kalshi daily-high-temperature contracts (free public API)

`python experiments/kalshi_calibration.py` pulls settled `KXHIGH*` markets for six cities and their hourly prices (about 2,400 requests, cached, no key). Price = bid/ask midpoint of the last hourly candle at least 24 hours before close. 2,448 markets in 408 city-days (events). The gate works at the event level, because the markets inside one event are not independent.

Calibration, all data pooled. The last column is the gap (resolved YES rate minus price) with a 95% interval from resampling whole events (2,000 draws):

| Price bin | Markets | Mean price | Resolved YES | Gap (95% CI) |
|---|---:|---:|---:|---|
| 0 to 0.05 | 1,209 | 1.4% | 0.9% | -0.5 pts (-1.0 to 0.0) |
| 0.05 to 0.15 | 348 | 9.2% | 7.5% | -1.7 pts (-4.3 to +1.2) |
| 0.15 to 0.35 | 386 | 24.8% | 22.5% | -2.2 pts (-6.2 to +1.8) |
| 0.35 to 0.65 | 425 | 49.5% | 51.5% | +2.0 pts (-1.8 to +5.7) |
| 0.65 to 0.85 | 68 | 70.9% | 77.9% | +7.1 pts (-3.1 to +17.1) |
| 0.85 to 1.00 | 12 | about 90% | 12 of 12 | too few markets to interpret |

**How to read this.** The direction of the gaps is consistent with a mild longshot-style pattern, but no bin from 0.05 to 0.85 has an interval that excludes zero, and the lowest bin's interval just touches zero. This is suggestive, not established. The top bins are too small to say anything (a resolved-YES rate of 100% on 12 markets is uninformative, and its bootstrap interval is degenerate).

A logistic recalibration fitted on the first 245 events (slope 1.33) was then tested on the later 163 events through the gate: **rejected**. Its mean scaled loss difference on the holdout was +0.0012 (95% CI -0.0003 to +0.0029; positive means slightly worse than the raw price). The interval includes zero, so this is "no demonstrated improvement", not "proven worse". With 163 holdout events the test has low power; a small real bias could be missed. Three months of one product type is a narrow base, and the experiment can be rerun later with `python experiments/kalshi_calibration.py` as more markets settle (cached requests are not repeated).

## Use it on your own model (any sport, any market)

```bash
ladder-holdout gate my_predictions.csv --kind 1x2 --out gate_log.json   # or --kind binary
python -m ladder_holdout.market kalshi <TICKER> --p 0.62 --gate-log gate_log.json
```

The CSV has one row per match or market with `split` (dev or holdout), `outcome`, your probabilities (`cand_h,cand_d,cand_a` or `cand_p`) and the incumbent's (`best_*`, for example de-vigged closing odds). The gate sets its step from the dev rows, queries the holdout once, prints ACCEPTED or REJECTED, and writes a hash-chained log you can hand to the market tool. Most models will be rejected, and that is the correct answer to learn before staking money.

## Model vs prediction market (read-only, no orders, not advice)

```bash
python -m ladder_holdout.market kalshi KXHIGHNY-26DEC10-T56 --p 0.30 --gate-log my_gate_log.json
python -m ladder_holdout.market polymarket xi-jinping-out-before-2027 --p 0.01
```

It fetches the public bid and ask, adds the venue fee (Kalshi's published formula, with the coefficient configurable because fees change), and prints the model's gap to the all-in cost. The default and most common answer is `ABSTAIN`, and it is forced when:

- no gate log is given, the log fails hash-chain verification, or the gate rejected the model;
- the gap does not clear spread, fee and a margin you set (default 0.03).

Only a validated model with a gap beyond that prints `SIGNAL`, worded as a hypothesis to test. The module contains no code to place, sign or cancel orders (a test enforces read-only requests). Check your local rules before trading anything anywhere; this is research tooling, not financial advice.

## Bet-log auditor: is my record skill or luck?

```bash
python -m ladder_holdout.audit examples/naive_elo_bets.csv
```

Input is a CSV with `odds` (decimal), `won` (1 or 0), and optionally `stake` and `close_prob` (the de-vigged closing probability of the same outcome). It prints ROI with a bootstrap interval; a one-sided test against "no edge" (the true win probability is the closing market's); closing-line value; and roughly how many bets you would need to detect the edge you appear to have at 80% power. With no `close_prob` it says plainly that ROI alone cannot separate skill from luck. It never recommends bets or stakes.

On the real 5,040-bet Elo record above it reports ROI -14.2%, p = 1.000 against "no edge", and a closing-line value of -0.054: no evidence of skill. Closing-line value and significance testing are standard ideas in sports-betting analysis; the contribution here is a small, tested, dependency-light tool that also verifies logs and gates models. A positive ROI over a few dozen bets is rarely distinguishable from luck, and the auditor says so.

## What the experiment shows (synthetic data, n = 2000, 20 seeds)

An attacker submits k random candidates, keeps the ones the feedback makes look good, then submits a majority-vote candidate. Every candidate's true error is 0.5, so a published score below 0.5 is overfitting.

| Queries k | Plain holdout, published minus true error | Ladder (step 0.079) |
|---:|---:|---:|
| 10 | -0.0200 | -0.0238 |
| 100 | -0.0521 | -0.0238 |
| 1000 | -0.1555 | -0.0238 |
| 5000 | -0.3123 | -0.0238 |

![Adaptive overfitting of a plain holdout vs the Ladder, synthetic](figures/overfit.png)

*Synthetic. The plain holdout's published score drifts further below the true error as queries grow. The Ladder line is flat at about -0.024 because of rounding to its coarse step (see below), not because the defense is perfect.*

The Ladder column is flat, but read it carefully: -0.0238 is a **rounding artifact of the coarse step**, not evidence of a perfect defense. The released score snaps to a grid of width 0.079 and nothing afterwards can beat it by a full step.

Step-size sweep at k = 5000 (published minus true error):

| step | mean | worst seed |
|---:|---:|---:|
| 0.0794 | -0.0236 | -0.0236 |
| 0.0400 | -0.0200 | -0.0200 |
| 0.0200 | -0.0260 | -0.0400 |
| 0.0100 | -0.0340 | -0.0500 |
| 0.0050 | -0.0420 | -0.0700 |
| 0.0025 | -0.0440 | -0.0675 |

Finer steps give finer resolution but leak more: optimism grows as the step shrinks, though even at 0.0025 it stays well below the plain holdout's -0.31. A genuinely better candidate (true error 0.40) is released as 0.397, so the mechanism does pass real signal through.

## The open problem for Soccer Quant

Soccer Quant's test set is 22,956 matches, and its neighboring models differ by roughly 0.001 to 0.01 in log loss. The default step n^(-1/3) is 0.0352 on a [0,1] loss. With log loss clipped at p >= 0.01 and rescaled, that is about 0.162 in log-loss units, so the default Ladder is far too coarse to rank those models. Using it would hide exactly the differences that matter.

**First result on the paired-difference route** (`experiments/paired_gate.py`, synthetic). Gate each candidate on its mean paired loss difference against the current best model, accepting only if it improves by more than a step. **The per-match noise sd of 0.15 log-loss in this synthetic section is an assumption.** Measured values on real data are in the next-but-one section below and in `results/real_noise.json` (`experiments/real_noise.py`): 0.016 to 0.028 between bookmakers' closing prices, 0.023 for a model blended 10% into the market, 0.23 for a plain Elo model, 0.37 for a base-rate model, all against Pinnacle. Soccer Quant's own walk-forward predictions are still needed for its real figure. Under that assumption the standard error of the mean difference at n = 22,956 is 0.00099, and (simulation agrees with the closed form to within sampling noise):

| step | false accept, 50 no-skill candidates | false accept, 200 | accept a true 0.004 gain | accept a true 0.006 gain |
|---:|---:|---:|---:|---:|
| 0.003 (3 SE) | 0.067 | 0.236 | 0.846 | 0.999 |
| 0.004 (4 SE) | 0.0014 | 0.0066 | 0.521 | 0.981 |
| 0.005 (5 SE) | 0.0000 | 0.0001 | 0.166 | 0.852 |

So a step near 0.004 log-loss would cap false accepts under 1% across 200 queries while still catching gains of about 0.006. That is about 40 times finer than the default 0.162. This is a thresholded test with a multiplicity margin, not a new idea, and it only covers non-adaptive no-skill candidates, not an adaptive attacker.

**Noise level implied by Soccer Quant's published intervals** (`experiments/implied_noise.py`, from `reports/summary.json`, n = 22,956). Backing out sd = (high - low) / (2 x 1.96) x sqrt(n) for each model's interval against Pinnacle's opening price gives 0.02 to 0.18 log-loss per match, with Dixon-Coles an outlier at 0.43 (its interval is lopsided, so normality fails there). The summary does not say how the intervals were computed; a clustered bootstrap would make these overstate per-match noise. With step = 4 SE:

| comparison | implied sd | step | smallest true gain accepted 80% of the time |
|:---|---:|---:|---:|
| Log-pool ensemble vs Pinnacle opening | 0.0245 | 0.00065 | 0.00078 |
| Pinnacle closing vs opening | 0.0814 | 0.00215 | 0.00260 |
| LightGBM vs Pinnacle opening | 0.1065 | 0.00281 | 0.00340 |
| Linear stacking vs Pinnacle opening | 0.1603 | 0.00423 | 0.00512 |
| Elo vs Pinnacle opening | 0.1785 | 0.00471 | 0.00570 |

Reading: the assumed 0.15 sits at the pessimistic end for candidates that resemble the current best model. Gaps of the size separating the published models (LightGBM to ensemble is about 0.004) are resolvable at these steps, while the ensemble-to-market gap (about 0) is a tie under any step, which matches the published verdict. The right sd for a model-search agent is the sd between each candidate and the current best, which can only be measured from per-match predictions that are not in this repo.

**Sequential search agent: greedy holdout vs the gate** (`experiments/search_agent.py`, `ladder_holdout/paired_gate.py`). **Synthetic, with assumed parameters** (per-match noise 0.05, 3% of proposals are real 0.002 gains, the rest jitter around 0 with sd 0.0004, 200 proposals, 100 trials, n = 22,956). The agent hill-climbs: each proposal is a variant of its current best, and it accepts through either a plain "better on the holdout" rule or `PairedGate`. Claimed gain is what the holdout reported; true gain is what the accepted variants really delivered.

| policy | accepted (of 200) | claimed gain | true gain | overclaim (claimed minus true) |
|:---|---:|---:|---:|---:|
| greedy | 104.0 | 0.0530 | 0.0364 | +0.0166 |
| gate 2 SE | 26.4 | 0.0296 | 0.0232 | +0.0064 |
| gate 3 SE | 11.9 | 0.0185 | 0.0164 | +0.0022 |
| gate 4 SE | 7.3 | 0.0139 | 0.0133 | +0.0007 |

![Claimed vs true gain for a sequential search agent, synthetic](figures/search_agent.png)

*Synthetic, with assumed parameters. Wider gates shrink the gap between what the holdout claims and what the agent truly gained, and also shrink the true gain.*

Both sides of the trade are real: the 4 SE gate cuts overclaiming from 0.0166 to 0.0007, but it also keeps only 0.0133 of true gain against greedy's 0.0364, because it rejects small real improvements. How large that loss is depends on the assumed jitter distribution (symmetric jitter means some tiny real gains are sitting in the 100+ variants greedy accepts), so do not read the 63% figure as a property of real models. No run ended with negative true gain under any policy.

Directions to test next, none of them done yet:
- Compute the real per-match sd from Soccer Quant's walk-forward predictions on your Mac and rerun `paired_gate.py` with it.
- Choose the step from a target resolution and a small fixed query budget (tens of queries, not thousands), then measure leakage with a realistic model-search attack rather than random vectors.
- Compare against Thresholdout and report which holds up at this n.

## Limits

- The overfitting and search-agent experiments are synthetic. The real-data result uses one simple model and public closing odds from six leagues; it does not show that no edge exists.
- The gate's noise estimate comes from development data; if the holdout period differs a lot from it, the step is miscalibrated.
- Kalshi's fee formula and market rules change and differ by place. Verify them before relying on any number from `market.py`.
- The Ladder guarantee is about leaderboard error for the best-so-far candidate. It is not a guarantee about a final selected model's true error in general.
- Commitment and log verification show the holdout and query record were not altered. They do not show the agent never saw the labels by other routes.
- Related work exists on agentic p-hacking and on withheld evaluation periods for LLM research agents, so this is an engineering and measurement contribution, not a new concept.
