# ladder-holdout

**A referee for "my model beats the market" claims that cannot be fooled by peeking, by trying many models, by choosing how to strip the bookmaker's margin, or by quietly deleting the losses.**

Version 0.4 adds an anytime-valid, tamper-evident proof-of-edge system on top of the original Ladder holdout oracle (still here, described in the second half). Everything is numpy-only, free, and tested (233 tests, CI on Python 3.10 and 3.12). Every validity claim is proved in [THEORY.md](THEORY.md).

## In plain English

People who build betting or forecasting models fool themselves in four standard ways:

1. **Peeking.** They check the results every week and stop the first time it looks significant. A test that promises 5% false alarms then gives about 25% (measured below).
2. **Trying many ideas.** They backtest 200 variants and report the best one. With no real edge anywhere, the best of 200 still "passes" a normal test a third of the time (32%, measured below).
3. **Choosing the benchmark.** Bookmaker odds include a margin. There are several ways to remove it, and the simple one leaves a favourite-longshot bias in place. A "model" that only removes the margin better looks like an edge to a standard test 42% of the time, with zero real information (measured below), and if the bookmaker changes its bias between seasons, even a careful fixed margin removal is fooled 17% of the time (39% if it re-shades every match).
4. **Editing the record.** They drop a bad month, or quietly change a forecast after the match.

This project closes all four doors at once:

- **Evidence that is valid whenever you look.** Instead of a p-value, it keeps an *e-value*: the wealth of a fair bet against the market. You can check it after every match, forever, and the chance it ever reaches 20 when there is no edge is at most 5%. That is a theorem (Ville's inequality), not a simulation result.
- **A benchmark that cannot be gamed.** The model must beat *every* reasonable way of removing the margin at once, not just the simplest one.
- **Forecasts that are locked before kick-off.** Each forecast is published as a SHA-256 fingerprint before the event. Afterwards anyone can check the fingerprint, the order, the timing and that no event was dropped, and recompute the evidence themselves from one JSON file.
- **Many models and many slices, honestly counted.** A live leaderboard certifies models as they are submitted, and an edge map says which kinds of match carry the edge. In both, the expected share of false certifications stays under 5% however many are tried and however their results depend on each other.
- **An alarm for an edge that starts late.** A change detector notices a model that only starts beating the market partway through, with at most a 5% chance of a false alarm over the whole run, and estimates when the edge began.
- **Four separate questions, four separate answers.** Does the model know something the market doesn't (information)? Could you make money at the real odds, margin included (profit)? Is it more accurate on average (accuracy)? Is it honest about its own confidence (calibration)? These disagree all the time, and the disagreement is where people lose money. Given closing odds there is a fifth that needs no results at all: does the price move the model's way before kick-off? And a sixth for anyone acting on it: at which odds does following the model pay, and where does it cost?

### At a glance: the usual way against this referee

Every row is a world with **no real edge**, simulated so the truth is known; the numbers are the share of records where the method still declares one (promised: at most 5%). Sections below give the setup and the power each referee keeps.

| Trap | Usual method | It says "edge" | This referee | It says "edge" |
|---|---|---:|---|---:|
| Checking every 20 matches and stopping at the first p < 0.05 | Diebold-Mariano | 24.8% | e-process, checked after every match | 0.0% |
| A better margin removal passed off as information | Diebold-Mariano vs proportional de-vig | 42.4% | margin-robust null (a family of de-vig methods) | 0.0% |
| The bookmaker's bias changes at 3 season starts | constant margin removal | 17.0% | switching null, at season starts | 0.0% |
| The bookmaker re-shades every single match | constant margin removal | 39.0% | per-match hull null | 0.0% |
| Best of 200 backtested ideas | Diebold-Mariano on the winner | 32.2% | commit the winner, e-process on fresh matches | 0.0% |
| 150 models on one board | each tested at e ≥ 20 | 80.6% | e-LOND leaderboard | 6.0% (0.4% of certified) |
| 22 slices of one record | t-test per slice | 29% | edge map (weighted e-BH) | 0% |
| A rolling window to catch a late edge | last two seasons, e ≥ 20 | 15.2% | Shiryaev-Roberts detector | 2.2% |
| Results on a matchday move together (ρ = 0.6), home-biased model | per-match test | 39.1% | settled by matchday | 2.8% |
| Same, watching for an edge that starts late | per-match change detector | 79.1% | change detector settled by matchday | 2.4% |
| Copying the sharpest bookmaker's price | test against the soft book | 100% | must beat every bookmaker | 0.0% |

The leaderboard row controls the expected share of false certifications (0.4% against a 5% target); the chance of any false win over 150 models is shown beside it.

It does not find edges and it is not betting advice. Its job is to tell you cheaply, before you risk money, whether an edge is real.

## Try it

```bash
pip install -e ".[dev]"
pytest -q                                          # 233 tests
python examples/tour.py                            # the v0.4 API in one page: referee, leaderboard, edge map, detector, books, closing line, every price
python examples/proof_of_edge.py                   # lock forecasts and odds, settle, certify, then try 5 ways to cheat
ladder-holdout verify examples/out/certificate.json --require-anchors
python examples/make_demo_csv.py                   # a simulated sharp model, in the CSV format below
ladder-holdout referee examples/out/demo_forecasts.csv
ladder-holdout referee examples/out/demo_forecasts.csv --null robust --max-changes 3   # stricter null
python examples/make_leaderboard_csv.py            # twelve models joining at different times
ladder-holdout leaderboard examples/out/leaderboard.csv --max-models 12             # certify with FDR control
ladder-holdout edgemap examples/out/demo_forecasts.csv                             # where is the edge? (16 segments, FDR control)
ladder-holdout detect examples/out/demo_forecasts.csv                              # when did an edge start? (change detector)
ladder-holdout report examples/out/demo_forecasts.csv --out report.html           # all of it on one page anyone can read
ladder-holdout plan examples/out/demo_forecasts.csv                                # before you start: how many matches until a yes?
```

`ladder-holdout report` writes a single HTML file with no outside assets: four plain-language answers, the evidence over time (hover for the value after any event), the edge map, the late-edge check and every number in a table. It follows the reader's light or dark setting and records a SHA-256 fingerprint of the input file, so a reader can tell which data it describes.

![The report's evidence chart for the demo](figures/report_chart.png)

*Simulated demo (2,280 matches). The dashed line is the bar for a yes, e = 20. The information evidence crosses it near match 600 and ends near 300; the profit evidence never reaches it, because the edge is not yet worth the 5% margin. On the page itself a legend names the dashed line and hovering shows the value after any match.*

Your own CSV has one row per event, in time order: `outcome` (0, 1, 2, ...), `model_<k>` for each outcome and either `odds_<k>` (decimal odds, margin included) or `market_<k>` (fair prices, for example an exchange or prediction-market mid); optionally `period` (for example the season) and `batch` (the matchday or kick-off date: every test, the late-edge detector included, then holds even if results on one day move together, section 3e). Closing odds in `close_<k>` columns add the closing line test (section 3g). With several bookmakers, name the odds columns `odds_<book>_<k>` (for example `odds_pinnacle_h`) and the model has to beat all of them (section 3f). For example `period,outcome,model_h,model_d,model_a,odds_h,odds_d,odds_a`. The demo is 2,280 simulated matches, a model with a third of the bookmaker's noise against a 5% margin:

```
information: YES (anytime p 0.00317, max e 316, model weight 0.84, null power)
profit: not shown (anytime p 0.123 at the real odds, margin included)
accuracy: undecided (log-loss gain +0.00466; 95% anytime CS exact [-0.0115, +0.0207], asymptotic [-0.0013, +0.0107])
  against every one of 41 de-vig members: lower bound exact -0.0161, asymptotic -0.0036
calibration: no evidence of miscalibration (anytime p 0.346; the record supports tempering by 1.05)
every price: undecided (pooled over every price and outcome)
```

The model knows something the market does not, but over six seasons that has not yet been worth the 5% margin, and the accuracy gain is not yet resolved; nor is it shown at which odds a bettor should follow it (section 3h). With the stricter null (power and Shin de-vig together, and a bookmaker that may change its longshot shading at up to 3 season starts), the information evidence falls from e = 316 to:

```
information: YES (anytime p 0.0375, max e 26.7, model weight 0.84, null union with up to 3 switches)
```

**Before you start: how long will it take?** `ladder-holdout plan` takes the model's and the market's prices for representative events (no results needed) and simulates the referee in three worlds: the model is exactly right, only half of its disagreement with the market is real, and there is no edge at all. For the demo:

```
  model exactly right:
    information: chance of a yes 95%, half the time by event 929, 80% by 1501
    profit:      chance of a yes 23%
  50% of its disagreement with the market real:
    information: chance of a yes 43%
    profit:      chance of a yes 2%
  no edge (false alarm check):
    information: chance of a yes 2%
```

Halving how right the model is cuts the evidence's growth per event to about a quarter (it is quadratic in the edge), so the record needed is about four times longer. Models are often overconfident, so the middle row is the safer plan. The planner assumes the stated truth; the referee's guarantees do not.

From Python: `from ladder_holdout import referee, PrecommitLedger, verify_certificate, MarketEProcess, BatchMarketEProcess, CalibrationEProcess, ClosingLineEProcess, Leaderboard, e_bh, edge_map, EdgeOnsetDetector, detect, html_report, plan`. The command line also runs as `python -m ladder_holdout`.

**Keeping a real ledger.** The ledger lives in two files: a public chain you can publish at any time and a private secrets file holding forecasts that are not revealed yet.

```bash
ladder-holdout ledger init book.json --model my-elo --null robust      # prints the genesis head: publish it
ladder-holdout ledger commit book.json --csv this_weekend.csv          # event_id,starts_at,model_h,model_d,model_a
ladder-holdout ledger anchor book.json                                 # print the head; push or post it somewhere public
ladder-holdout ledger anchor book.json --where "github.com/me/book commit 1a2b3c"
ladder-holdout ledger settle book.json --csv results.csv               # event_id,outcome,odds_h,odds_d,odds_a
ladder-holdout ledger status book.json
ladder-holdout ledger certify book.json --out cert.json && ladder-holdout verify cert.json --require-anchors
```

Every load re-checks every hash and re-scores every settlement, so an edited file is refused. Publishing the genesis head before the first commit is what stops a forecaster from running ten ledgers and showing you the luckiest.

## Results

### 1. Peeking and benchmark choice: false alarms when there is no edge

![False alarm rates](figures/peeking.png)

`experiments/peeking.py`, 1,000 simulated leagues of 4,560 matches each (`results/peeking.json`).

| Scenario (no real edge in either) | Test | False alarms (promised 5%) |
|---|---|---:|
| Model has no information; researcher checks every 20 matches | Diebold-Mariano, looked at once | 1.6% |
| | Diebold-Mariano, stop at first p < 0.05 | **24.8%** |
| | market e-process, checked after every match | 0.0% |
| "Model" is the bookmaker's own belief, i.e. better margin removal, no information | Diebold-Mariano vs proportional de-vig | **42.4%** |
| | e-process against proportional de-vig only | **66.0%** |
| | e-process against the margin-robust null | 0.0% |

The second block is the less known trap. Bookmaker odds carry a favourite-longshot bias, so the usual proportional margin removal is itself miscalibrated, and anything that fixes the bias looks like an edge. The margin-robust null removes it: the model has to beat the best member of a whole family of margin removals (power method, θ from 0.85 to 1.25), and that member is chosen *after* seeing the outcomes. The fitted θ averaged 1.101 against a true 1.1.

### 2. Power: how many matches to prove a real edge?

![Power](figures/power.png)

`experiments/power.py`, 200 simulated leagues of 4,560 matches per row (`results/power.json`). The bookmaker sees the truth through noise of sd 0.12 and quotes a 5% margin with a favourite-longshot bias; the model sees it through its own independent noise.

| Model noise | Exact gain per match: model alone / best blend | Information e-process: proven within 4,560 | Median matches when proven | Profit e-process (5% margin) | Diebold-Mariano, model alone, n = 1,000 / 2,280 / 4,560 |
|---:|---:|---:|---:|---:|---:|
| 1.0 (pure noise) | −0.257 / +0.000 | 3.0% | 134 | 1.0% | 0% / 0% / 0% |
| 0.18 (worse than the market) | −0.0052 / +0.0013 | 61.0% | 1,825 | 8.5% | 0% / 0% / 0% |
| 0.12 (as noisy as the market) | +0.0000 / +0.0021 | 88.5% | 1,601 | 19.5% | 5% / 4.5% / 7% |
| 0.09 | +0.0018 / +0.0027 | 96.5% | 1,336 | 27.5% | 10.5% / 14% / 24% |
| 0.06 | +0.0031 / +0.0033 | 99.5% | 1,077 | 44.5% | 20.5% / 33.5% / 61.5% |
| 0.03 | +0.0039 / +0.0039 | 100% | 1,015 | 56% | 33% / 52% / 83% |

The three columns answer different questions, which is the point. A model *as noisy as the market* is no more accurate on its own (gain 0.0000), so a model-alone accuracy test sees nothing, yet its errors are independent of the market's, so a blend of the two is better than either. The information e-process finds that 88.5% of the time, checked after every match, while Diebold-Mariano, looked at once and given the true margin removal for free, stays at its 5% false-alarm level. Even a model that is *worse* than the market on its own (noise 0.18) carries information the e-process proves in 61% of leagues. Turning information into money against a 5% margin is much harder: at noise 0.12 a Kelly bettor at the quoted odds proves profit in only 19.5% of leagues. The pure-noise row is the false-alarm check: 3%, below the promised 5%, and nonzero only because this bookmaker's own prices are noisy (the null "the market is calibrated" is slightly false here).

### 2b. When the bookmaker's margin removal drifts

`experiments/drifting_margin.py`, 200 leagues of 4,560 matches (`results/drifting_margin.json`). The margin-robust null above assumes one de-vig formula fits the whole record. Two ways that can fail, and the fixes. Rejection rates at α = 0.05:

| Scenario | point null | power, constant θ | power + Shin, constant | power, θ may switch 3 times anywhere | power, 3 switches at season starts only | power, 10 switches anywhere |
|---|---:|---:|---:|---:|---:|---:|
| No information; the book's θ changes at 3 season starts (uniform 0.95 to 1.25) | 74.5% | **17.0%** | 16.0% | 0.0% | **0.0%** | 0.0% |
| No information; the θ changes fall mid-season instead | 67.5% | 19.0% | 19.0% | 0.0% | 0.0% | 0.0% |
| No information; the book shades by Shin's model, not the power method | 19.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Real model (noise 0.06), drifting book: share proven | 100% | 99.5% | 99.5% | 81.0% | **95.0%** | 14.5% |

The first two rows are a trap the constant-θ null does not close: when the bias changes between seasons, any single θ misfits part of the record, and the bookmaker's own belief looks like an edge 17% of the time. Letting the null member switch (`MarketEProcess(max_changes=C)`, one Viterbi step per match over the members) brings that to zero, and the guarantee holds for every switching path at once. Switches cost power, because the adversary gets to place them in hindsight: three anywhere cost 19 points, ten cost 85. Allowing the switches only at season starts (`periods=season`) shrinks the adversary's choice from thousands of positions to a handful, and keeps 95% of the power. In these simulations it also produced no false alarms when the true changes fell mid-season, though that case is outside its guarantee. Choose C and the periods from how the book plausibly reprices, before looking. The Shin row is reassuring in the other direction: the power family already absorbs Shin-style shading here, so the union null (`NullFamily.robust()`) is cheap insurance rather than a necessity.

### 2c. When the bookmaker re-shades every match

`experiments/per_match_null.py`, 200 leagues of 4,560 matches (`results/per_match_null.json`). Section 2b lets the margin removal switch a few times. A bookmaker who sets its favourite-longshot tilt afresh for every fixture (per league, per kick-off slot, per how much money came in) needs a switch on every match, and allowing that many switches leaves almost no power. The per-match hull null (`referee(..., per_match=True)`, `--per-match`) asks a different question: is the model better than *every* margin removal in the family, and every mixture of them, *chosen separately for each match* with hindsight of the past? At each match it bets with the numeraire e-variable of the convex hull of the de-vig members (Larsson, Ramdas and Ruf), the bet that grows fastest when the model is right and has expected value at most 1 under every per-match choice. Proof in THEORY.md section 3b. Rejection rates at α = 0.05:

| Scenario | power, constant θ | power, 3 switches at season starts | power, 10 switches anywhere | **per-match hull, power** | per-match hull, power + Shin |
|---|---:|---:|---:|---:|---:|
| No information; θ drawn afresh for every match (0.95 to 1.25) | 39.0% | 5.0% | 0.0% | **0.0%** | 0.0% |
| No information; every match shaded by the power method or by Shin's, half and half | 15.0% | 0.5% | 0.0% | **0.0%** | 0.0% |
| No information; θ changes at 3 season starts | 12.0% | 0.0% | 0.0% | **0.0%** | 0.0% |
| Real model (noise 0.06), per-match book: share proven | 100% | 98.0% | 25.5% | **95.0%** | 95.0% |
| Real model, book with one θ throughout: share proven | 99.0% | 94.0% | 13.0% | **92.0%** | 92.5% |

![Left: with no information, the constant-margin test drifts above the e = 20 line in 39% of leagues when the bookmaker re-shades every match, while the per-match hull test stays flat at 1. Right: with a real model, the hull test crosses e = 20 in 95% of leagues, the 10-switch test in 25.5%](figures/per_match.png)

A per-match bookmaker fools the constant-θ null 39% of the time, and even the season-switching null sits right at its 5% limit, because its assumption is broken. The hull null gives no false alarms in any world and keeps 95.0% of the power where allowing 10 switches keeps 25.5%. When the simple null was true all along, the insurance costs 7 points of power (99.0% to 92.0%). The whole 200-league run takes about 3.5 minutes on four cores. It is available everywhere the margin-robust null is: the referee, the edge map, the late-edge detector (`detect(..., per_match=True)`) and the leaderboard (`Leaderboard(per_match=True)`), with batches and several bookmakers. What it gives up by design: a model whose only "edge" is knowing the bookmaker's tilt on each match is not credited, because a re-shading explains it. The setting changes the information test only: the accuracy line still compares the model with each fixed de-vig member, and the profit test needed no change, because its null (no bet has positive value at the quoted odds) already holds match by match.

### 3. The garden of forking paths: an agent tries 200 ideas and reports the best

`experiments/agent_search.py`, 500 simulated leagues per world (`results/agent_search.json`). An agent builds 200 plausible betting ideas ("these teams are underrated", "draws are mispriced", "favourites are shaded"), each a small tilt of the market price, backtests all of them on 6 seasons (2,280 matches) and keeps the best. Then each referee judges the winner.

| Referee | No real edge anywhere: false alarms | One real idea among the 200: found |
|---|---:|---:|
| Diebold-Mariano on the winner, ignoring the search | **32.2%** | 86.4% |
| Same test, Bonferroni (0.05 / 200) | 0.0% | 21.6% |
| Hansen SPA (whole search, correlation-aware) | 1.2% | 32.0% |
| Deflated Sharpe ratio > 0.95 | 0.0% | 3.0% |
| **Forward: commit the winner, run the e-process on the next 6 seasons** | **0.0%** | **87.6%** |

Probability of backtest overfitting (CSCV) across the 200 variants: 0.52 with no edge, 0.25 with one. The backtest picked the real idea 95.6% of the time.

With no edge anywhere, a third of these searches produce a "significant" winner. The corrections that account for the search (Bonferroni, SPA, deflated Sharpe) stop the false alarms but then miss a real idea most of the time, because 2,280 matches is not enough to separate it from 199 lucky neighbours after paying for the search. The forward route spends the backtest only on *choosing*, then proves the choice on fresh matches with a test that can be checked after every match: no false alarms and the highest power of the lot. The cost is time, not statistics: the proof arrives during the next seasons, not today. That is what the proof-of-edge ledger is for.

### 3b. Many models at once: a leaderboard that keeps false wins rare

`experiments/online_fdr.py`, 500 simulated runs (`results/online_fdr.json`). Two leagues play ten seasons side by side. League A's market is efficient (its price is the truth), so nothing can beat it; league B's market is noisy, so a sharper model has a real edge. 150 models are submitted at random times over the first 70% of the run: 128 for league A (small tilts of the market and good-but-redundant forecasters, all scored on the same matches, so their evidence is strongly dependent) and 22 for league B with a real edge. Each model is scored only on matches after it was submitted. The board looks after every round.

| Rule (alpha = 0.05) | Share of certified models with no edge | Chance of any false win | Real edges found | Median rounds to certify |
|---|---:|---:|---:|---:|
| Each model on its own, e ≥ 20 | 7.5% | **80.6%** | 90.3% | 83 |
| Online Bonferroni, max e ≥ 150 / 0.05 | 0.1% | 1.0% | 48.1% | 180 |
| e-LOND, board null, number of models not fixed | 0.1% | 0.8% | 47.6% | 187 |
| **e-LOND, board null, at most 150 models** | **0.4%** | 6.0% | **69.6%** | 153 |
| e-LOND, each model's own null, at most 150 models | 0.1% | 1.0% | 47.5% | 186 |
| e-BH once, after the last round (not live) | 0.1% | 0.8% | 63.3% | 278 |

![One simulated run of the live board: 150 models join over time; grey ones have no edge, blue ones do; the orange e-LOND bar steps down each time a model is certified](figures/leaderboard.png)

The picture is the first simulated run (seed 0, not a chosen one), with the board null and at most 150 models: 6 of the 22 real edges are certified and none of the 128 without an edge. Testing each model on its own at e = 20 (the dashed line) would have passed 18 real edges in this run, and also one model with no edge.

Testing every model on its own is valid one model at a time, but with 150 tries a false "win" appears in four runs out of five. e-LOND (Xu and Ramdas, 2024) gives each submission a share of the error budget and lowers every model's bar each time another model is certified; `ladder_holdout.multiple` makes it asynchronous, so a model is certified the moment its evidence clears its current bar, and the guarantee needs no independence between models.

Which null a certification refers to matters, and this is easy to get wrong. With the *board* null ("the market is calibrated given everything on the board"), the current e-values can be used directly and e-LOND finds 70% of the real edges, more than Bonferroni and months sooner than waiting for a batch e-BH. That null fits models that trade different markets, as here. With *each model's own* null ("this model adds nothing to its market"), a model's evidence is a martingale only in its own information, and a rule that stops it by looking at other models' results is no longer covered by optional stopping. The board then has to use an adjusted running maximum (an e-value of the model alone), and it ends up about as powerful as online Bonferroni. Both are offered (`--scope model`, the default, or `--scope board`); the CLI takes one CSV with a block of columns per model (`m.<model>.<k>`, empty before it joins).

### 3c. Where is the edge? Slicing a record without fooling yourself

`experiments/edge_map.py`, 300 simulated runs per world (`results/edge_map.json`). Once a model beats the market, the next question is where: on favourites, on draws, in one season? Slicing a record into segments and testing each slice is the classic way to find an edge that is not there. `ladder-holdout edgemap` fixes its segments in advance from pre-match information only (the whole record, which outcome the model leans to, how strong the market's favourite is, how far model and market disagree, one per season: 22 segments for the 12 seasons here), runs the margin-robust e-process inside each one, and certifies segments by weighted e-BH (half of the error budget on the whole record), which controls the false discovery rate over the overlapping segments under any dependence.

In the "no edge" world the bookmaker's fair price is the truth and the model is a decent but redundant forecaster. In the "local edge" world the bookmaker is sharp except on matches with a strong true favourite (about a fifth), where the model knows better. Odds carry a 5% margin and a longshot bias.

| Rule (alpha = 0.05) | No edge: runs with a false segment | Local edge: whole record found | Local edge: strong-favourite segment found | Local edge: runs with a false segment |
|---|---:|---:|---:|---:|
| t-test per segment against the proportional de-vig, p < 0.05 | **29%** | 78% | 57% | 1.3% |
| Each segment's e-value on its own, e ≥ 20 | 1% | 91% | 74% | 0% |
| **Edge map (weighted e-BH)** | **0%** | 89% | 42% | 0% |

The analyst's usual move, a t-test per slice, reports a false "edge" in 29% of runs where none exists: with 22 slices, some slice looks good by chance, and the false finds are spread over seasons and segments. Each segment's e-value read once at the end is already far safer (1%) in this world, but nothing guarantees that across 22 overlapping slices; the edge map guarantees it, and pays with power on the small segment (42% against 74%). Use the map to say where an edge is with a guarantee, and the per-segment e-values as leads to test on new data.

On the demo record (`examples/out/demo_forecasts.csv`) only "all" is certified (e = 244). The "disagreement 0.03-0.08" segment reaches e = 53 but is not certified: with 16 slices sharing the budget, a second certified slice needs e ≥ 300 (each slice other than "all" gets 1/30 of it).

### 3d. An edge that starts late: change detection with a false-alarm bound

`experiments/edge_onset.py`, 500 simulated runs per world (`results/edge_onset.json`). A model can start beating the market halfway through a record: a new data source arrives, or the market gets sloppier. The e-process from day one is the wrong alarm for that, because it must first win back everything the model lost before the change. `EdgeOnsetDetector` (and `ladder-holdout detect`) restarts the same bet at every match and adds the results (a Shiryaev-Roberts e-detector, Shin, Ramdas and Rinaldo, 2023), so old losses do not count against a new edge. With `horizon=n`, a false alarm in the first n matches has probability at most 5% (proof in THEORY.md, section 9), and it estimates when the edge began.

12 seasons (4,560 matches). The model is noisier than the market until the middle of the run; in the "late edge" world it then gets a sharp new source while the market gets noisier.

| Rule, checked after every match | No change: any false alarm | Late edge: found after the change | Median matches to notice |
|---|---:|---:|---:|
| e-process from day one, e ≥ 20 | 3.6% | 21% | 1,824 |
| Same e-process on the last two seasons only, e ≥ 20 (no guarantee) | **15.2%** | 89% | 734 |
| **Change detector, false alarms ≤ 5% over the run** | **2.2%** | **91%** | 1,236 |

![One simulated run: the edge starts at match 2,280; the change detector crosses its alarm level at about match 3,500 and stays above it, the rolling window crosses earlier but also wanders back and forth, and the day-one e-process never gets there](figures/edge_onset.png)

The day-one test is valid but misses four late edges out of five within the run. The rolling window notices sooner, but it raises a false alarm in 15% of runs with no edge at all, three times its nominal 5%, because thousands of overlapping windows each get 5%. The detector keeps the guarantee and finds 91% of late edges; it dates the start of the edge to within a median of 112 matches.

### 3e. Matches on the same day that move together

The tests above multiply one factor per match, which is only valid if each result follows the market given everything before it, including the other results of the same matchday. If a common shock moves a whole matchday (bad weather that helps underdogs, a refereeing directive), a model that leans the same way on every match sees its factors move together, and false alarms climb. `python experiments/matchday_dependence.py 2000 4` builds worlds where every match follows the market's fair price exactly, joined on each matchday of 10 by a Gaussian copula with correlation ρ, and runs records of 1,520 matches checked after every event:

| Model (no edge by construction) | ρ = 0 | ρ = 0.1 | ρ = 0.3 | ρ = 0.6 |
|---|---:|---:|---:|---:|
| home bias (+0.15 home log-odds), per match | 2.5% | 8.6% | 24.2% | 39.1% |
| home bias, settled by matchday | 1.1% | 1.5% | 1.9% | 2.8% |
| pushed towards longshots, per match | 2.4% | 3.7% | 6.2% | 11.0% |
| pushed towards longshots, by matchday | 2.6% | 2.6% | 2.9% | 3.3% |
| too confident, per match | 3.1% | 3.8% | 6.2% | 9.7% |
| too confident, by matchday | 0.9% | 1.1% | 1.4% | 1.4% |

(2,000 records per cell, bound 5%, standard error about 0.5 points.) Settling a matchday at a time (`BatchMarketEProcess`, and `batches=` in the referee, the profit test, the calibration test and the edge map) holds the bound at every ρ, because each match's betting term has mean zero under the null whatever the others do (THEORY.md 5c). It costs almost nothing: with a real edge it detected 96.8% of the time against 97.9% per match at ρ = 0, with the same median of about 760 matches, and 96.2% against 97.1% at ρ = 0.3. Add a `batch` column (the matchday, or the kick-off date) to the CSV and `referee`, `report`, `edgemap` and `leaderboard` use it and say so.

The leaderboard has the same weak spot and the same fix (`Leaderboard.event(..., batch=)`). `python experiments/leaderboard_matchdays.py 400 4`: three models with no edge (home bias, longshot push, overconfidence) share a board on 1,520 matches; runs with any false certification:

| Board | ρ = 0 | ρ = 0.3 | ρ = 0.6 | a real edge certified (ρ = 0 / 0.6) |
|---|---:|---:|---:|---:|
| board null, per match | 0.0% | 8.2% | **20.0%** | 83.0% / 79.0% |
| board null, by matchday | 0.0% | 0.2% | 0.5% | 75.5% / 71.8% |
| each model's own null, per match | 0.0% | 5.8% | 14.0% | 71.8% / 70.0% |
| each model's own null, by matchday | 0.0% | 0.2% | 0.2% | 66.2% / 62.3% |

Settling by matchday costs 5 to 8 points of power and removes the false wins.

The late-edge detector was hit hardest, because it restarts its bet at every match and adds the results, so every run of correlated matchdays counts many times. `python experiments/detect_matchdays.py 1000 4` (12 seasons, 4,560 matches; the same home-biased model with no edge; for power, an edge that starts at match 2,280):

| Detector, false alarms bounded at 5% over the record | ρ = 0 | ρ = 0.3 | ρ = 0.6 | late edge found (ρ = 0.6) | median matches to notice |
|---|---:|---:|---:|---:|---:|
| per match | 1.6% | **50.1%** | **79.1%** | 99.0% | 829 |
| by matchday (`batch=`, `BatchEdgeOnsetDetector`) | 0.6% | 1.8% | 2.4% | 98.6% | 899 |

By matchday it keeps its bound and finds the late edge as often, about 70 matches later. `detect()` (and `ladder-holdout detect`, and the report) also takes several bookmakers now: the alarm sounds only when the model beats every one of them.

### 3f. Beating one bookmaker is not beating the market

A model that reads the sharpest bookmaker's price "knows something" a softer bookmaker does not, and a test against the soft book alone will say so with growing confidence. That is true and worthless: the information was already in the market. Give the referee odds from several bookmakers (`referee(odds={"pinnacle": ..., "bet365": ...})`, or columns `odds_<book>_<k>` in the CSV) and the model has to beat every one of them: the information evidence is the running minimum of the per-book e-processes, each with its full de-vig family, which is valid under the null "at least one of these bookmakers is calibrated". Accuracy is checked against every de-vig member of every book, and the profit test bets each outcome at the best price on offer (line shopping), flagging events where the best prices together guaranteed a profit.

`python experiments/many_books.py 1000 4` (1,520 matches per record, power de-vig family per book). In the no-edge world the results follow the sharp book's own fair price, longshot bias included; the soft book sees the truth through noise with a 6% margin:

| Model | "information: YES" against the soft book alone | against every book |
|---|---:|---:|
| copies the sharp book's price | 100% | 0.0% |
| the sharp book's price plus noise | 99.9% | 1.0% |
| a blend of the two books | 100% | 0.2% |
| the truth, both books noisy (a real edge) | 100% | 96.2% |

Against the soft book alone, every copy "wins". Against every book none does more than 1% of the time, while a model that really knows more than both books is still caught 96% of the time. The leaderboard takes the same `odds_<book>_<k>` columns (or `odds={book: ...}` in Python) and names each model's hardest bookmaker.

### 3g. Closing line value, with a guarantee

Professional bettors judge a model by closing line value: does the price move its way between the bet and kick-off? It needs no results, so it carries far less noise than anything measured on outcomes, but it is usually reported as a bare average with no error control. `ClosingLineEProcess` (and `closing=` in the referee, or `close_<k>` columns in the CSV) makes it a test: under the null that the fair price is a martingale until the close, each event's move in the direction of the model's lean has mean zero, and the test bets on it as hard as the null allows (THEORY.md 5e). It settles batches too, so line moves that happen together on a matchday cannot fake it.

`python experiments/closing_line.py 2000 4` (records of 1,520 matches, checked after every match). With an exact martingale price, the worst false alarm rate over four models (the opening price, the price plus noise, and models pushed towards longshots or towards favourites) was 4.2% (bound 5%). When the close knows more than the open and the model sees the truth through noise:

| Test | detected | median matches to a yes | 80% by |
|---|---:|---:|---:|
| closing line (no results needed) | 100% | 76 | 83 |
| information against the opening price | 99.6% | 323 | 544 |
| information against the closing price | 50% | 834 | 1201 |

The closing line reaches a yes about four times sooner than the same model tested on results. The two questions differ, though: a model can predict where the price goes and still not beat the close (here half the records never showed that), and a market that drifts predictably can make the closing line test reject without any skill, so the referee reports the average move beside the evidence.

### 3h. Who should follow the model? Every price, both directions

A model can carry real information and still cost money to follow. The information and accuracy tests score the whole forecast with the log score; a bettor makes yes/no decisions at a price. `dominance.murphy` (and `every_price` in the referee, a card and a table in the report) compares two bettors at every price θ (decimal odds 1/θ): one backs an outcome whenever the model gives it more than θ, the other whenever the market does. Every proper scoring rule is a mixture of these comparisons (a Murphy diagram), so a model that wins at every price wins under every proper score. Prices are pooled into six odds bands per outcome, the difference over each band is computed exactly, each match's bet is sized from the worst case it could produce (known before kick-off), and the bands are certified in both directions with false-discovery control, against every margin removal (THEORY.md 5f).

`python experiments/every_price.py 1000 4`:

- **No edge** (the market's price is the truth; the model is the truth seen through noise of four sizes, 2,280 matches): no band was ever certified better, in 4,000 records. With bookmaker odds whose power de-vig is the truth and a 5% margin, against all 66 de-vig members: none in 1,000.
- **Overconfidence** (the truth against a noisy market, 4,560 matches; the model sharpens the truth by a factor t):

| Model | information test says yes | following it better, pooled | bands certified better | bands certified worse | a favourite or longshot band certified worse |
|---|---:|---:|---:|---:|---:|
| the truth (t = 1) | 100% | 100% | 4.5 | 0.0 | 0% |
| t = 1.3 | 100% | 99.6% | 4.6 | 0.15 | 15% |
| t = 1.6 | 100% | 40% | 2.7 | 3.8 | 99.6% |
| t = 2.0 | 100% | 0.1% | 2.1 | 6.6 | 100% |

![Murphy diagram of an overconfident model](figures/every_price.png)

*One simulated league (t = 1.6, 4,560 matches). The line is how much more the model's bettor made than the market's, per 100 matches, at each price; shaded bands are certified better or worse (false-discovery control at 5%, both directions).*

The information test says yes for every one of these models, because each knows more than the noisy market. The every-price check says who should act on it: an overconfident model still wins at middling odds (2.00 to 5.00) and loses at short odds and on longshots, and at t = 2 following the market is better overall. A YES here means the per-match null is rejected and the average gain points the same way; it is a test, not an interval for the average gain.

### 4. A real betting record: 5,040 bets from a free Elo model

![Real bet log](figures/real_bet_log.png)

`experiments/real_bet_log.py` on `examples/naive_elo_bets.csv`: every bet the v0.2 Elo model would have placed on the 2023-25 holdout of six European leagues, at average closing odds, with Pinnacle's de-margined closing probability for the same outcome (`results/real_bet_log.json`).

| Question | Method (valid at any stopping time unless noted) | Answer |
|---|---|---|
| Is the ROI above zero? | betting confidence sequence | -14.2%, 95% band -20.5% to -6.4%: **no, clearly losing** |
| Do the picks win more often than the sharp close says? | bet-log e-process, one-sided | max e = 1.45, anytime p = 0.69: **no** |
| ...or less often (adverse selection)? | same, two-sided | 91 fewer wins than the close implied; peak e = 16.8, anytime p = 0.059: **suggestive, not proven** |
| Is the closing price itself calibrated on these picks? | CORP decomposition + resampling test (fixed sample) | Brier 0.1802 = miscalibration 0.0018 − discrimination 0.0252 + uncertainty 0.2036; p = 0.20: no evidence from this test |
| ...asked again with tests aimed at over- or underconfidence (added later) | tempering e-process (anytime); logistic recalibration likelihood ratio (fixed sample) | anytime p = 0.0047, the record supports tempering 1.11; fitted slope 1.09 (standard error 0.05), p = 0.002: **no, miscalibrated** |
| Is the Sharpe ratio real? | probabilistic Sharpe ratio (fixed sample) | PSR = 0.000; minimum track record to prove an edge: infinite, because the Sharpe ratio is negative |

An earlier version of this README read the CORP test as "the close was calibrated on these picks". The calibration e-process added later says otherwise, and a plain logistic recalibration agrees. Four calibration tests have now been run on this record, so a Bonferroni factor of 4 is fair: the adjusted p-values are 0.019 and 0.008, still below 0.05. The pattern is the familiar one. These picks are mostly underdogs (median close probability 0.26), and those priced under 20% won 12.5% of the time against 14.8% priced. The close as given here, with the margin removed proportionally, overrates the longshots this model likes to back. That may come from the proportional margin removal rather than from Pinnacle, since proportional removal is known to overrate longshots. So the losses are not bad luck: the model is drawn to exactly the prices that pay too little. The ROI band first excluded zero at bet 2,811 of the file.

One caveat on order. The shipped file lists the bets in blocks (every home bet in match order, then the draws, then the aways), not in calendar order, and it has no match id. So "bet 2,811" is a position in the file, not a date. The anytime tests stay valid for that order only if no match carries two bets: once a match's home result is known, the result of its draw bet is no longer uncertain in the way the test assumes. The fixed-sample tests do not depend on order, but they also treat the bets as independent. `experiments/audit_naive_bets.py` now writes calendar order with a match column; the source site could not be reached from the environment this version was built in, so the file has not been regenerated and these numbers are from the block-ordered file.

Sliced by price (`experiments/real_bet_slices.py`, `results/real_bet_slices.json`), no slice wins more often than the close says: ROI runs from -4.4% on odds below 2 to -28.6% on odds of 5 and above, the final e-values are all below 0.08, and e-BH certifies nothing. The favourites slice is the instructive one. Its evidence touched e = 18.7 at one point, just short of 20, before falling back to 0.07; someone checking five slices after every bet, at the single-test bar, came close to announcing an edge on favourites that the full record shows is not there.

### 5. Proof of edge, and five ways to cheat it

`python examples/proof_of_edge.py` (simulated league, 1,140 matches, model twice as sharp as the bookmaker):

```
VALID certificate: 1140 settled events, e-value 25.39, anytime p 0.0225, log-loss gain anytime CS [-0.0272, +0.0336]
  evidence first reached e = 20 after 861 of 1140 matches
Cheat 1: change one revealed forecast to back the winner, then rebuild every hash
  INVALID certificate: problem: event m0000: revealed forecast does not match commitment
Cheat 2: delete a losing match (commitment and result), then rebuild every hash
  INVALID certificate: problem: anchor at entry 21: anchored head is not the chain head at that point
Cheat 3: delete only the result of a losing match, keep its commitment
  INVALID certificate: problem: 1 committed event(s) finished but never settled, e.g. ['m0018']
Cheat 4: reorder the results so the evidence peaks earlier, then rebuild every hash
  still VALID, but the verifier re-sorts by kick-off: max log e 3.796, same as the honest file (3.796)
Cheat 5: after the results, score the model against a softer market price, then rebuild every hash
  INVALID certificate: problem: event m0000: settled at a different price from the one locked in at commit time
```

The odds are locked in with each forecast (`commit(..., odds=...)`), so cheat 5 fails at the commitment; a ledger that writes odds only at settlement is flagged by `--require-committed-prices`. Cheat 2 is caught here because the cheater kept the old anchor records. A careful cheater would rewrite those too, and then only the published anchors catch it: `ladder-holdout verify` lists every anchor head with where and when it was published, `--published heads.txt` takes the heads you actually found there and fails any anchor that names a head never published, and `--require-anchors` fails any forecast not anchored before its event. That is the honest boundary of what a self-produced file can prove.

![Evidence paths](figures/evidence_paths.png)

*Simulated (seeded). The sharp model's information evidence passes e = 20 early and keeps growing; turning that information into profit against a 5% margin takes far longer. The pure-noise model touches e = 20 for a moment near match 50: in this simulation the bookmaker's prices are themselves noisy, so the null "the market is calibrated" is false and a lucky noise model can catch it briefly. Across 200 leagues that happened 3% of the time (the noise 1.0 row of the power table).*

### 6. Every guarantee, attacked

`python experiments/validity_audit.py 400 4` (about 10 minutes, output in `results/validity_audit.json`) tries to break the guarantees with the forecasts most likely to fool a test, in worlds where there is no edge by construction. The models are the market itself, the market plus noise, the market pushed towards longshots or favourites, an online recalibration that refits after every result on the very data it is tested on, and the true margin removal itself (a better de-vig, not information). Each record has 1,520 matches and is checked after every match; a rejection means the evidence reached e = 20 at any time.

| World (no edge by construction) | worst false alarm rate | stated bound |
|---|---:|---:|
| A. Point null, model against the proportional market | 3.4% (2,000 runs) | 5% |
| B. Margin-robust null, one power or Shin member true | 0.25% | 5% |
| C. Robust null, the true member switches twice (`max_changes=2`) | 0.25% | 5% |
| D. Profit at the quoted odds (Kelly wealth) | 0.25% | 5% |
| I. Per-match hull null, the bookmaker mixes members afresh every match (random mixture, or an adversary that picks the member the bettor's stake is most exposed to) | 1.5% | 5% |

World A was run again with 2,000 records because one cell read 5.25% in the first 400 (standard error 1.1 points); with five times the runs the worst cell is 3.4%, so that reading was noise. Copying the market, or knowing the true de-vig exactly, never raised a false alarm under the robust null. World I (`python experiments/validity_audit.py hull`, robust family, 400 runs per cell) attacks the per-match null directly: against random per-match mixtures it never exceeded 0.25%, and against the adversarial bookmaker, which sees the bettor's current stakes before choosing each match's shading, the worst cell was 1.5%.

The exact confidence sequence for the accuracy gain missed a constant mean at some time in at most 3.8% of runs (2,000 events, 400 runs, three distributions including one where 3% of events bring a large gain). The asymptotic one did not hold up early on that last distribution: it missed in 41% of runs when read from event 30, because the rare large gains had not appeared yet and the interval was far too narrow. The referee now trusts it only when the gains pass Cochran's rule (at least 100 events and n ≥ 25 × skewness²); otherwise it says "undecided" and how many events it needs. On a single final look, with big gains as rare as 1 in 300, the guarded interval never missed more than 0.35% of the time, against up to 76% unguarded.

The calibration test was attacked the same way, with 1,000 records of 1,500 events each whose outcomes follow the model's own probabilities: football-like forecasts, very sharp ones, very flat ones, and an adaptive model that leans on whatever has won most often so far. The worst false alarm rate was 3.9% for the tempering-only test and 4.4% for the wider one the referee runs, which also shifts each outcome's odds (bound 5%, standard error 0.7 points); the wider test named an outcome in at most 0.8% of these calibrated records. When the truth was the model flattened (p^0.8, an overconfident model) tempering caught it in 81% of runs and the suggested tempering averaged 0.80; when sharpened (p^1.25), 90%, with the suggestion averaging 1.25. So the tempering it suggests is the right fix, not only a warning. The wider test pays little for its breadth there (78% and 88%), and never named an outcome. When the model underrated draws (truth p·e^0.25 on the draw), tempering caught it in 31% of runs and the wider test in 72%, naming the draw in 59%.

The tamper fuzzer makes 400 random single edits to a certificate of 80 matches settled in rounds, each round anchored:

- **A forger who edits and does not rehash** was caught every time, for every kind of edit.
- **A careful forger who rebuilds every hash, anchors included**, checked from the file alone, was caught on forecasts, nonces, odds, commit times and deletions. Changing a result passed (46 of 46). Moving a kick-off time, swapping two records or duplicating one mostly passed too, but without changing the evidence. The file alone cannot know the real results.
- **The same careful forger, checked against the anchor heads that were really published** (`--published`), was caught on every edit that changed the evidence. The single edit that passed deleted a record after the last anchor and left the evidence unchanged.

So publish the anchor heads somewhere you do not control (a tweet, a git tag, an email to a third party) and verify with `--published`; results can also be checked against any public results archive.

## How it works

**Information: a test martingale against the market.** For event t with outcomes k, the model gives p_t, the market gives fair probabilities q_t (decimal odds with the margin removed). Fix a bettor who believes r_t = λ p_t + (1 − λ) q_t. Under the null "outcomes follow q_t", the product E_t(λ) = Π_s r_s(y_s) / q_s(y_s) is a nonnegative martingale with mean 1, *whatever the model does between events*, because each p_s is fixed before y_s is drawn. Mixing over a grid of λ with a uniform prior (a universal portfolio) keeps the martingale property and adapts to how much of the model to trust; the posterior mean of λ is reported. Ville's inequality gives P(sup_t E_t ≥ 1/α) ≤ α, so the test can be checked after every event and stopped at any time, and `anytime_p = 1 / max_t E_t` is a valid p-value at any stopping time.

**Margin-robust null via universal inference.** With odds, q is not observed; it depends on how the margin is removed. `NullFamily.power()` (and `.shin()`) define a family q_θ. The e-value divides the mixture numerator by sup_θ Π_s q_{θ,s}(y_s), the best-fitting null member chosen in hindsight (Wasserman, Ramdas and Balakrishnan, 2020). It is bounded by the martingale for the true θ, so validity holds for every member simultaneously, at the cost of a little power. `NullFamily.union()` (for example `NullFamily.robust()`, power and Shin together) widens the family, and `max_changes=C` lets the true member switch up to C times: the denominator becomes the likelihood of the best member path with at most C switches, kept up to date by one Viterbi step per event (O(C × members) work), and the statistic is still bounded by the martingale for the true path.

**A bookmaker who re-shades every match: the numeraire e-variable.** With `per_match=True` the null is "at every match the outcome follows some member of the family, or some mixture of members, chosen afresh with hindsight of everything before". No likelihood ratio can serve that null, because the denominator would have to follow a different member on every match. Instead, for each belief r_t the bet at match t is the vector E_t that maximises the expected log growth Σ_k r_{t,k} log E_t(k) subject to q_g · E_t ≤ 1 for every member g. Under any distribution in the convex hull of the members the bet is then worth at most 1 in expectation, so the product of the bets is a nonnegative supermartingale under every per-match choice and Ville's bound applies. The optimal E_t is r_t divided by the reverse information projection of r_t onto the hull (the numeraire e-variable, Larsson, Ramdas and Ruf; Grünwald, de Heide and Koolen's RIPr), so its growth is the KL divergence from the belief to the nearest re-shading of the odds. `numeraire()` solves it with a log-barrier Newton method vectorised over matches and then rescales so every constraint holds exactly, so validity never depends on the solver. One solve per match serves every degree of trust: staking a fraction λ of the bet, 1 + λ(E_t − 1), is itself the optimal bet for a belief on the line between the model and its projection (THEORY.md 3b, Claim 3), and the evidence mixes over λ.

**Profit: Kelly wealth at the real odds.** `KellyWealthEProcess` runs bettors that stake exact multi-outcome Kelly fractions (Smoczynski and Tomkins, 2010) for beliefs λ p + (1 − λ) q, scaled by 1/4, 1/2, 1, and paid at the quoted odds, margin included. Under the null "no outcome has positive expected value at the quoted odds" every such bettor's wealth is a nonnegative supermartingale, so the same Ville bound applies. This is the stricter question and the one that matters for money.

**Accuracy: confidence sequences for the log-loss gain.** Two intervals that hold at every time simultaneously: an exact one for bounded observations (hedged-capital betting CS, Waudby-Smith and Ramdas, 2024, with a predictable plug-in bet and endpoints rounded outward), and an asymptotic one from a Gaussian mixture (time-uniform central limit theory, Waudby-Smith, Arnold, Wu, Wang and Ramdas, 2024), which is much tighter but only valid as n grows. Diebold-Mariano with Newey-West variance and the Harvey-Leybourne-Newbold correction is reported for reference, labelled as a fixed-sample test.

**Calibration: is the model honest about its own confidence?** `CalibrationEProcess` tests "outcomes follow the model's own probabilities" against tempered versions p^β (β below 1 flattens an overconfident model, above 1 sharpens an underconfident one), mixed over β. It is a test martingale for the same reason as above, needs no market, and reports the β the record supports, which is a direct fix. A model can carry real information and still be overconfident; on a simulated league a model sharpened to p^1.6 was flagged with suggested β 0.67 (the exact fix is 1/1.6 ≈ 0.63). For two- and three-outcome markets the alternatives also shift each outcome's odds, p^β·e^δ, so it catches a model that is wrong about one outcome in particular and names it, as in `calibration: underrates draw (...); draw: model 24.7% on average, happened 32.5%`. A football model that underrates draws by 0.25 on the log-odds was caught in 77% of 1,520-match records, against 25% for tempering alone; when the truth was pure over- or underconfidence it never named an outcome. The wider family costs at most a factor of 2 in evidence against pure tempering (THEORY.md 5b).

**Precommitment ledger.** `PrecommitLedger.commit()` publishes SHA-256(event id, probabilities, 16-byte random nonce) before the event; nothing about the forecast leaks. `settle()` reveals forecast and nonce with the odds and result. Every entry is hash-chained. `verify_certificate()` recomputes from the file alone: chain integrity, one commitment per event and before its start, digest match on every reveal, no finished event left unsettled (judged by the verifier's own clock, so a backdated issue date hides nothing), prices locked in at commit time used unchanged, anchors consistent with the chain, and the e-value and confidence sequence recomputed in canonical order (kick-off time, then id) so the producer cannot reorder events to inflate the running maximum. Because the evidence is a test martingale, the producer may retrain or switch models between events as often as they like, and may skip events, as long as the decision is made before the outcome; none of that inflates the false-alarm rate.

**Batch tools for a finished backtest** (`inference.py`, `calibration.py`, `sharpe.py`): stationary bootstrap (Politis and Romano) with automatic block length (Politis and White, corrected by Patton, Politis and White); White's Reality Check and Hansen's SPA test (consistent, lower, upper p-values) for "is the best of M models really better than the benchmark?"; the Hansen, Lunde and Nason model confidence set; the CORP decomposition of Brier or log score into miscalibration, discrimination and uncertainty via isotonic regression (Dimitriadis, Gneiting and Jordan, 2021) with a resampling calibration test; probabilistic and deflated Sharpe ratios, minimum track record length and the probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey and López de Prado). The special functions (normal, Student t, chi-square, incomplete beta) are implemented in `_special.py` and checked against scipy in the tests.

**Many models: false discovery rate with e-values** (`multiple.py`). Batch e-BH (Wang and Ramdas, 2022) certifies the k largest e-values, where k is the largest count with e_(k) ≥ m / (α k). The live board uses e-LOND (Xu and Ramdas, 2024) in an asynchronous form: hypothesis j gets a share γ_j of the budget (Σ γ_j ≤ 1) and is certified as soon as its evidence reaches 1 / (α γ_j (D + 1)), where D is the number of other models certified so far. Because certifications are never withdrawn, D is at most the final number of other certifications, so 1{certify j} / R ≤ X_j α γ_j and the FDR is at most α Σ_null γ_j E[X_j] ≤ α under any dependence, for any evidence X_j with E[X_j] ≤ 1 under its null. With the board null, X_j is model j's e-process read when it is certified (a stopping time of the shared information). With each model's own null, X_j is F(max e_j), where F is an adjuster (Dawid et al., 2011) matched to e-LOND's bars: F(y) = Σ_{d<K} b_d 1{y ≥ K b_d} with b_d = 1/(α γ_j (d+1)), which has E[F] ≤ 1 for the maximum of any test martingale and only grows, so a certification made today still holds for the final value.

**Where is the edge** (`edgemap.py`). Segments are rules that use only pre-match information, so restricting the e-process to a segment keeps it a test martingale for "the market is calibrated on this segment". All segments are read at the same fixed final time, so each is an e-value, and weighted e-BH (each e-value multiplied by its weight, weights summing to the number of segments) controls the false discovery rate under any dependence, including the heavy overlap between segments.

**When did the edge start** (`detect.py`). The e-detector sums the e-processes started at every event, M_t = Σ_j E_{j:t}, updated in one step per event as M_t = (M_{t-1} + 1) × factor for each trust weight. Under the null M_t − t is a martingale started at 0, so an alarm at M_t ≥ c has average run length at least c and probability at most n / c of going off in the first n events; `horizon=n` sets c = n / α. With odds and a family of margin removals, each restart divides by its own best-fitting member, which keeps the bound.

**Known-truth simulator** (`simulate.py`): double round-robin leagues with Poisson goals and mean-reverting team strengths, a bookmaker that sees the truth through noise and quotes odds with a margin and a favourite-longshot bias, and models of any chosen sharpness. Every experiment above can be checked against the exact truth.

## Real football: the full battery

`python experiments/real_football_referee.py` runs the referee on the six-league football-data.co.uk holdout (Elo and two blends against Pinnacle's close with the margin-robust null, and against the average bookmaker), then Hansen's SPA over 45 Elo variants tried on the holdout, and the 90% model confidence set. The data host could not be reached from the environment this version was built in, so that script was not run on real data here and no real-data numbers from it are claimed; `--smoke` runs the identical pipeline on simulated data in the same format, and a test does exactly that in CI. The v0.2 real-data results it extends (Elo and Poisson models rejected against the closing line) are in the second half of this README.

## What is new here, and what is not

The pieces are established statistics, cited above. Closely related work: Choe and Ramdas, "Comparing sequential forecasters" (arXiv 2110.00115), anytime-valid comparison of two forecasters by e-processes and confidence sequences; Henzi and Ziegel, "Valid sequential inference on probability forecast performance" (Biometrika, 2022); Arnold, Henzi and Ziegel on sequentially valid calibration tests; Shafer and Vovk's game-theoretic probability, where testing by betting starts. What this repository contributes is the combination for betting markets specifically: a composite null over margin-removal methods so the bookmaker's bias cannot be claimed as skill, extended to a bookmaker who re-shades every single match (a per-match convex-hull null tested with the numeraire e-variable, with one solve per match serving every stake fraction), and over several bookmakers so a copy of the sharpest price cannot be claimed either, betting factors settled a matchday at a time so results that move together cannot fake an edge, extended to a bookmaker whose bias drifts (a switching null whose universal-inference denominator is computed online by a Viterbi recursion, optionally only at season starts), an accuracy comparison against every margin removal at once by an intersection-union bound, a change detector that notices an edge appearing late with a bound on false alarms over the whole run, a segment map that says where an edge lives with false discovery rate control over overlapping pre-match slices, an always-open leaderboard that certifies many models with false discovery rate control under any dependence (asynchronous e-LOND over the per-model e-processes, with an adjuster matched to its bars when each model's own null is meant), a separate margin-inclusive profit test, closing line value turned into an anytime-valid test that needs no results, a Murphy-diagram check of which odds a bettor should follow the model at, certified in both directions against every margin removal, a commit-reveal ledger whose certificate anyone can recompute offline including checks for dropped events and reordering, measured failure rates of the usual tests on a known-truth simulator, and an honest application to a real betting record. If you know of prior work that already does this combination, please open an issue and it will be cited.

## Limits

- Validity assumes each forecast is fixed before its outcome and that, under the null, outcomes follow the market's fair price given the past. Results inside one matchday may move together; give a `batch` column and every test, the late-edge detector included, stays valid whatever that dependence is (section 3e). Without it the tests treat events as sequential in kick-off order, which can give too many false alarms when results on a day move together.
- The margin-robust null covers the de-vig families you give it (power, Shin, or both), with one member for the whole record or, with `max_changes=C`, a member that may switch up to C times. With `per_match=True` the member, or any mixture of members, may change on every match (section 2c). A margin removal that none of the families, or their mixtures, describes is still outside the null, and the test could then reject because of the bookmaker, not the model. Each allowed switch costs power (section 2b); the per-match null costs a fixed amount instead (7 points in section 2c's simulation).
- The profit test uses the quoted odds and ignores limits, stake caps, account restrictions and odds moving after the forecast. Real profit is harder than this test.
- The exact confidence sequence for the accuracy gain is valid for any distribution but wide; the asymptotic one is tight but only valid as n grows. With rare large gains it can be far too narrow early (section 6), so the referee calls accuracy from it only when the gains pass Cochran's rule (`gain_asymptotic_cs_trusted`).
- Odds supplied at settlement are written after the result. Lock the price in with `commit(..., odds=...)` (or the `odds_<k>` columns in a commit CSV) so it is hashed before the event, and verify with `--require-committed-prices`; otherwise check the odds against an outside archive.
- The exact confidence sequence covers a gain that stays the same over time. If the advantage drifts, the interval is the last one consistent with a constant gain and `gain_cs_no_constant_mean` is set; use the information e-process or the change detector for a changing edge.
- A certificate proves the forecasts were fixed relative to its anchors. It cannot prove the producer did not run several ledgers and publish only the best one: register the ledger's first hash publicly before starting, or divide the e-value by the number of ledgers.
- Simulated results depend on the simulator's assumptions (Poisson goals, log-noise markets). The real-data results use one simple model and public closing odds; they do not show that no edge exists anywhere.

---

## v0.3 and earlier: the Ladder holdout oracle (still included)

A holdout oracle for autonomous research agents. It does three things:

1. **Commits** to the holdout labels before any query (SHA-256 of labels plus a secret nonce, revealed at the end).
2. **Answers through the Ladder** (Blum and Hardt, 2015): a new score is released only if it beats the best released score by more than `step`; otherwise the previous best is repeated.
3. **Logs every query** in a hash chain, so a published log can be checked for tampering or dropped entries.

The Ladder and reusable-holdout ideas are from the literature. What this part adds is a small, tested implementation plus an experiment on how it behaves, aimed at agents that run many adaptive backtests.


### In plain English

Many people build a betting or forecasting model, test it on old data over and over, keep the version that looks best, and then believe the result. That is how a model that has no real skill can look brilliant: if you try enough versions, one will look good by luck. This project is a referee for that problem.

- You lock away a set of past results the model has never seen, and the lock is checkable.
- Each new model version gets a single yes or no: did it genuinely beat the incumbent, by more than normal noise?
- Every question asked is recorded in a log that can be checked for tampering.
- A bet-log auditor does the same job for a bettor's record: is it skill, or luck?
- A read-only tool compares your model to a live Kalshi or Polymarket price, and says "abstain" unless the model has earned trust.

What happened when I tested it on real data: simple football models (Elo, Poisson ratings) and a simple correction to Kalshi weather prices did not beat the market, and the referee said so. If you had bet on every disagreement, you would have lost about 14 to 16 percent of what you staked over thousands of bets. The value of the project is that it tells you that cheaply, before you risk money. It does not predict winners, and it is not betting advice.

### Install and try it

```bash
pip install -e ".[dev]"
pytest -q
python examples/quickstart.py
```

`examples/quickstart.py` commits to a (synthetic) holdout, submits a better and an unchanged model through `PairedGate`, and verifies the query log. Gate steps are in scaled units; use `scaled_step(step_in_log_loss)` to convert.

### Status

- Core: `ladder.py` (Ladder, commitment, hash-chained log), `paired_gate.py` (paired-difference gate), `adapters.py` (1X2 probabilities to scaled gate inputs).
- Real data, free: `football_data.py` loads public results and closing odds; `experiments/real_market_gate.py` runs the gate on them.
- Read-only market tool: `market.py` compares a model probability with a live Kalshi or Polymarket quote. It abstains unless the gate validated the model.
- `cli.py`: `ladder-holdout gate` for any model's predictions CSV.
- `audit.py`: bet-log auditor (significance, closing-line value, bets needed).
- CI runs the tests on Python 3.10 and 3.12. Everything runs with no API key and no paid service.
- Not wired into Soccer Quant yet.

### Real-data result: would a free model have beaten the market? (no)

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

### Second market: Kalshi daily-high-temperature contracts (free public API)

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

### Use it on your own model (any sport, any market)

```bash
ladder-holdout gate my_predictions.csv --kind 1x2 --out gate_log.json   # or --kind binary
python -m ladder_holdout.market kalshi <TICKER> --p 0.62 --gate-log gate_log.json
```

The CSV has one row per match or market with `split` (dev or holdout), `outcome`, your probabilities (`cand_h,cand_d,cand_a` or `cand_p`) and the incumbent's (`best_*`, for example de-vigged closing odds). The gate sets its step from the dev rows, queries the holdout once, prints ACCEPTED or REJECTED, and writes a hash-chained log you can hand to the market tool. Most models will be rejected, and that is the correct answer to learn before staking money.

### Model vs prediction market (read-only, no orders, not advice)

```bash
python -m ladder_holdout.market kalshi KXHIGHNY-26DEC10-T56 --p 0.30 --gate-log my_gate_log.json
python -m ladder_holdout.market polymarket xi-jinping-out-before-2027 --p 0.01
```

It fetches the public bid and ask, adds the venue fee (Kalshi's published formula, with the coefficient configurable because fees change), and prints the model's gap to the all-in cost. The default and most common answer is `ABSTAIN`, and it is forced when:

- no gate log is given, the log fails hash-chain verification, or the gate rejected the model;
- the gap does not clear spread, fee and a margin you set (default 0.03).

Only a validated model with a gap beyond that prints `SIGNAL`, worded as a hypothesis to test. The module contains no code to place, sign or cancel orders (a test enforces read-only requests). Check your local rules before trading anything anywhere; this is research tooling, not financial advice.

### Bet-log auditor: is my record skill or luck?

```bash
python -m ladder_holdout.audit examples/naive_elo_bets.csv
```

Input is a CSV with `odds` (decimal), `won` (1 or 0), and optionally `stake` and `close_prob` (the de-vigged closing probability of the same outcome). It prints ROI with a bootstrap interval; a one-sided test against "no edge" (the true win probability is the closing market's); closing-line value; and roughly how many bets you would need to detect the edge you appear to have at 80% power. With no `close_prob` it says plainly that ROI alone cannot separate skill from luck. It never recommends bets or stakes.

On the real 5,040-bet Elo record above it reports ROI -14.2%, p = 1.000 against "no edge", and a closing-line value of -0.054: no evidence of skill. Closing-line value and significance testing are standard ideas in sports-betting analysis; the contribution here is a small, tested, dependency-light tool that also verifies logs and gates models. A positive ROI over a few dozen bets is rarely distinguishable from luck, and the auditor says so.

### What the experiment shows (synthetic data, n = 2000, 20 seeds)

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

### The open problem for Soccer Quant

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

Directions to test next:
- Compute the real per-match sd from Soccer Quant's walk-forward predictions on your Mac and rerun `paired_gate.py` with it.
- Choose the step from a target resolution and a small fixed query budget (tens of queries, not thousands), then measure leakage with a realistic model-search attack rather than random vectors.
- ~~Compare against Thresholdout~~: done in v0.4, below.

**Thresholdout against the Ladder, same attack** (`experiments/thresholdout_vs_ladder.py`, `results/thresholdout.json`, synthetic as above). `ThresholdoutHoldout` (Dwork et al. 2015) answers with the training score unless the holdout disagrees by more than a noisy threshold (T = 0.04, noise scale 0.01), and spends budget only then. Published minus true error for the attacker's boosted candidate:

| Queries k | Plain holdout | Ladder (step 0.079) | Thresholdout | Thresholdout holdout uses |
|---:|---:|---:|---:|---:|
| 10 | -0.0168 | -0.0198 | -0.0073 | 2.7 |
| 100 | -0.0512 | -0.0238 | -0.0286 | 19.7 |
| 1000 | -0.1558 | -0.0238 | -0.0423 | 203 |
| 5000 | -0.3121 | -0.0238 | -0.0799 | 978 |

With ten queries Thresholdout leaks least. By a hundred the Ladder is ahead, and Thresholdout's leakage keeps growing with the budget (to -0.080 at 5,000 queries, still a quarter of the plain holdout's), while the Ladder stays at its rounding floor of -0.024. An honest candidate with true error 0.40 is reported as 0.402 by the plain holdout and by Thresholdout, and 0.397 by the Ladder, so both pass real signal through. For a handful of adaptive queries Thresholdout is the better choice in this setup; for hundreds or more, the Ladder, with the step-size caveat above.

### Limits

- The overfitting and search-agent experiments are synthetic. The real-data result uses one simple model and public closing odds from six leagues; it does not show that no edge exists.
- The gate's noise estimate comes from development data; if the holdout period differs a lot from it, the step is miscalibrated.
- Kalshi's fee formula and market rules change and differ by place. Verify them before relying on any number from `market.py`.
- The Ladder guarantee is about leaderboard error for the best-so-far candidate. It is not a guarantee about a final selected model's true error in general.
- Commitment and log verification show the holdout and query record were not altered. They do not show the agent never saw the labels by other routes.
- Related work exists on agentic p-hacking and on withheld evaluation periods for LLM research agents, so this is an engineering and measurement contribution, not a new concept.
