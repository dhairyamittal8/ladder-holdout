"""A two-minute tour of the v0.4 API on SYNTHETIC football with a known truth.

    python examples/tour.py

1. referee: does one model beat the bookmaker? (information, profit, accuracy; valid under continuous monitoring)
2. Leaderboard: many models submitted over time, certified with false discovery rate control
3. edge_map: where is the edge? segments fixed before the results, FDR-controlled
4. EdgeOnsetDetector: an edge that only starts halfway, with a bound on false alarms

Everything here is simulated. Nothing is betting advice.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run straight from a clone
from ladder_holdout import EdgeOnsetDetector, Leaderboard, edge_map, referee  # noqa: E402
from ladder_holdout.multiple import uniform_gamma  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league  # noqa: E402

lg = simulate_league(20, 10, seed=21)  # ten seasons, 3,800 matches
truth = lg.true_probs
odds, fair = market_odds(truth, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=22)  # a noisy 5%-margin bookmaker
y = draw_outcomes(truth, seed=24)
sharp = noisy_forecast(truth, 0.04, seed=23)  # sees the truth more clearly than the bookmaker
periods = [f"season{t // 380 + 1}" for t in range(len(y))]

print("1. referee: does the sharp model beat the bookmaker?")
r = referee(sharp, y, odds=odds)
info = r["information"]
print(f"   information e-value {info['e_value']:.3g} (reject the market at 20); anytime p {info['anytime_p']:.2g}")

print("2. Leaderboard: the sharp model, one that copies the bookmaker, and one that knows nothing")
board = Leaderboard(alpha=0.05, gamma=uniform_gamma(3))  # at most three models will be submitted
copycat = fair  # the bookmaker's own fair price: no edge by construction
noisy = np.full_like(truth, 1 / 3)  # knows nothing
for name in ("sharp", "copycat", "noisy"):
    board.submit(name)
for t in range(len(y)):
    board.event(y[t], {"sharp": sharp[t], "copycat": copycat[t], "noisy": noisy[t]}, odds=odds[t])
for row in board.table():
    print(f"   {row['model']:<8} max e {row['max_e']:9.3g}  "
          + (f"certified at match {row['certified_at']}" if row["certified"] else "not certified"))

print("3. edge_map: which kinds of match carry the edge?")
m = edge_map(sharp, y, odds=odds, periods=periods)
for row in m["rows"][:4]:
    print(f"   {row['segment']:<28} e {row['e_value']:9.3g}  {'certified' if row['certified'] else ''}")

print("4. EdgeOnsetDetector: a model that only gets sharp halfway through")
late = noisy_forecast(truth, 0.2, seed=13)
late[1900:] = sharp[1900:]
d = EdgeOnsetDetector(horizon=len(y))
d.run(late, y, odds=odds)
s = d.summary()
print(f"   alarm at match {s['alarm_at']}, edge estimated to start near match {s['onset_estimate']} (true: 1900)")
print(f"   guarantee: {s['guarantee']}")
print("5. Several bookmakers: copying a sharper bookmaker beats the soft one, not the market")
sharp_book, _ = market_odds(truth, noise_sd=0.03, margin=0.02, longshot_theta=1.0, seed=25)
copy = 1 / sharp_book
copy /= copy.sum(axis=1, keepdims=True)
one = referee(copy, y, odds=odds)["information"]
both = referee(copy, y, odds={"sharp": sharp_book, "soft": odds})["information"]
print(f"   against the soft book alone: anytime p {one['anytime_p']:.2g}; against both books: anytime p {both['anytime_p']:.2g}")

print("6. Closing line: does the price move the sharp model's way before kick-off? (no results needed)")
close_fair = noisy_forecast(truth, 0.06, seed=26)  # the close knows more than the open
cl = referee(sharp, y, market_probs=fair, closing=close_fair)["closing_line"]
print(f"   anytime p {cl['anytime_p']:.2g}; {100 * cl['share_moving_towards_model']:.0f}% of prices moved its way")

print("7. Every price: an overconfident model carries information, but should a bettor follow it?")
sharpened = np.exp(2.0 * np.log(truth))
sharpened /= sharpened.sum(axis=1, keepdims=True)
r7 = referee(sharpened, y, market_probs=noisy_forecast(truth, 0.35, seed=27), labels=["home", "draw", "away"])
print("   " + r7["verdict"].splitlines()[0])
print("   " + r7["every_price"]["verdict"])
assert np.isfinite(info["e_value"])
