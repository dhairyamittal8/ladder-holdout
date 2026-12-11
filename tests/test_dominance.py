"""The every-price check: exact band integrals, validity by exact enumeration, and what it finds."""

import itertools

import numpy as np
import pytest

from ladder_holdout.dominance import BANDS, band_diffs, elementary_diff, murphy
from ladder_holdout.simulate import noisy_forecast, simulate_league

P = np.array([[0.55, 0.25, 0.20], [0.30, 0.30, 0.40], [0.15, 0.20, 0.65], [0.70, 0.18, 0.12]])
Q = np.array([[0.45, 0.28, 0.27], [0.38, 0.27, 0.35], [0.22, 0.22, 0.56], [0.62, 0.22, 0.16]])


def test_band_integral_matches_fine_grid():
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(3), 50), rng.dirichlet(np.ones(3), 50)
    lo, hi = np.array(BANDS[:-1]), np.array(BANDS[1:])
    pos, neg = band_diffs(p, q, lo, hi)
    for b in range(len(lo)):
        th = np.linspace(lo[b], hi[b], 20001)[:-1] + (hi[b] - lo[b]) / 40000
        for z, exact in ((0, neg), (1, pos)):
            y = np.full(len(p), 0 if z else 1)  # outcome 0 happens (z=1 for k=0) or outcome 1 does (z=0)
            d = elementary_diff(p, q, y, th).mean(axis=2)[:, 0]
            assert np.allclose(d, exact[:, 0, b], atol=1e-4)


def _all_e(rows, key):
    return np.array([r[key] for r in rows])


@pytest.mark.parametrize("truth,key", [("market", "e_better"), ("model", "e_worse")])
def test_expected_e_value_at_most_one_by_enumeration(truth, key):
    """Every hypothesis's e-value has expectation <= 1 when its null holds (the truth is the other forecast)."""
    law = Q if truth == "market" else P
    total = 0.0
    for ys in itertools.product(range(3), repeat=len(P)):
        prob = np.prod([law[i, y] for i, y in enumerate(ys)])
        r = murphy(P, np.array(ys), market_probs=Q)
        total = total + prob * _all_e(r["rows"], key)
    assert total.max() <= 1 + 1e-9
    assert total.max() > 0.5  # not trivially 0


def test_batch_mode_valid_when_a_batch_moves_together():
    """One batch of three matches whose results are driven by one shared draw (fully dependent)."""
    p, q = P[:3], Q[:3]
    cuts = np.unique(np.concatenate([[0.0, 1.0], np.cumsum(q, axis=1)[:, :-1].ravel()]))
    total = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        u = 0.5 * (a + b)
        ys = np.array([int(np.searchsorted(np.cumsum(q[i])[:-1], u, side="right")) for i in range(3)])
        r = murphy(p, ys, market_probs=q, batches=["md1"] * 3)
        total = total + (b - a) * _all_e(r["rows"], "e_better")
    assert total.max() <= 1 + 1e-9


def test_overconfident_model_wins_in_the_middle_and_loses_at_the_ends():
    lg = simulate_league(n_seasons=12, seed=5)
    r = lg.true_probs
    q = noisy_forecast(r, 0.35, seed=7)
    logit = np.log(r) * 1.6
    p = np.exp(logit - logit.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    m = murphy(p, lg.y, market_probs=q)
    assert m["n_better"] > 0 and m["n_worse"] > 0
    worse = [x for x in m["rows"] if x["worse"]]
    assert any(x["prices"][0] >= 0.65 or x["prices"][1] <= 0.20 for x in worse)  # favourites or longshots
    assert "worse on" in m["verdict"]


def test_truth_beats_a_noisy_market_and_never_loses():
    lg = simulate_league(n_seasons=12, seed=2)
    q = noisy_forecast(lg.true_probs, 0.4, seed=3)
    m = murphy(lg.true_probs, lg.y, market_probs=q)
    assert m["rows"][-1]["better"] and m["n_worse"] == 0
    assert "YES" in m["verdict"] and "worse on none" in m["verdict"]


def test_same_forecast_has_nothing_to_say():
    m = murphy(Q, np.array([0, 1, 2, 0]), market_probs=Q)
    assert "never fall on opposite sides" in m["verdict"] and m["n_better"] == m["n_worse"] == 0


def test_odds_use_every_member_and_every_book():
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.ones(3) * 5, 300)
    odds = 1 / (q * 1.05)
    y = np.array([rng.choice(3, p=x) for x in q])
    one = murphy(q, y, odds=odds)
    two = murphy(q, y, odds={"a": odds, "b": odds * 1.01})
    assert one["members"] == 66 and two["members"] == 132
    assert _all_e(two["rows"], "e_better").max() <= _all_e(one["rows"], "e_better").max() + 1e-12


def test_bad_input():
    with pytest.raises(ValueError):
        murphy(P, np.array([0, 1, 2, 0]))
    with pytest.raises(ValueError):
        murphy(P, np.array([0, 1, 2, 0]), market_probs=Q, bands=(0.5, 0.2))
    with pytest.raises(ValueError):
        murphy(P, np.array([0, 1, 2, 3]), market_probs=Q)


def test_referee_reports_every_price_and_can_skip_it():
    from ladder_holdout.referee import referee

    lg = simulate_league(n_seasons=2, seed=4)
    q = noisy_forecast(lg.true_probs, 0.3, seed=5)
    r = referee(lg.true_probs, lg.y, market_probs=q, labels=["home", "draw", "away"])
    assert "every_price" in r and "every price:" in r["verdict"]
    assert r["every_price"]["rows"][0]["outcome"] == "home"
    assert "every_price" not in referee(lg.true_probs, lg.y, market_probs=q, every_price=False)


def test_report_has_the_odds_table():
    from ladder_holdout.report import html_report

    lg = simulate_league(n_seasons=2, seed=4)
    q = noisy_forecast(lg.true_probs, 0.3, seed=5)
    page = html_report(lg.true_probs, lg.y, market_probs=q, labels=["home", "draw", "away"])
    assert "At which odds does following it pay?" in page and "Should a bettor follow it" in page
