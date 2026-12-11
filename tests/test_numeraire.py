"""The per-match hull null: a different margin removal (or a mixture of them) at every event."""

import math

import numpy as np
import pytest

from ladder_holdout.eprocess import MarketEProcess, NullFamily
from ladder_holdout.numeraire import HullEProcess, numeraire
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league


def _random(n, G, K, seed):
    rng = np.random.default_rng(seed)
    Q = rng.dirichlet(np.ones(K) * 2, size=(G, n))
    r = rng.dirichlet(np.ones(K) * 2, size=n)
    return r, Q


@pytest.mark.parametrize("K", [2, 3, 5])
def test_payoff_has_mean_at_most_one_under_every_member_and_mixture(K):
    r, Q = _random(400, 7, K, seed=K)
    E = numeraire(r, Q)
    assert E.min() >= 0
    assert np.einsum("gnk,nk->gn", Q, E).max() <= 1 + 1e-12
    w = np.random.default_rng(0).dirichlet(np.ones(7), size=400).T  # any mixture, event by event
    assert np.einsum("gn,gnk,nk->n", w, Q, E).max() <= 1 + 1e-12


def test_single_member_gives_the_likelihood_ratio():
    r, Q = _random(300, 1, 3, seed=1)
    E = numeraire(r, Q)
    assert np.allclose(E, r / Q[0], rtol=1e-6)


def test_belief_inside_the_hull_bets_nothing():
    r, Q = _random(200, 4, 3, seed=2)
    inside = np.einsum("g,gnk->nk", np.array([0.1, 0.2, 0.3, 0.4]), Q)
    E = numeraire(inside, Q)
    assert np.allclose(E, 1.0, atol=1e-6)


def test_payoff_is_growth_optimal_for_two_outcomes():
    """K = 2 by brute force: the best payoff on the line q_g . E <= 1 over a fine grid of E(0)."""
    r, Q = _random(50, 5, 2, seed=3)
    E = numeraire(r, Q)
    for i in range(50):
        best = -np.inf
        for e0 in np.linspace(1e-4, 1 / Q[:, i, 0].min(), 20001):
            e1 = ((1 - Q[:, i, 0] * e0) / Q[:, i, 1]).min()
            if e1 > 0:
                best = max(best, r[i, 0] * math.log(e0) + r[i, 1] * math.log(e1))
        got = r[i] @ np.log(E[i])
        assert got >= best - 1e-6


def test_exact_validity_for_a_two_event_adversary():
    """Every adaptive choice of member at each of two events: E[product] <= 1, by enumeration."""
    r, Q = _random(2, 4, 3, seed=4)
    E = numeraire(r, Q)
    worst = 0.0
    for g1 in range(4):
        # the adversary picks the second member after seeing the first outcome
        total = sum(Q[g1, 0, y1] * E[0, y1] * max(Q[g2, 1] @ E[1] for g2 in range(4)) for y1 in range(3))
        worst = max(worst, total)
    assert worst <= 1 + 1e-12


def _drift_world(seed, per_match=True, edge=False, seasons=4):
    rng = np.random.default_rng(seed)
    lg = simulate_league(20, seasons, seed=seed)
    n = len(lg.y)
    fair = noisy_forecast(lg.true_probs, 0.12, seed=seed + 1)
    theta = rng.uniform(0.95, 1.25, n) if per_match else np.full(n, 1.1)
    pi = fair ** (1.0 / theta[:, None])
    odds = 1.0 / np.minimum(pi / pi.sum(axis=1, keepdims=True) * 1.05, 0.995)
    if edge:
        return noisy_forecast(lg.true_probs, 0.06, seed=seed + 5), draw_outcomes(lg.true_probs, seed=seed + 4), odds
    return fair, draw_outcomes(fair, seed=seed + 2), odds


def test_bookmakers_own_belief_with_a_new_theta_every_match_is_not_an_edge():
    model, y, odds = _drift_world(0)
    h = HullEProcess(null=NullFamily.power())
    h.run(model, y, odds=odds)
    assert h.max_log_e < 1.0
    fixed = MarketEProcess(null=NullFamily.power())
    fixed.run(model, y, odds=odds)
    assert fixed.max_log_e > h.max_log_e


def test_real_edge_is_found_and_runs_can_be_split():
    model, y, odds = _drift_world(1, edge=True, seasons=8)
    h = HullEProcess(null=NullFamily.power())
    h.run(model, y, odds=odds)
    assert h.rejected
    split = HullEProcess(null=NullFamily.power())
    split.run(model[:1000], y[:1000], odds=odds[:1000])
    split.run(model[1000:], y[1000:], odds=odds[1000:])
    assert np.allclose(split.path, h.path)
    s = h.summary()
    assert s["null_scope"].startswith("per match") and s["null_size"] == 41


def test_batches_and_point_market():
    lg = simulate_league(20, 4, seed=7)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.3, seed=8)
    y = draw_outcomes(lg.true_probs, seed=9)
    h = HullEProcess(null=NullFamily.power())
    path = h.run(lg.true_probs, y, odds=odds, batches=lg.round_index)
    assert h.rejected and len(path) == len(y)
    first_day = int(np.flatnonzero(lg.round_index != lg.round_index[0])[0])
    assert np.all(path[: first_day - 1] == 0.0)
    with pytest.raises(ValueError, match="one way"):
        h.run(lg.true_probs[:5], y[:5], odds=odds[:5])
    q = 1 / odds / (1 / odds).sum(axis=1, keepdims=True)
    same = HullEProcess(null=NullFamily.point())
    same.run(q, y, market_probs=q)
    assert same.max_log_e == pytest.approx(0.0, abs=1e-6)


def _world(seed=3, n=900, edge=0.6):
    rng = np.random.default_rng(seed)
    true = rng.dirichlet([3, 2, 3], n)
    y = np.array([rng.choice(3, p=t) for t in true])
    mk = (1 - edge) * true + edge * rng.dirichlet([3, 2, 3], n)
    mk /= mk.sum(axis=1, keepdims=True)
    return true, y, mk


def test_referee_per_match_uses_the_hull_and_refuses_max_changes():
    from ladder_holdout.referee import referee
    true, y, mk = _world()
    odds = 1 / (mk * 1.06)
    r = referee(true, y, odds=odds, per_match=True, every_price=False)
    assert r["information"]["null_scope"].startswith("per match")
    assert r["information"]["rejected_at_alpha"]
    assert "free to change on every match" in r["verdict"]
    with pytest.raises(ValueError, match="per_match"):
        referee(true, y, odds=odds, per_match=True, max_changes=2)
    rb = referee(true, y, odds={"a": odds, "b": odds * 0.99}, per_match=True, batches=np.arange(len(y)) // 9,
                 every_price=False)
    assert rb["information"]["batches"] == 100 and "hardest_book" in rb["information"]


def test_cli_referee_per_match(tmp_path, capsys):
    from ladder_holdout.cli import main
    true, y, mk = _world(n=300)
    odds = 1 / (mk * 1.05)
    path = tmp_path / "f.csv"
    rows = ["model_h,model_d,model_a,odds_h,odds_d,odds_a,outcome"]
    rows += [",".join(f"{v:.6f}" for v in (*true[i], *odds[i])) + f",{y[i]}" for i in range(len(y))]
    path.write_text("\n".join(rows) + "\n")
    assert main(["referee", str(path), "--per-match"]) == 0
    assert "free to change on every match" in capsys.readouterr().out
    assert main(["report", str(path), "--per-match", "--out", str(tmp_path / "r.html")]) == 0
    assert "changes its margin removal on every match" in (tmp_path / "r.html").read_text()


def test_edge_map_per_match():
    from ladder_holdout.edgemap import edge_map
    true, y, mk = _world(n=900)
    odds = 1 / (mk * 1.05)
    em = edge_map(true, y, odds=odds, per_match=True, null=NullFamily.power())
    assert em["per_match"] and any(r["certified"] for r in em["rows"])
    # the bookmaker's own belief, re-shaded on every match: nothing certified
    rng = np.random.default_rng(9)
    theta = rng.uniform(0.95, 1.25, len(y))
    pi = mk ** (1 / theta[:, None])
    pi = pi / pi.sum(axis=1, keepdims=True) * 1.05
    yb = np.array([rng.choice(3, p=m) for m in mk])
    em0 = edge_map(mk, yb, odds=1 / pi, per_match=True, null=NullFamily.power(), batches=np.arange(len(y)) // 10)
    assert not any(r["certified"] for r in em0["rows"])


def test_hull_detector_is_the_sum_over_restarts():
    from ladder_holdout.detect import HullOnsetDetector
    true, y, mk = _world(n=60)
    odds = 1 / (mk * 1.05)
    fam = NullFamily.power()
    d = HullOnsetDetector(horizon=60, null=fam)
    path = d.run(true, y, odds=odds)
    Q = np.maximum(fam.probs(odds), 1e-12)
    e_y = numeraire(true, Q)[np.arange(len(y)), y]
    logs = np.array([np.log(1 + lam * (e_y - 1)) for lam in d.lambdas])
    for t in (0, 17, 59):
        per_lam = [np.exp([logs[j, s:t + 1].sum() for s in range(t + 1)]).sum() for j in range(len(d.lambdas))]
        assert path[t] == pytest.approx(math.log(np.mean(per_lam)), abs=1e-7)


def test_detect_per_match_finds_a_late_edge_and_ignores_reshading():
    from ladder_holdout.detect import detect
    rng = np.random.default_rng(5)
    n = 1500
    true = rng.dirichlet([3, 2, 3], n)
    mk = 0.4 * true + 0.6 * rng.dirichlet([3, 2, 3], n)
    mk /= mk.sum(axis=1, keepdims=True)
    model = mk.copy()
    model[700:] = true[700:]  # the edge starts at event 700
    theta = rng.uniform(0.95, 1.25, n)
    pi = mk ** (1 / theta[:, None])
    odds = 1 / (pi / pi.sum(axis=1, keepdims=True) * 1.05)
    y_book = np.array([rng.choice(3, p=m) for m in mk])
    quiet = detect(mk, y_book, odds=odds, null=NullFamily.power(), per_match=True)
    assert not quiet["alarmed"] and quiet["null_scope"] == "per match"
    y = np.array([rng.choice(3, p=t) for t in true])
    y[:700] = [rng.choice(3, p=m) for m in mk[:700]]
    hit = detect(model, y, odds={"a": odds, "b": odds * 0.995}, null=NullFamily.power(), per_match=True)
    assert hit["alarmed"] and hit["alarm_at"] > 700 and hit["books"] == ["a", "b"]
    hb = detect(model, y, odds=odds, null=NullFamily.power(), per_match=True, batches=np.arange(n) // 10)
    assert hb["alarmed"] and hb["batches"] == 150 and "within 150 batches" in hb["guarantee"]


def test_one_event_at_a_time_matches_run():
    from ladder_holdout.eprocess import devig
    true, y, mk = _world(n=40)
    odds = 1 / (mk * 1.05)
    fam = NullFamily.power()
    whole = HullEProcess(null=fam).run(true, y, odds=odds)
    step = HullEProcess(null=fam)
    Q, q_ref = fam.probs(odds), devig(odds, "multiplicative")
    for i in range(len(y)):
        step._advance(true[i], y[i], Q[:, i], q_ref[i])
    np.testing.assert_allclose(step.path, whole, atol=1e-9)


def test_leaderboard_per_match():
    from ladder_holdout.multiple import Leaderboard
    rng = np.random.default_rng(11)
    n = 1200
    true = rng.dirichlet([3, 2, 3], n)
    mk = 0.4 * true + 0.6 * rng.dirichlet([3, 2, 3], n)
    mk /= mk.sum(axis=1, keepdims=True)
    theta = rng.uniform(0.95, 1.25, n)
    pi = mk ** (1 / theta[:, None])
    odds = 1 / (pi / pi.sum(axis=1, keepdims=True) * 1.05)
    y = np.array([rng.choice(3, p=t) for t in true])
    for batch in (False, True):
        board = Leaderboard(null=NullFamily.power(), per_match=True)
        board.submit("truth")
        board.submit("book")
        for i in range(n):
            board.event(int(y[i]), {"truth": true[i], "book": mk[i]}, odds=odds[i],
                        batch=i // 10 if batch else None)
        board.flush()
        table = {r["model"]: r for r in board.table()}
        assert table["truth"]["certified"] and not table["book"]["certified"]
    with pytest.raises(ValueError, match="per_match"):
        Leaderboard(per_match=True, max_changes=2)


def test_plan_per_match():
    from ladder_holdout.plan import plan
    true, y, mk = _world(n=400)
    odds = 1 / (mk * 1.05)
    r = plan(true, odds=odds, null="power", per_match=True, sims=30, horizon=1200)
    assert r["per_match"]
    rows = {row["strength"]: row for row in r["rows"]}
    assert rows[1.0]["information"]["chance_of_yes"] > 0.8
    assert rows[0.0]["information"]["chance_of_yes"] <= 0.1
    plain = plan(true, odds=odds, null="power", sims=30, horizon=1200)
    assert rows[1.0]["growth_per_event"] <= {x["strength"]: x for x in plain["rows"]}[1.0]["growth_per_event"] + 1e-9


def test_a_fraction_of_the_numeraire_is_the_numeraire_of_the_mixed_belief():
    """1 + lam (E - 1) solves the problem for the belief lam r + (1 - lam) pi*, pi* = r / E (THEORY.md 3b)."""
    r, Q = _random(30, 6, 3, seed=8)
    E = numeraire(r, Q, steps=12)
    pi = r / E
    for lam in (0.2, 0.7):
        mixed = lam * r + (1 - lam) * pi
        direct = numeraire(mixed / mixed.sum(axis=1, keepdims=True), Q, steps=12)
        frac = 1 + lam * (E - 1)
        g_direct = (mixed * np.log(direct)).sum(axis=1)
        g_frac = (mixed * np.log(frac)).sum(axis=1)
        assert np.all(g_frac >= g_direct - 1e-5)
