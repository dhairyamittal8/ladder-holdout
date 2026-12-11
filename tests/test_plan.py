"""The planner: how many events until a yes, under an assumed truth."""
import json

import numpy as np
import pytest

from ladder_holdout.plan import plan
from ladder_holdout.simulate import market_odds, simulate_league


@pytest.fixture(scope="module")
def season():
    lg = simulate_league(20, 1, seed=1)
    odds, fair = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, seed=2)
    return lg.true_probs, odds, fair


def test_plan_orders_strengths_and_keeps_the_no_edge_case_quiet(season):
    p, odds, _ = season
    r = plan(p, odds=odds, horizon=1500, sims=60, null="point")
    full, half, none = r["rows"]
    assert full["growth_per_event"] > half["growth_per_event"] > none["growth_per_event"] == 0.0
    # growth is quadratic in the strength near zero: half the disagreement real is about a quarter of the growth
    assert 0.15 < half["growth_per_event"] / full["growth_per_event"] < 0.35
    assert full["information"]["chance_of_yes"] > half["information"]["chance_of_yes"]
    assert none["information"]["chance_of_yes"] <= 0.1 and none["profit"]["chance_of_yes"] <= 0.1
    assert full["information"]["chance_of_yes"] >= full["profit"]["chance_of_yes"]  # profit is the harder question
    med, p80 = full["information"]["median_events"], full["information"]["p80_events"]
    assert med is not None and (p80 is None or med <= p80)
    assert r["horizon"] == 1500 and r["events_given"] == len(p)


def test_plan_with_market_probs_has_no_profit_row(season):
    p, _, fair = season
    r = plan(p, market_probs=fair, sims=20, strengths=(1.0,))
    assert "profit" not in r["rows"][0] and r["null"] == "point"


def test_plan_rejects_bad_input(season):
    p, odds, _ = season
    with pytest.raises(ValueError):
        plan(p, odds=odds, null="nope")
    with pytest.raises(ValueError):
        plan(p, odds=odds, strengths=(1.5,))
    with pytest.raises(ValueError):
        plan(p, odds=odds[:-1])
    with pytest.raises(ValueError):
        plan(p, odds=odds, market_probs=odds)


def test_cli_plan_needs_no_outcome_column(tmp_path, season, capsys):
    from ladder_holdout.cli import main

    p, odds, _ = season
    path = tmp_path / "upcoming.csv"
    lines = ["model_h,model_d,model_a,odds_h,odds_d,odds_a"]
    lines += [",".join(f"{v:.6f}" for v in np.r_[p[i], odds[i]]) for i in range(len(p))]
    path.write_text("\n".join(lines) + "\n")
    out = tmp_path / "plan.json"
    assert main(["plan", str(path), "--sims", "10", "--horizon", "800", "--json", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "model exactly right" in txt and "50% of its disagreement with the market real" in txt
    assert "no edge (false alarm check)" in txt and "profit:" in txt
    assert json.loads(out.read_text())["horizon"] == 800
