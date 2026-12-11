import csv
import json

import numpy as np
import pytest

from ladder_holdout.cli import main, run_referee
from ladder_holdout.ledger import PrecommitLedger
from ladder_holdout.referee import referee
from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league


@pytest.fixture(scope="module")
def world():
    lg = simulate_league(20, 4, seed=21)
    odds, fair = market_odds(lg.true_probs, seed=22)
    return lg, odds, fair


def test_sharp_model_gets_information_and_some_profit(world):
    lg, odds, _ = world
    r = referee(noisy_forecast(lg.true_probs, 0.04, seed=1), lg.y, odds=odds)
    assert r["information"]["rejected_at_alpha"]
    assert r["profit"]["max_log_e"] > 0  # wealth grew; proving profit through a 5% margin needs far more matches
    assert r["accuracy"]["gain_log_loss"] > 0
    assert "information: YES" in r["verdict"]


def test_noise_model_is_not_credited(world):
    lg, odds, _ = world
    r = referee(noisy_forecast(lg.true_probs, 1.0, seed=2), lg.y, odds=odds)
    assert not r["information"]["rejected_at_alpha"]
    assert not r["profit"]["rejected_at_alpha"]
    lo, hi = r["accuracy"]["gain_cs_log_loss"]
    assert hi < 0  # the market is clearly more accurate than noise
    rel = r["reliability_brier"]
    assert rel["model"]["miscalibration"] > rel["market"]["miscalibration"]


def test_fair_prices_skip_the_profit_question(world):
    lg, _, fair = world
    r = referee(noisy_forecast(lg.true_probs, 0.04, seed=3), lg.y, market_probs=fair)
    assert r["profit"] is None and r["information"]["null_method"] == "multiplicative"


def test_cli_referee_and_verify(tmp_path, world, capsys):
    lg, odds, _ = world
    p = noisy_forecast(lg.true_probs, 0.04, seed=4)[:300]
    path = tmp_path / "f.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outcome", "model_h", "model_d", "model_a", "odds_h", "odds_d", "odds_a"])
        for i in range(300):
            w.writerow([int(lg.y[i]), *p[i], *odds[i]])
    r = run_referee(str(path))
    assert r["events"] == 300
    assert main(["referee", str(path), "--json", str(tmp_path / "r.json")]) == 0
    assert json.load(open(tmp_path / "r.json"))["events"] == 300

    led = PrecommitLedger()
    led.commit("x", [0.5, 0.3, 0.2], starts_at="2030-01-01T00:00:00+00:00", committed_at="2029-12-31T00:00:00+00:00")
    led.settle("x", 0, odds=[2.0, 3.4, 4.5])
    cert = tmp_path / "c.json"
    cert.write_text(json.dumps(led.certificate(issued_at="2030-01-02T00:00:00+00:00")))
    assert main(["verify", str(cert)]) == 0
    assert main(["verify", str(cert), "--require-anchors"]) == 1
    assert "VALID" in capsys.readouterr().out


def test_referee_robust_null_with_drift_runs_and_reports_it():
    from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league, draw_outcomes

    lg = simulate_league(20, 1, seed=4)
    odds, fair = market_odds(lg.true_probs, noise_sd=0.12, seed=5)
    y = draw_outcomes(lg.true_probs, seed=6)
    r = referee(noisy_forecast(lg.true_probs, 0.06, seed=7), y, odds=odds, null="robust", max_changes=2)
    info = r["information"]
    assert info["null_method"] == "union" and info["null_size"] == 66 and info["null_max_changes"] == 2
    r0 = referee(noisy_forecast(lg.true_probs, 0.06, seed=7), y, odds=odds, null="power")
    # a wider null can only lower the evidence
    assert info["max_log_e"] <= r0["information"]["max_log_e"] + 1e-9
