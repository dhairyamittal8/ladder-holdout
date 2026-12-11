"""CalibrationEProcess: anytime test that outcomes follow the model's own probabilities."""
import math

import numpy as np
import pytest

from ladder_holdout.eprocess import CALIBRATION_SHIFTS, CalibrationEProcess
from ladder_holdout.simulate import draw_outcomes, simulate_league


def _temper(p, b):
    t = p**b
    return t / t.sum(axis=1, keepdims=True)


@pytest.fixture(scope="module")
def league():
    lg = simulate_league(20, 2, seed=4)
    return lg.true_probs, draw_outcomes(lg.true_probs, seed=5)


def test_overconfident_model_is_caught_and_the_fix_points_the_right_way(league):
    p, y = league
    over = CalibrationEProcess()
    over.run(_temper(p, 1.6), y)
    s = over.summary()
    assert s["rejected_at_alpha"] and s["verdict"] == "overconfident"
    assert 0.5 < s["beta_posterior_mean"] < 0.8  # about 1 / 1.6
    under = CalibrationEProcess()
    under.run(_temper(p, 0.6), y)
    assert under.summary()["verdict"] == "underconfident" and under.beta_mean > 1.3


def test_calibrated_model_rarely_rejected(league):
    p, _ = league
    rej = 0
    for s in range(200):
        c = CalibrationEProcess()
        c.run(p, draw_outcomes(p, seed=1000 + s))
        rej += c.rejected
    assert rej / 200 <= 0.08  # alpha 0.05, 200 runs: standard error about 1.5 points


def test_batches_match_one_run(league):
    p, y = league
    a, b = CalibrationEProcess(), CalibrationEProcess()
    a.run(p, y)
    b.run(p[:300], y[:300])
    b.run(p[300:], y[300:])
    assert np.allclose(a.path, b.path) and a.max_log_e == pytest.approx(b.max_log_e)
    assert len(CalibrationEProcess().run(np.zeros((0, 3)), [])) == 0
    with pytest.raises(ValueError):
        CalibrationEProcess(betas=[0.0, 1.0])
    with pytest.raises(ValueError):
        CalibrationEProcess().run(p, y[:-1])


def test_referee_and_report_carry_calibration(league):
    from ladder_holdout import html_report, referee

    p, y = league
    pt = _temper(p, 1.6)
    r = referee(pt, y, market_probs=p)
    assert r["calibration"]["verdict"] == "overconfident"
    assert "calibration: overconfident" in r["verdict"]
    page = html_report(pt, y, market_probs=p)
    assert "Is it honest about its own confidence?" in page and "Overconfident" in page


def _draw(p, rng):
    return np.minimum((rng.random(len(p))[:, None] > np.cumsum(p, 1)).sum(1), p.shape[1] - 1)


def test_shifts_cost_at_most_a_factor_of_two_against_pure_tempering():
    rng = np.random.default_rng(5)
    p = rng.dirichlet([3, 2, 3], size=800)
    t = p ** 0.8
    y = _draw(t / t.sum(1, keepdims=True), rng)
    plain = CalibrationEProcess()
    plain.run(p, y)
    wide = CalibrationEProcess(shifts=CALIBRATION_SHIFTS)
    wide.run(p, y)
    assert np.all(np.asarray(wide.path) >= np.asarray(plain.path) + math.log(0.5) - 1e-9)


def test_shifts_catch_an_underrated_draw_and_name_it():
    rng = np.random.default_rng(8)
    p = rng.dirichlet([6, 4, 5], size=4000)
    t = p * np.exp([0.0, 0.35, 0.0])
    t /= t.sum(1, keepdims=True)
    y = _draw(t, rng)
    plain = CalibrationEProcess()
    plain.run(p, y)
    wide = CalibrationEProcess(shifts=CALIBRATION_SHIFTS)
    wide.run(p[:1000], y[:1000])
    wide.run(p[1000:], y[1000:])  # chunked feeding gives the same process
    one = CalibrationEProcess(shifts=CALIBRATION_SHIFTS)
    one.run(p, y)
    assert np.allclose(wide.path, one.path)
    s = wide.summary()
    assert wide.max_log_e > plain.max_log_e
    assert s["rejected_at_alpha"] and s["outcome_flag"]["outcome"] == 1
    assert s["outcome_flag"]["direction"] == "underrated" and "underrates outcome 1" in s["verdict"]
    assert 0.15 < s["shift_posterior_mean"][1] - s["shift_posterior_mean"][2] < 0.55


def test_referee_names_the_flagged_outcome():
    from ladder_holdout.referee import referee
    rng = np.random.default_rng(9)
    p = rng.dirichlet([6, 4, 5], size=3000)
    t = p * np.exp([0.0, 0.4, 0.0])
    t /= t.sum(1, keepdims=True)
    y = _draw(t, rng)
    r = referee(p, y, market_probs=p, labels=["home", "draw", "away"])
    assert "underrates draw" in r["calibration"]["verdict"]
    assert "draw: model" in r["verdict"]
    with pytest.raises(ValueError):
        referee(p, y, market_probs=p, labels=["home", "away"])
