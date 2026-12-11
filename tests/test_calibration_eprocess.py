"""CalibrationEProcess: anytime test that outcomes follow the model's own probabilities."""
import numpy as np
import pytest

from ladder_holdout.eprocess import CalibrationEProcess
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
