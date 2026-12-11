import math

import numpy as np
import pytest

from ladder_holdout.eprocess import BettingCS, MarketEProcess, NullFamily, bet_log_eprocess, devig, shin_z


def _market(n, rng, k=3):
    q = np.exp(rng.normal(0, 0.7, (n, k)))
    return q / q.sum(1, keepdims=True)


def _draw(probs, rng):
    return (rng.random(len(probs))[:, None] > np.cumsum(probs, 1)).sum(1)


def test_devig_methods_sum_to_one_and_agree_without_margin():
    odds = np.array([[1.9, 3.6, 4.2], [1.25, 6.0, 11.0]])
    for m, par in [("multiplicative", None), ("power", 1.2), ("shin", 0.03), ("additive", None)]:
        assert np.allclose(devig(odds, m, par).sum(1), 1.0)
    fair = 1 / np.array([0.5, 0.3, 0.2])
    for m, par in [("power", 1.0), ("shin", 0.0), ("additive", None)]:
        assert np.allclose(devig(fair, m, par), [0.5, 0.3, 0.2])
    z = shin_z(odds)
    assert (z > 0).all() and (z < 0.1).all()
    with pytest.raises(ValueError):
        devig(np.array([1.0, 2.0]))


def test_ville_type_one_error_under_continuous_monitoring():
    # Outcomes drawn from the market itself; a random model. Rejecting at ANY time counts as a false positive.
    rng = np.random.default_rng(7)
    reps, n, rej = 300, 600, 0
    for _ in range(reps):
        q = _market(n, rng)
        y = _draw(q, rng)
        p = np.exp(np.log(q) + rng.normal(0, 0.4, q.shape))
        p /= p.sum(1, keepdims=True)
        e = MarketEProcess(alpha=0.05)
        e.run(p, y, market_probs=q)
        rej += e.rejected
    assert rej / reps <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps)


def test_power_when_model_is_truth_and_market_is_noisy():
    rng = np.random.default_rng(1)
    truth = _market(2000, rng)
    mk = np.exp(np.log(truth) + rng.normal(0, 0.2, truth.shape))
    mk /= mk.sum(1, keepdims=True)
    y = _draw(truth, rng)
    e = MarketEProcess()
    path = e.run(truth, y, market_probs=mk)
    assert e.rejected and e.lam_mean > 0.5 and len(path) == 2000


def test_composite_null_absorbs_a_mere_recalibration_of_the_market():
    # Truth is the market's odds de-margined with power 1.15 (a longshot-bias correction). A "model" that only applies
    # that recalibration beats the proportional de-margining, but not the power family, which contains the truth.
    rng = np.random.default_rng(3)
    n = 6000
    fair = _market(n, rng)
    odds = 1.0 / (fair**(1 / 1.15) / (fair**(1 / 1.15)).sum(1, keepdims=True) * 1.06)
    truth = devig(odds, "power", 1.15)
    y = _draw(truth, rng)
    point = MarketEProcess(null=NullFamily.point())
    point.run(truth, y, odds=odds)
    robust = MarketEProcess(null=NullFamily.power(0.85, 1.25, 41))
    robust.run(truth, y, odds=odds)
    assert point.rejected
    assert not robust.rejected
    assert abs(robust.theta_hat - 1.15) < 0.06


def test_update_matches_run_and_validates():
    rng = np.random.default_rng(0)
    q = _market(50, rng)
    y = _draw(q, rng)
    p = np.roll(q, 1, axis=1)
    a, b = MarketEProcess(), MarketEProcess()
    for i in range(50):
        a.update(p[i], y[i], market_probs=q[i])
    b.run(p, y, market_probs=q)
    assert a.log_e == pytest.approx(b.log_e) and a.max_log_e == pytest.approx(b.max_log_e)
    with pytest.raises(ValueError):
        MarketEProcess().update([0.5, 0.6], 0, market_probs=[0.5, 0.5])
    with pytest.raises(ValueError):
        MarketEProcess().update([0.5, 0.5], 0)


def test_betting_cs_covers_uniformly_in_time():
    rng = np.random.default_rng(11)
    reps, miss = 150, 0
    for _ in range(reps):
        cs = BettingCS(alpha=0.1, lo=-1, hi=1, grid=400)
        x = np.clip(rng.normal(0.05, 0.3, 800), -1, 1)
        mu = 0.05  # clipping is symmetric enough at this scale; use the clipped mean below for exactness
        mu = float(np.clip(rng.normal(0.05, 0.3, 200000), -1, 1).mean())
        for v in x:
            lo, hi = cs.update(v)
            if not lo <= mu <= hi:
                miss += 1
                break
    assert miss / reps <= 0.1 + 3 * math.sqrt(0.09 / reps)


def test_betting_cs_shrinks():
    rng = np.random.default_rng(2)
    cs = BettingCS()
    for v in rng.uniform(-0.2, 0.6, 4000):
        cs.update(v)
    lo, hi = cs.interval
    assert lo < 0.2 < hi and hi - lo < 0.05


def test_bet_log_eprocess():
    rng = np.random.default_rng(5)
    q = rng.uniform(0.2, 0.6, 3000)
    fair = (rng.random(3000) < q).astype(float)
    assert not bet_log_eprocess(fair, q)["rejected_at_alpha"]
    sharp = (rng.random(3000) < np.minimum(q + 0.06, 0.99)).astype(float)
    r = bet_log_eprocess(sharp, q)
    assert r["rejected_at_alpha"] and r["delta_posterior_mean"] > 0


def test_kelly_fractions_known_cases():
    from ladder_holdout.eprocess import kelly_fractions

    # single favourable outcome at even odds with belief 0.6: classic f* = 2p - 1 = 0.2 (other side unattractive)
    b = kelly_fractions([0.6, 0.4], [2.0, 2.0])
    assert b == pytest.approx([0.2, 0.0])
    # no edge anywhere: bet nothing
    assert kelly_fractions([0.5, 0.3, 0.2], [1.9, 3.2, 4.8]).sum() == 0.0
    # belief equals fair odds with no margin: betting everything proportionally is optimal and riskless in log terms
    b = kelly_fractions([0.5, 0.5], [2.0, 2.0])
    assert b.sum() <= 1.0 + 1e-12


def test_kelly_eprocess_valid_under_fair_book_and_finds_real_value():
    from ladder_holdout.eprocess import KellyWealthEProcess

    rng = np.random.default_rng(9)
    rej = 0
    for _ in range(60):
        q = _market(400, rng)
        y = _draw(q, rng)
        odds = 1 / (q * 1.04)  # every bet has negative expected value: the null holds
        p = np.exp(np.log(q) + rng.normal(0, 0.5, q.shape))
        p /= p.sum(1, keepdims=True)
        k = KellyWealthEProcess()
        k.run(p, y, odds)
        rej += k.rejected
    assert rej / 60 <= 0.1
    truth = _market(3000, rng)
    book = np.exp(np.log(truth) + rng.normal(0, 0.35, truth.shape))
    book /= book.sum(1, keepdims=True)
    y = _draw(truth, rng)
    k = KellyWealthEProcess()
    k.run(truth, y, 1 / (book * 1.03))
    assert k.rejected and k.summary()["best_bettor"]["log_wealth"] > 3


def test_asymptotic_cs_time_uniform_coverage_and_tighter_than_betting():
    from ladder_holdout.eprocess import asymptotic_cs

    rng = np.random.default_rng(5)
    miss = 0
    reps = 300
    for _ in range(reps):
        x = rng.normal(0.01, 0.05, 2000)
        r = asymptotic_cs(x, alpha=0.1)
        miss += bool(((r["lo"][30:] > 0.01) | (r["hi"][30:] < 0.01)).any())
    assert miss / reps < 0.13  # time-uniform: the bound must hold at all 1,970 looks at once
    x = np.clip(rng.normal(0.004, 0.03, 3000), -1, 1)
    a = asymptotic_cs(x)["interval"]
    cs = BettingCS(lo=-1, hi=1)
    for v in x:
        cs.update(v)
    b = cs.interval
    assert (a[1] - a[0]) < 0.8 * (b[1] - b[0])
