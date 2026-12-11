"""The vectorised and windowed fast paths give the same numbers as the plain versions."""
import math

import numpy as np

from ladder_holdout.detect import EdgeOnsetDetector
from ladder_holdout.eprocess import (
    BettingCS,
    KellyWealthEProcess,
    NullFamily,
    betting_cs_batch,
    kelly_fractions,
    kelly_fractions_batch,
)
from ladder_holdout.simulate import draw_outcomes, market_odds, simulate_league


def _full_grid_batch(x, alpha=0.05, grid=2000, c=0.5):
    """betting_cs_batch as first written: every grid point updated at every step."""
    z = np.clip((np.atleast_2d(x) + 1.0) / 2.0, 0.0, 1.0)
    g_rows, n = z.shape
    m = np.linspace(0.0, 1.0, grid + 2)[1:-1]
    lkp, lkm = np.zeros((g_rows, grid)), np.zeros((g_rows, grid))
    s, ss = np.zeros(g_rows), np.full(g_rows, 0.25)
    lcur, ucur = np.zeros(g_rows), np.ones(g_rows)
    thr = math.log(1.0 / alpha)
    for t in range(1, n + 1):
        zt = z[:, t - 1]
        lam = np.sqrt(2.0 * math.log(2.0 / alpha) / ((ss / t) * t * math.log(t + 1.0)))
        d = zt[:, None] - m[None, :]
        lkp += np.log1p(np.minimum(lam[:, None], c / m) * d)
        lkm += np.log1p(-np.minimum(lam[:, None], c / (1 - m)) * d)
        inside = (np.logaddexp(lkp, lkm) + math.log(0.5)) < thr
        any_in = inside.any(axis=1)
        i0 = np.where(any_in, inside.argmax(axis=1), 0)
        i1 = np.where(any_in, grid - 1 - inside[:, ::-1].argmax(axis=1), grid - 1)
        lnew = np.where(i0 > 0, m[np.maximum(i0 - 1, 0)], 0.0)
        unew = np.where(i1 < grid - 1, m[np.minimum(i1 + 1, grid - 1)], 1.0)
        ln, un = np.maximum(lcur, lnew), np.minimum(ucur, unew)
        ok = any_in & (ln <= un)
        lcur, ucur = np.where(ok, ln, lcur), np.where(ok, un, ucur)
        s += zt
        ss += (zt - (0.5 + s) / (t + 1)) ** 2
    return np.stack([2 * lcur - 1, 2 * ucur - 1], axis=1)


def test_windowed_betting_cs_matches_the_full_grid():
    rng = np.random.default_rng(0)
    cases = [rng.uniform(-0.8, 1.0, (5, 900)), np.where(rng.random((4, 700)) < 0.03, 0.9, -0.03),
             np.concatenate([np.full((3, 300), 0.8), np.full((3, 300), -0.8)], axis=1)]
    for x in cases:
        assert np.array_equal(betting_cs_batch(x), _full_grid_batch(x))
        # the single-sequence class with the same grid gives the same final interval
        for row in x[:2]:
            cs = BettingCS(grid=2000)
            for v in row:
                cs.update(v)
            assert np.allclose(cs.interval, betting_cs_batch(row[None])[0])


def test_kelly_batch_and_vectorised_wealth_match_the_loops():
    rng = np.random.default_rng(1)
    for k in (2, 3, 6):
        r = rng.dirichlet(np.ones(k), 2000)
        o = 1.0 / rng.dirichlet(np.ones(k), 2000) * rng.uniform(0.85, 1.3, (2000, 1))
        assert np.allclose(kelly_fractions_batch(r, o), [kelly_fractions(r[i], o[i]) for i in range(2000)], atol=1e-15)
    lg = simulate_league(20, 2, seed=1)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, seed=2)
    p, y = lg.true_probs, draw_outcomes(lg.true_probs, seed=3)
    a, b = KellyWealthEProcess(), KellyWealthEProcess()
    for i in range(len(y)):
        a.update(p[i], y[i], odds[i])
    b.run(p[:300], y[:300], odds[:300])
    b.run(p[300:], y[300:], odds[300:])
    assert np.allclose(a.path, b.path, atol=1e-10) and math.isclose(a.max_log_e, b.max_log_e, abs_tol=1e-10)


def test_detector_batch_run_matches_update():
    lg = simulate_league(20, 2, seed=4)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, seed=5)
    p, y = lg.true_probs, draw_outcomes(lg.true_probs, seed=6)
    a = EdgeOnsetDetector(null=NullFamily.robust(), window=200, horizon=len(y))
    b = EdgeOnsetDetector(null=NullFamily.robust(), window=200, horizon=len(y))
    for i in range(len(y)):
        a.update(p[i], y[i], odds=odds[i])
    b.run(p, y, odds=odds)
    assert np.array_equal(a.path, b.path) and a.alarm_at == b.alarm_at and a.onset == b.onset
