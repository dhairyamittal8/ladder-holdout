import math

import numpy as np
import pytest

from ladder_holdout.inference import (
    diebold_mariano,
    long_run_variance,
    model_confidence_set,
    optimal_block_length,
    spa_test,
    stationary_bootstrap_indices,
)


def ar1(n, phi, rng, sd=1.0):
    e = rng.normal(0, sd, n)
    x = np.empty(n)
    x[0] = e[0] / math.sqrt(1 - phi * phi)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_long_run_variance_ar1():
    rng = np.random.default_rng(0)
    x = ar1(40000, 0.5, rng)
    assert long_run_variance(x, lag=60) == pytest.approx(1 / (1 - 0.5) ** 2, rel=0.1)
    assert long_run_variance(rng.normal(size=20000)) == pytest.approx(1.0, rel=0.05)


def test_dm_size_and_power():
    rng = np.random.default_rng(1)
    rej = sum(diebold_mariano(rng.normal(0, 1, 200), rng.normal(0, 1, 200)).p_two_sided < 0.05 for _ in range(400))
    assert 0.02 <= rej / 400 <= 0.085
    a, b = rng.normal(0, 1, 2000), rng.normal(0.15, 1, 2000)
    r = diebold_mariano(a, b)
    assert r.mean_diff < 0 and r.p_a_better < 0.01 and r.p_two_sided < 0.02
    assert "Diebold-Mariano" in r.text()


def test_dm_hac_controls_size_under_autocorrelation():
    rng = np.random.default_rng(2)
    naive = hac = 0
    for _ in range(300):
        d = ar1(300, 0.6, rng)
        hac += diebold_mariano(d, np.zeros(300), lag=10).p_two_sided < 0.05
        naive += diebold_mariano(d, np.zeros(300), lag=0).p_two_sided < 0.05
    assert naive / 300 > 0.25  # ignoring dependence badly over-rejects
    assert hac / 300 < 0.12


def test_block_length_grows_with_dependence():
    rng = np.random.default_rng(3)
    assert optimal_block_length(rng.normal(size=3000)) < 3
    assert optimal_block_length(ar1(3000, 0.8, rng)) > 8


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(4)
    idx = stationary_bootstrap_indices(500, 200, 10.0, rng)
    assert idx.shape == (200, 500) and idx.min() >= 0 and idx.max() < 500
    runs = (np.diff(idx, axis=1) == 1) | (np.diff(idx, axis=1) == -499)
    assert runs.mean() == pytest.approx(0.9, abs=0.02)  # continue a block with probability 1 - 1/10


def _bench_and_models(n, gains, rng, sd=1.0):
    bench = rng.normal(0, sd, n)
    models = np.stack([bench - g + rng.normal(0, sd, n) for g in gains], axis=1)
    return bench, models


def test_spa_rejects_when_one_model_is_real_and_not_otherwise():
    rng = np.random.default_rng(5)
    bench, models = _bench_and_models(2000, [0.0] * 19 + [0.12], rng)
    r = spa_test(bench, models, reps=800, block=1.0)
    assert r.best_model == 19 and r.p_consistent < 0.02
    null_rej = 0
    for s in range(40):
        bench, models = _bench_and_models(500, [0.0] * 10, np.random.default_rng(100 + s))
        null_rej += spa_test(bench, models, reps=300, block=1.0, seed=s).p_consistent < 0.05
    assert null_rej / 40 <= 0.15


def test_spa_keeps_power_where_reality_check_loses_it():
    # Adding many clearly bad models dilutes White's Reality Check but not Hansen's SPA (the reason SPA exists).
    rng = np.random.default_rng(6)
    bench, models = _bench_and_models(1500, [0.09] + [-0.6] * 60, rng, sd=1.0)
    models[:, 1:] += rng.normal(0, 2.5, (1500, 60))  # bad and noisy
    r = spa_test(bench, models, reps=1000, block=1.0)
    assert r.p_consistent < 0.05
    assert r.p_reality_check > r.p_consistent
    assert r.p_lower <= r.p_consistent <= r.p_upper


def test_model_confidence_set():
    rng = np.random.default_rng(7)
    n = 3000
    base = rng.normal(0, 1, n)
    L = np.stack([base + rng.normal(0, 0.5, n), base + 0.15 + rng.normal(0, 0.5, n), base + 0.3 + rng.normal(0, 0.5, n)], axis=1)
    r = model_confidence_set(L, alpha=0.1, reps=800, block=1.0)
    assert r.included == [0] and r.pvalues[0] == 1.0
    L2 = np.stack([base + rng.normal(0, 0.5, n) for _ in range(3)], axis=1)
    r2 = model_confidence_set(L2, alpha=0.1, reps=800, block=1.0)
    assert len(r2.included) >= 2
    assert "Model Confidence Set" in r2.text(["a", "b", "c"])
