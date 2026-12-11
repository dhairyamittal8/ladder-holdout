import math

import numpy as np
import pytest

from ladder_holdout.detect import EdgeOnsetDetector
from ladder_holdout.eprocess import NullFamily
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league


def _world(seed, change_at=None, n_seasons=4):
    lg = simulate_league(20, n_seasons, seed=seed)
    t = lg.true_probs
    n = len(t)
    nu = n if change_at is None else change_at
    mkt = t.copy()
    mkt[nu:] = noisy_forecast(t, 0.15, seed=seed + 1)[nu:]
    model = noisy_forecast(t, 0.15, seed=seed + 2)
    model[nu:] = noisy_forecast(t, 0.02, seed=seed + 3)[nu:]
    y = draw_outcomes(t, seed=seed + 4)
    return model, y, mkt, n


def test_fast_and_general_paths_agree():
    model, y, mkt, _ = _world(1, change_at=200, n_seasons=1)
    a = EdgeOnsetDetector(threshold=1e6).run(model, y, market_probs=mkt)
    b = EdgeOnsetDetector(threshold=1e6)
    for i in range(len(y)):
        b.update(model[i], y[i], market_probs=mkt[i])
    assert np.allclose(a, np.asarray(b.path), atol=1e-8)


def test_window_is_never_larger():
    model, y, mkt, _ = _world(2, change_at=150, n_seasons=1)
    full = EdgeOnsetDetector(threshold=1e6).run(model, y, market_probs=mkt)
    win = EdgeOnsetDetector(threshold=1e6, window=50).run(model, y, market_probs=mkt)
    assert np.all(win <= full + 1e-9)


def test_horizon_sets_threshold_and_guarantee_text():
    d = EdgeOnsetDetector(horizon=1000, alpha=0.05)
    assert d.threshold == pytest.approx(20000)
    assert "1000 events" in d.summary()["guarantee"]
    with pytest.raises(ValueError):
        EdgeOnsetDetector()
    with pytest.raises(ValueError):
        EdgeOnsetDetector(horizon=10, threshold=5.0)


def test_no_change_rarely_alarms_and_statistic_tracks_time():
    # Under the null, E[M_t] = t exactly (Shiryaev-Roberts). Check the mean and the false-alarm bound n / c.
    rng = np.random.default_rng(0)
    n, reps, c = 200, 400, 4000.0
    q = rng.dirichlet([4, 3, 3], size=n)
    p = rng.dirichlet([4, 3, 3], size=n)
    finals, alarms = [], 0
    for r in range(reps):
        rr = np.random.default_rng(r)
        y = np.array([rr.choice(3, p=qi) for qi in q])
        d = EdgeOnsetDetector(threshold=c)
        path = d.run(p, y, market_probs=q)
        finals.append(math.exp(path[-1]))
        alarms += d.alarmed
    assert np.mean(finals) < 2.0 * n  # mean n; heavy right tail, so a loose check
    assert alarms / reps <= n / c + 0.03


def test_detects_a_late_edge_and_estimates_onset():
    model, y, mkt, n = _world(3, change_at=760, n_seasons=4)
    d = EdgeOnsetDetector(horizon=n)
    d.run(model, y, market_probs=mkt)
    assert d.alarmed and d.alarm_at > 760
    assert abs(d.onset - 760) < 400


def test_composite_null_with_odds():
    model, y, mkt, n = _world(4, change_at=300, n_seasons=2)
    odds = 1 / np.minimum(mkt * 1.05, 0.995)
    fam = NullFamily.union(NullFamily.point(), NullFamily.power(n=5))
    path = EdgeOnsetDetector(threshold=1e5, null=fam, window=400).run(model, y, odds=odds)
    point = EdgeOnsetDetector(threshold=1e5, null=NullFamily.point(), window=400).run(model, y, odds=odds)
    assert len(path) == len(y) and np.isfinite(path).all()
    # same bettor, and the family contains the point member, so its best fit is never worse: evidence no larger
    assert np.all(path <= point + 1e-9)
    assert path[-1] < point[-1]


def test_cannot_mix_feeding_modes():
    model, y, mkt, _ = _world(5, n_seasons=1)
    d = EdgeOnsetDetector(threshold=100.0)
    d.update(model[0], y[0], market_probs=mkt[0])
    d.run(model[1:5], y[1:5], market_probs=mkt[1:5])  # falls back to the general path
    assert d.t == 5
    e = EdgeOnsetDetector(threshold=100.0)
    e.run(model[:5], y[:5], market_probs=mkt[:5])
    with pytest.raises(ValueError):
        e.update(model[5], y[5], market_probs=mkt[5])


def test_cli_detect(tmp_path, capsys):
    from ladder_holdout.cli import main

    model, y, mkt, n = _world(6, change_at=300, n_seasons=4)
    path = tmp_path / "f.csv"
    with open(path, "w") as f:
        f.write("outcome,model_h,model_d,model_a,market_h,market_d,market_a\n")
        for i in range(len(y)):
            f.write(",".join([str(int(y[i]))] + [f"{v:.6f}" for v in model[i]] + [f"{v:.6f}" for v in mkt[i]]) + "\n")
    assert main(["detect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "P(false alarm within" in out and "ALARM at event" in out


def test_composite_null_false_alarms_stay_below_bound():
    # The bookmaker's fair price is the truth and its odds carry a 5% margin with a longshot bias that the power
    # family recovers exactly; a model with no extra information must alarm with probability <= n / c.
    from ladder_holdout.simulate import market_odds

    n, c, reps, alarms = 150, 1500.0, 120, 0
    fam = NullFamily.power(n=9)
    for r in range(reps):
        lg = simulate_league(6, 5, seed=100 + r)
        t = lg.true_probs[:n]
        odds, _ = market_odds(t, noise_sd=0.0, margin=0.05, longshot_theta=1.1, seed=r)
        y = draw_outcomes(t, seed=500 + r)
        model = noisy_forecast(t, 0.1, seed=900 + r)
        d = EdgeOnsetDetector(threshold=c, null=fam, window=60)
        d.run(model, y, odds=odds)
        alarms += d.alarmed
    assert alarms / reps <= n / c + 0.05


def test_empty_run_is_a_no_op():
    d = EdgeOnsetDetector(threshold=100.0)
    assert len(d.run(np.zeros((0, 3)), np.zeros(0, dtype=int), market_probs=np.zeros((0, 3)))) == 0


def test_batch_detector_is_the_sum_of_restarted_batch_eprocesses():
    """Brute force: M_k = sum over restart batches j of min over members of the batch e-process from j to k."""
    from ladder_holdout.detect import BatchEdgeOnsetDetector
    from ladder_holdout.eprocess import BatchMarketEProcess
    from ladder_holdout.simulate import market_odds

    lg = simulate_league(6, 1, seed=21)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.2, seed=22)
    y = draw_outcomes(lg.true_probs, seed=23)
    model = noisy_forecast(lg.true_probs, 0.05, seed=24)
    rounds = lg.round_index
    fam = NullFamily.power(0.9, 1.2, 7)
    d = BatchEdgeOnsetDetector(threshold=1e9, null=fam)
    path = d.run(model, y, rounds, odds=odds)
    starts = np.flatnonzero(np.r_[True, rounds[1:] != rounds[:-1]])
    ends = np.r_[starts[1:], len(y)]
    for k in range(len(starts)):
        terms = []
        for j in range(k + 1):
            sl = slice(starts[j], ends[k])
            per = []
            for m in range(len(fam.params)):
                one = NullFamily(fam.method, (fam.params[m],))
                e = BatchMarketEProcess(null=one)
                e.run(model[sl], y[sl], rounds[sl], odds=odds[sl])
                per.append(e.log_e)
            terms.append(min(per))
        assert path[ends[k] - 1] == pytest.approx(np.logaddexp.reduce(terms), abs=1e-9)
    assert np.all(path[starts[1]:ends[1] - 1] == path[ends[0] - 1])  # held inside a batch


def test_detect_against_every_book_and_by_batch():
    from ladder_holdout.detect import detect
    from ladder_holdout.eprocess import devig
    from ladder_holdout.simulate import market_odds

    lg = simulate_league(20, 4, seed=31)
    truth = lg.true_probs
    sharp, _ = market_odds(truth, noise_sd=0.03, margin=0.02, seed=32)
    soft, _ = market_odds(truth, noise_sd=0.3, margin=0.06, seed=33)
    y = draw_outcomes(truth, seed=34)
    copy = devig(sharp, "multiplicative")
    alone = detect(copy, y, odds=soft)
    both = detect(copy, y, odds={"sharp": sharp, "soft": soft})
    assert alone["alarmed"] and not both["alarmed"]
    assert both["hardest_book"] == "sharp" and both["books"] == ["sharp", "soft"]
    a = detect(copy, y, odds=sharp)["path"]
    b = alone["path"]
    assert np.allclose(both["path"], np.minimum(a, b))
    by_day = detect(truth, y, odds=soft, batches=lg.round_index)
    assert by_day["batches"] == len(np.unique(lg.round_index)) and by_day["alarmed"]
    assert "batches" in by_day["guarantee"]
    assert by_day["threshold"] == pytest.approx(by_day["batches"] / 0.05)
    with pytest.raises(ValueError):
        detect(copy, y, odds={})


def test_cli_detect_with_books_and_batches(tmp_path, capsys):
    from ladder_holdout.cli import main
    from ladder_holdout.simulate import market_odds

    lg = simulate_league(20, 2, seed=41)
    truth = lg.true_probs
    sharp, _ = market_odds(truth, noise_sd=0.05, seed=42)
    soft, _ = market_odds(truth, noise_sd=0.3, seed=43)
    y = draw_outcomes(truth, seed=44)
    lines = ["batch,outcome,model_h,model_d,model_a," + ",".join(f"odds_{b}_{k}" for b in ("pin", "soft") for k in "hda")]
    for i in range(len(y)):
        lines.append(f"{lg.round_index[i]},{y[i]}," + ",".join(f"{v:.6f}" for v in [*truth[i], *sharp[i], *soft[i]]))
    path = tmp_path / "d.csv"
    path.write_text("\n".join(lines) + "\n")
    assert main(["detect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "batches (settled a batch at a time)" in out and "against each of 2 bookmakers" in out
