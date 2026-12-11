"""Matchday (batch) mode: every test stays valid however the results inside a batch depend on each other."""

import itertools
import math

import numpy as np
import pytest

from ladder_holdout.edgemap import edge_map
from ladder_holdout.eprocess import (
    CALIBRATION_SHIFTS,
    BatchMarketEProcess,
    CalibrationEProcess,
    KellyWealthEProcess,
    MarketEProcess,
    NullFamily,
    batch_bounds,
    devig,
)
from ladder_holdout.referee import referee


def _joint_laws(q):
    """Two joint laws with the same marginals q (m events, K outcomes): independent, and fully dependent
    (every event's outcome read off one shared uniform draw, the strongest common shock)."""
    m, K = q.shape
    indep = {ys: float(np.prod([q[i, ys[i]] for i in range(m)])) for ys in itertools.product(range(K), repeat=m)}
    cut = np.cumsum(q, axis=1)
    pts = np.unique(np.concatenate(([0.0, 1.0], cut.ravel())))
    dep: dict = {}
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= 0:
            continue
        u = (a + b) / 2
        ys = tuple(int(np.searchsorted(cut[i, :-1], u, side="right")) for i in range(m))
        dep[ys] = dep.get(ys, 0.0) + (b - a)
    return indep, dep


def test_batch_bounds():
    assert batch_bounds(["a", "a", "b", "c", "c"]).tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="consecutive"):
        batch_bounds(["a", "b", "a"])


def test_batch_information_test_is_exact_under_any_dependence():
    rng = np.random.default_rng(0)
    q = rng.dirichlet([4, 3, 4], size=3)
    p = 0.5 * q + 0.5 * rng.dirichlet([2, 2, 2], size=3)  # a model that disagrees with the market
    for law in _joint_laws(q):
        total = 0.0
        for ys, pr in law.items():
            e = BatchMarketEProcess()
            e.run(p, np.array(ys), [1, 1, 1], market_probs=q)
            total += pr * math.exp(e.log_e)
        assert total == pytest.approx(1.0, abs=1e-9)


def test_per_event_test_breaks_under_a_common_shock_but_batch_test_does_not():
    rng = np.random.default_rng(3)
    q = np.tile(rng.dirichlet([4, 3, 4]), (4, 1))
    p = q * np.array([1.15, 1.0, 0.9])  # leans home on every match, like a model with a home bias
    p /= p.sum(axis=1, keepdims=True)
    _, dep = _joint_laws(q)
    per, bat = 0.0, 0.0
    for ys, pr in dep.items():
        a = MarketEProcess()
        a.run(p, np.array(ys), market_probs=q)
        b = BatchMarketEProcess()
        b.run(p, np.array(ys), [0] * 4, market_probs=q)
        per += pr * math.exp(a.log_e)
        bat += pr * math.exp(b.log_e)
    assert per > 1.01  # not a test martingale once results move together
    assert bat == pytest.approx(1.0, abs=1e-9)


def test_batch_null_family_takes_the_smallest_member():
    rng = np.random.default_rng(1)
    o = 1.0 / (rng.dirichlet([3, 2, 3], size=40) * 1.06)
    q = devig(o, "multiplicative")
    y = np.array([rng.choice(3, p=r) for r in q])
    b = np.repeat(np.arange(10), 4)
    fam = BatchMarketEProcess(null=NullFamily.power())
    fam.run(q, y, b, odds=o)
    pt = BatchMarketEProcess(null=NullFamily.point())
    pt.run(q, y, b, odds=o)
    assert fam.log_e <= pt.log_e + 1e-12
    assert fam.summary()["batches"] == 10


def test_kelly_batch_mode_is_a_supermartingale_under_the_margin_null():
    rng = np.random.default_rng(2)
    fair = rng.dirichlet([4, 3, 4], size=3)
    o = 1.0 / (fair * 1.05)
    p = 0.6 * fair + 0.4 * rng.dirichlet([2, 2, 2], size=3)
    for law in _joint_laws(fair):
        total = 0.0
        for ys, pr in law.items():
            k = KellyWealthEProcess()
            k.run(p, np.array(ys), o, batches=[0, 0, 0])
            total += pr * math.exp(k.log_e)
        assert total <= 1.0 + 1e-9


def test_kelly_modes_cannot_be_mixed():
    p = np.full((3, 3), 1 / 3)
    o = np.full((3, 3), 2.8)
    k = KellyWealthEProcess()
    k.run(p, np.array([0, 1, 2]), o, batches=[0, 0, 1])
    with pytest.raises(ValueError, match="one way"):
        k.run(p, np.array([0, 1, 2]), o)


def test_calibration_batch_mode_is_exact_under_any_dependence():
    rng = np.random.default_rng(4)
    p = np.tile(rng.dirichlet([3, 3, 3]), (3, 1))
    for law in _joint_laws(p):
        total = 0.0
        for ys, pr in law.items():
            c = CalibrationEProcess(shifts=CALIBRATION_SHIFTS)
            c.run(p, np.array(ys), batches=[0, 0, 0])
            total += pr * math.exp(c.log_e)
        assert total == pytest.approx(1.0, abs=1e-9)
    c = CalibrationEProcess()
    c.run(p, np.array([0, 1, 2]), batches=[0, 0, 0])
    with pytest.raises(ValueError, match="one way"):
        c.run(p, np.array([0, 1, 2]))


def _record(n=600, seed=5, edge=True):
    rng = np.random.default_rng(seed)
    truth = rng.dirichlet([5, 3, 4], size=n)
    o = 1.0 / (truth * 1.05) if not edge else 1.0 / ((0.5 * truth + 0.5 / 3) * 1.05)
    y = np.array([rng.choice(3, p=r) for r in truth])
    return truth, y, o, np.repeat(np.arange(n // 10), 10)


def test_referee_with_batches():
    p, y, o, b = _record()
    r = referee(p, y, odds=o, batches=b, labels=["home", "draw", "away"])
    assert r["batches"] == 60
    assert r["information"]["batches"] == 60 and "any dependence" in r["information"]["note"]
    assert r["profit"]["batches"] == 60
    assert r["calibration"]["batches"] == 60
    assert "batch_note" in r["accuracy"]
    assert "settled by 60 batches" in r["verdict"]
    assert r["information"]["rejected_at_alpha"]  # a real edge still shows
    with pytest.raises(ValueError, match="consecutive"):
        referee(p, y, odds=o, batches=np.tile(np.arange(10), 60))


def test_edge_map_with_batches():
    p, y, o, b = _record()
    m = edge_map(p, y, odds=o, batches=b)
    assert m["batched"]
    assert any(r["certified"] for r in m["rows"])


def test_cli_uses_a_batch_column(tmp_path, capsys):
    from ladder_holdout.cli import main

    p, y, o, b = _record(n=200)
    path = tmp_path / "r.csv"
    lines = ["model_home,model_draw,model_away,odds_home,odds_draw,odds_away,outcome,batch"]
    for i in range(len(y)):
        lines.append(",".join(f"{v:.6f}" for v in [*p[i], *o[i]]) + f",{y[i]},md{b[i]}")
    path.write_text("\n".join(lines) + "\n")
    assert main(["referee", str(path)]) == 0
    out = capsys.readouterr().out
    assert "in 20 batches" in out and "settled by 20 batches" in out
    assert main(["report", str(path), "--out", str(tmp_path / "r.html")]) == 0
    assert "Settled in 20 batches" in (tmp_path / "r.html").read_text()
    assert main(["edgemap", str(path)]) == 0
    assert main(["detect", str(path)]) == 0
