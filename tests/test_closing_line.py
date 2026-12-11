"""Closing line value as an anytime-valid test: does the market move towards the model?"""

import itertools
import math

import numpy as np
import pytest

from ladder_holdout.eprocess import ClosingLineEProcess, devig
from ladder_holdout.referee import referee


def test_moves_point_towards_the_model_and_respect_the_worst_case():
    p = np.array([[0.6, 0.2, 0.2]])
    qo = np.array([[0.5, 0.25, 0.25]])
    towards = np.array([[0.55, 0.225, 0.225]])
    x = ClosingLineEProcess.moves(p, qo, towards)
    assert x[0] > 0
    assert ClosingLineEProcess.moves(p, qo, qo)[0] == 0
    _, worst = ClosingLineEProcess.moves(p, qo, qo, worst=True)
    rng = np.random.default_rng(0)
    for qc in rng.dirichlet([1, 1, 1], size=500):
        assert ClosingLineEProcess.moves(p, qo, qc[None])[0] >= worst[0] - 1e-12
    for vertex in np.eye(3):
        assert ClosingLineEProcess.moves(p, qo, vertex[None])[0] >= worst[0] - 1e-12


def test_exact_mean_one_under_a_martingale_price():
    rng = np.random.default_rng(1)
    qo = rng.dirichlet([3, 2, 3], size=3)
    p = rng.dirichlet([2, 2, 2], size=3)
    # each closing price goes to one of the simplex's corners with probability equal to the opening price:
    # the most extreme martingale move there is
    total = 0.0
    for ks in itertools.product(range(3), repeat=3):
        qc = np.eye(3)[list(ks)]
        pr = float(np.prod([qo[i, ks[i]] for i in range(3)]))
        e = ClosingLineEProcess()
        e.run(p, qo, np.clip(qc, 1e-12, None) / np.clip(qc, 1e-12, None).sum(axis=1, keepdims=True))
        total += pr * math.exp(e.log_e)
    assert total == pytest.approx(1.0, abs=1e-6)
    total = 0.0
    for k in range(3):  # all three moves together, one batch
        qc = np.tile(np.eye(3)[k], (3, 1))
        q0 = np.tile(qo[0], (3, 1))
        e = ClosingLineEProcess()
        e.run(p, q0, np.clip(qc, 1e-12, None) / np.clip(qc, 1e-12, None).sum(axis=1, keepdims=True), batches=[0, 0, 0])
        total += q0[0, k] * math.exp(e.log_e)
    assert total == pytest.approx(1.0, abs=1e-6)


def test_referee_closing_line_answer():
    rng = np.random.default_rng(2)
    n = 400
    truth = rng.dirichlet([5, 3, 4], size=n)
    y = np.array([rng.choice(3, p=r) for r in truth])
    lo = np.log(truth) + rng.normal(0, 0.25, truth.shape)
    qo = np.exp(lo) / np.exp(lo).sum(axis=1, keepdims=True)
    lc = 0.5 * np.log(truth) + 0.5 * np.log(qo)
    qc = np.exp(lc) / np.exp(lc).sum(axis=1, keepdims=True)
    r = referee(truth, y, odds=1 / (qo * 1.05), closing=1 / (qc * 1.05))
    cl = r["closing_line"]
    assert cl["rejected_at_alpha"] and cl["mean_move_towards_model"] > 0
    assert "closing line: YES" in r["verdict"]
    r2 = referee(truth, y, market_probs=qo, closing=qc)
    assert r2["closing_line"]["max_log_e"] == pytest.approx(cl["max_log_e"], rel=1e-6)
    with pytest.raises(ValueError, match="one bookmaker"):
        referee(truth, y, odds={"a": 1 / (qo * 1.05), "b": 1 / (qo * 1.04)}, closing=1 / (qc * 1.05))
    assert np.allclose(devig(1 / (qc * 1.05)), qc)


def test_cli_reads_closing_columns(tmp_path, capsys):
    from ladder_holdout.cli import main

    rng = np.random.default_rng(3)
    n = 200
    truth = rng.dirichlet([5, 3, 4], size=n)
    y = np.array([rng.choice(3, p=r) for r in truth])
    lines = ["outcome,model_h,model_d,model_a,odds_h,odds_d,odds_a,close_h,close_d,close_a"]
    for i in range(n):
        o = 1 / (truth[i] * 1.05)
        lines.append(f"{y[i]}," + ",".join(f"{v:.6f}" for v in [*truth[i], *o, *o]))
    path = tmp_path / "c.csv"
    path.write_text("\n".join(lines) + "\n")
    assert main(["referee", str(path)]) == 0
    assert "closing line: not shown" in capsys.readouterr().out
    assert main(["report", str(path), "--out", str(tmp_path / "c.html")]) == 0
    assert "Does the price move its way before kick-off?" in (tmp_path / "c.html").read_text()
    for cmd in ("edgemap", "detect"):
        assert main([cmd, str(path)]) == 0
