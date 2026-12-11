import math

import numpy as np
import pytest

from ladder_holdout.eprocess import NullFamily
from ladder_holdout.multiple import Leaderboard, OnlineEFDR, default_gamma, e_bh, uniform_gamma
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league


def test_e_bh_known_case():
    # m = 4, alpha = 0.1: bars are 40, 20, 13.3, 10 for k = 1..4
    e = np.array([50.0, 1.0, 15.0, 0.5])
    # sorted 50, 15, 1, 0.5: 50 >= 40 but 15 < 20, 1 < 13.3, 0.5 < 10, so only the top one
    assert e_bh(e, 0.1).tolist() == [True, False, False, False]


def test_e_bh_step_up():
    e = np.array([50.0, 25.0, 0.1])
    assert e_bh(e, 0.1).tolist() == [True, True, False]  # k=2: 25 >= 3/(0.1*2) = 15
    assert e_bh(np.ones(5), 0.05).sum() == 0
    assert e_bh(np.full(5, 1e9), 0.05).all()
    with pytest.raises(ValueError):
        e_bh(np.array([-1.0]))


def test_default_gamma_sums_below_one():
    j = np.arange(1, 10**6 + 1)
    s = sum(default_gamma(int(k)) for k in j[:2000]) + float(np.sum(
        0.0790 * np.log(j[2000:]) / (j[2000:] * np.exp(np.sqrt(np.log(j[2000:]))))))
    assert s < 1.0
    assert uniform_gamma(4)(4) == 0.25 and uniform_gamma(4)(5) == 0.0


def test_online_bar_drops_with_other_certifications_and_is_final():
    f = OnlineEFDR(alpha=0.1, gamma=uniform_gamma(4))
    for _ in range(4):
        f.add()
    assert f.bar(0) == pytest.approx(40.0)
    assert f.update([45.0, 25.0, 1.0, 1.0]) == [0, 1]  # 0 passes 40; then D = 1 gives 1, 2 a bar of 20
    assert f.update([0.1, 0.1, 14.0, 1.0]) == [2]  # D = 2: bar 13.3; earlier certifications stay
    assert f.rejected[:3] == [True, True, True]
    assert f.bar(3) == pytest.approx(10.0)


def _fdr_sim(dependent: bool, reps: int = 2000, m: int = 40, m1: int = 8, alpha: float = 0.1, seed: int = 0):
    """Gaussian likelihood-ratio e-values (mu = 3). Nulls: X ~ N(0, 1); alternatives: X ~ N(3, 1)."""
    rng = np.random.default_rng(seed)
    fdp_b, fdp_o, pw = [], [], []
    mu = 3.0
    for _ in range(reps):
        if dependent:
            z0 = rng.normal()
            x = np.concatenate([np.full(m - m1, z0), mu + rng.normal(size=m1)])  # all nulls identical
        else:
            x = np.concatenate([rng.normal(size=m - m1), mu + rng.normal(size=m1)])
        e = np.exp(mu * x - mu * mu / 2)
        null = np.arange(m) < m - m1
        r = e_bh(e, alpha)
        fdp_b.append((r & null).sum() / max(r.sum(), 1))
        f = OnlineEFDR(alpha, gamma=uniform_gamma(m))
        for _ in range(m):
            f.add()
        f.update(e)
        ro = np.array(f.rejected)
        fdp_o.append((ro & null).sum() / max(ro.sum(), 1))
        pw.append((ro & ~null).sum() / m1)
    return float(np.mean(fdp_b)), float(np.mean(fdp_o)), float(np.mean(pw))


@pytest.mark.parametrize("dependent", [False, True])
def test_fdr_controlled_under_any_dependence(dependent):
    fb, fo, pw = _fdr_sim(dependent)
    assert fb <= 0.1 + 0.02 and fo <= 0.1 + 0.02
    assert pw > 0.2  # and it does find things


def test_leaderboard_certifies_informed_model_only_after_submission():
    lg = simulate_league(20, 4, seed=3)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.15, seed=4)
    y = draw_outcomes(lg.true_probs, seed=5)
    sharp = noisy_forecast(lg.true_probs, 0.03, seed=6)
    board = Leaderboard(alpha=0.05, null=NullFamily.power(0.85, 1.25, 41))
    board.submit("sharp")
    certified = []
    for i in range(len(y)):
        if i == 200:
            board.submit("copycat")  # the market's own de-vigged price: never informative
        fc = {"sharp": sharp[i]}
        if i >= 200:
            fc["copycat"] = (1 / odds[i]) / (1 / odds[i]).sum()  # a member of the null family: e <= 1 always
        certified += board.event(int(y[i]), fc, odds=odds[i])
    tab = {r["model"]: r for r in board.table()}
    assert "sharp" in certified and tab["sharp"]["certified"]
    assert not tab["copycat"]["certified"]
    assert tab["copycat"]["events_scored"] == len(y) - 200
    with pytest.raises(ValueError):
        board.event(0, {"ghost": sharp[0]}, odds=odds[0])
    with pytest.raises(ValueError):
        board.submit("sharp")
    assert math.isfinite(tab["copycat"]["bar_now"])


def test_cli_leaderboard(tmp_path, capsys):
    import sys
    from pathlib import Path

    from ladder_holdout.cli import main, run_leaderboard

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import make_leaderboard_csv

    path = make_leaderboard_csv.main(tmp_path / "lb.csv")
    r = run_leaderboard(str(path), null="power", max_models=12)
    certified = {row["model"] for row in r["table"] if row["certified"]}
    assert certified and certified <= {"sharp_a", "sharp_b"}  # no no-information idea is certified
    rows = {row["model"]: row for row in r["table"]}
    assert rows["sharp_b"]["submitted_at"] > 0 and rows["sharp_b"]["events_scored"] == 2280 - 400
    out = tmp_path / "lb.json"
    assert main(["leaderboard", str(path), "--null", "power", "--max-models", "12", "--json", str(out)]) == 0
    assert "CERTIFIED" in capsys.readouterr().out and out.exists()


def test_adjusters_are_e_values_for_a_martingale_maximum():
    from ladder_holdout.multiple import adjust_max, lond_adjust

    rng = np.random.default_rng(7)
    # likelihood-ratio martingale N(0.2, 1) vs N(0, 1) under the null N(0, 1), 300 steps, its running maximum
    x = rng.normal(size=(20000, 300))
    logm = np.cumsum(0.2 * x - 0.02, axis=1)
    mx = np.exp(np.maximum(logm.max(axis=1), 0.0))
    assert adjust_max(mx).mean() <= 1.0
    for share in (1.0, 0.1):
        assert lond_adjust(mx, share, 0.5).mean() <= 1.0  # alpha 0.5 so the levels are low enough to be hit often
    # bars b_d = 2 / (d + 1); level d is crossed at 10 b_d, so the deepest level (smallest bar) is crossed first
    v = lond_adjust(np.array([1.0, 2.0, 20.0, 1e9]), 1.0, 0.5, levels=10)
    full = sum(2.0 / (d + 1) for d in range(10))
    assert v[0] == 0 and v[1] == pytest.approx(0.2) and v[2] == pytest.approx(full) and v[3] == pytest.approx(full)


def test_board_scope_is_more_permissive_than_model_scope():
    lg = simulate_league(20, 3, seed=8)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.15, seed=9)
    y = draw_outcomes(lg.true_probs, seed=10)
    sharp = noisy_forecast(lg.true_probs, 0.03, seed=11)
    out = {}
    for scope in ("model", "board"):
        b = Leaderboard(alpha=0.05, null=NullFamily.power(0.85, 1.25, 41), gamma=uniform_gamma(5), scope=scope)
        b.submit("sharp")
        at = None
        for i in range(len(y)):
            if b.event(int(y[i]), {"sharp": sharp[i]}, odds=odds[i]):
                at = i
        out[scope] = at
    assert out["board"] is not None and (out["model"] is None or out["model"] >= out["board"])
    with pytest.raises(ValueError):
        Leaderboard(scope="everything")


def test_leaderboard_bad_forecast_leaves_board_unchanged():
    from ladder_holdout.multiple import Leaderboard

    lb = Leaderboard()
    lb.submit("a")
    lb.submit("b")
    with pytest.raises(ValueError):
        lb.event(0, {"a": [0.5, 0.3, 0.2], "b": [0.5, 0.5]}, market_probs=[0.4, 0.3, 0.3])
    assert lb.t == 0 and all(pr.t == 0 for pr in lb.procs)


def test_leaderboard_settles_by_matchday():
    """With batch= the board scores each model with BatchMarketEProcess, one factor per matchday."""
    from ladder_holdout.eprocess import BatchMarketEProcess

    lg = simulate_league(20, 2, seed=11)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.3, seed=12)
    y = draw_outcomes(lg.true_probs, seed=13)
    q = (1 / odds) / (1 / odds).sum(axis=1, keepdims=True)
    sharp = noisy_forecast(lg.true_probs, 0.03, seed=14)
    rounds = lg.round_index
    board = Leaderboard(null=NullFamily.point(), scope="board")
    board.submit("sharp")
    new = []
    for i in range(len(y)):
        if i == 95:
            board.submit("late")  # joins halfway through matchday 10: scored on its events only
        fc = {"sharp": sharp[i]} | ({"late": q[i]} if i >= 95 else {})
        new += board.event(int(y[i]), fc, market_probs=q[i], batch=int(rounds[i]))
        assert board.t <= i + 1
    new += board.flush()
    assert board.flush() == [] and board.t == len(y)
    ref = BatchMarketEProcess(null=NullFamily.point())
    ref.run(sharp, y, rounds, market_probs=q)
    tab = {r["model"]: r for r in board.table()}
    assert math.log(tab["sharp"]["max_e"]) == pytest.approx(ref.max_log_e)
    assert tab["late"]["events_scored"] == len(y) - 95 and tab["late"]["max_e"] == pytest.approx(1.0)
    assert "sharp" in new
    with pytest.raises(ValueError, match="every event or with none"):
        board.event(0, {"sharp": sharp[0]}, market_probs=q[0])
    with pytest.raises(ValueError, match="came back"):
        board.event(0, {"sharp": sharp[0]}, market_probs=q[0], batch=int(rounds[0]))
    with pytest.raises(ValueError, match="max_changes"):
        Leaderboard(max_changes=1).event(0, {}, market_probs=q[0], batch=1)
    per_event = Leaderboard(null=NullFamily.point())
    per_event.event(0, {}, market_probs=q[0])
    with pytest.raises(ValueError, match="every event or with none"):
        per_event.event(0, {}, market_probs=q[0], batch=1)


def test_cli_leaderboard_reads_batch_column(tmp_path, capsys):
    from ladder_holdout.cli import main

    lg = simulate_league(20, 2, seed=15)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.3, seed=16)
    y = draw_outcomes(lg.true_probs, seed=17)
    sharp = noisy_forecast(lg.true_probs, 0.03, seed=18)
    lines = ["batch,outcome,m.sharp.h,m.sharp.d,m.sharp.a,odds_h,odds_d,odds_a"]
    for i in range(len(y)):
        lines.append(f"{lg.round_index[i]},{y[i]}," + ",".join(f"{v:.6f}" for v in [*sharp[i], *odds[i]]))
    path = tmp_path / "lb.csv"
    path.write_text("\n".join(lines) + "\n")
    assert main(["leaderboard", str(path), "--null", "power"]) == 0
    assert "settled by matchday" in capsys.readouterr().out
