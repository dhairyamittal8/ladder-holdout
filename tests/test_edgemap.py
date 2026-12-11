import numpy as np
import pytest

from ladder_holdout.edgemap import default_segments, edge_map
from ladder_holdout.multiple import e_bh
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league


def _world(edge: bool, seasons: int = 12, seed: int = 41):
    """Market noisy only where the true favourite is strong; the model sees the truth there and copies elsewhere."""
    lg = simulate_league(20, seasons, seed=seed)
    t = lg.true_probs
    strong = t.max(1) >= 0.6
    fair = np.where(strong[:, None], noisy_forecast(t, 0.2, seed=seed + 1), t) if edge else t
    pi = fair ** (1 / 1.1)
    odds = 1 / np.minimum(pi / pi.sum(1, keepdims=True) * 1.05, 0.995)
    y = draw_outcomes(t, seed=seed + 2)
    model = np.where(strong[:, None], noisy_forecast(t, 0.03, seed=seed + 3), fair) if edge else noisy_forecast(t, 0.1, seed=seed + 3)
    return model, y, odds


def test_edge_is_located_where_it_is():
    model, y, odds = _world(edge=True)
    r = edge_map(model, y, odds=odds, periods=[i // 380 for i in range(len(y))])
    rows = {row["segment"]: row for row in r["rows"]}
    assert rows["all"]["certified"]
    assert rows["market favourite >= 0.60"]["certified"]
    assert not rows["market favourite < 0.45"]["certified"]
    assert not rows["disagreement < 0.03"]["certified"]
    assert rows["period 0"]["events"] == 380 and r["segments"] == len(rows)


def test_no_edge_no_certified_segment():
    model, y, odds = _world(edge=False, seasons=6, seed=5)
    r = edge_map(model, y, odds=odds)
    assert not any(row["certified"] for row in r["rows"])


def test_segments_use_prematch_information_only_and_small_ones_are_skipped():
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]] * 20)
    q = np.array([[0.45, 0.3, 0.25], [0.25, 0.3, 0.45]] * 20)
    seg = default_segments(p, q)
    assert seg["model leans home"].sum() == 20 and seg["model leans away"].sum() == 20
    r = edge_map(p, np.zeros(40, dtype=int), market_probs=q, min_events=30)
    small = [row for row in r["rows"] if row["events"] and not row["tested"]]
    assert small and all(row["e_value"] == 1.0 for row in small)
    with pytest.raises(ValueError):
        edge_map(p, np.zeros(40, dtype=int), market_probs=q, segments={"bad": np.ones(3, bool)})


def test_weighted_e_bh():
    e = np.array([30.0, 1.0, 1.0, 1.0])
    assert not e_bh(e, 0.05).any()  # 30 < 4 / 0.05 = 80
    assert not e_bh(e, 0.05, weights=[2, 2 / 3, 2 / 3, 2 / 3]).any()  # weight 2: 60, still < 80
    assert not e_bh(e, 0.05, weights=[1, 1, 1, 1]).any()
    assert e_bh(e, 0.05, weights=[3, 1 / 3, 1 / 3, 1 / 3]).tolist() == [True, False, False, False]  # 90 >= 80
    with pytest.raises(ValueError):
        e_bh(e, 0.05, weights=[1, 1])


def test_cli_edgemap(tmp_path, capsys):
    import sys
    from pathlib import Path

    from ladder_holdout.cli import main

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import make_demo_csv

    path = make_demo_csv.main(tmp_path / "demo.csv")
    assert main(["edgemap", str(path), "--json", str(tmp_path / "m.json")]) == 0
    out = capsys.readouterr().out
    assert "segments" in out and "period season1" in out


def test_edge_map_input_checks_and_zero_all_weight():
    import numpy as np
    import pytest

    from ladder_holdout.edgemap import edge_map
    from ladder_holdout.eprocess import NullFamily

    rng = np.random.default_rng(0)
    q = rng.dirichlet([3, 3, 3], size=200)
    y = np.array([rng.choice(3, p=qi) for qi in q])
    with pytest.raises(ValueError):
        edge_map(q, y, market_probs=q, null=NullFamily.robust())
    bad = y.copy()
    bad[0] = -1
    with pytest.raises(ValueError):
        edge_map(q, bad, market_probs=q)
    r = edge_map(q, y, market_probs=q, all_weight=0.0)
    assert not any(row["certified"] for row in r["rows"] if row["segment"] == "all")
