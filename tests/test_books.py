"""Several bookmakers at once: the model has to beat every one, and profit is tested at the best price."""

import numpy as np
import pytest

from ladder_holdout.edgemap import edge_map
from ladder_holdout.referee import referee


def _world(n=900, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.dirichlet([5, 3, 4], size=n)
    y = np.array([rng.choice(3, p=r) for r in truth])

    def book(noise, margin):
        q = np.exp(np.log(truth) + rng.normal(0, noise, truth.shape))
        q /= q.sum(axis=1, keepdims=True)
        return 1.0 / (q * margin)

    return truth, y, book(0.05, 1.03), book(0.3, 1.07)


def test_copying_the_sharp_book_beats_the_soft_one_but_not_the_market():
    truth, y, sharp, soft = _world()
    copy = 1.0 / sharp
    copy /= copy.sum(axis=1, keepdims=True)
    alone = referee(copy, y, odds=soft)
    both = referee(copy, y, odds={"sharp": sharp, "soft": soft})
    assert alone["information"]["rejected_at_alpha"]
    assert not both["information"]["rejected_at_alpha"]
    assert both["information"]["hardest_book"] == "sharp"
    assert both["information"]["max_log_e"] <= min(both["information"]["books"].values()) + 1e-12
    one = referee(copy, y, odds={"sharp": sharp})
    plain = referee(copy, y, odds=sharp)
    assert one["information"]["max_log_e"] == pytest.approx(plain["information"]["max_log_e"])


def test_evidence_is_the_running_minimum_over_books():
    truth, y, sharp, soft = _world(seed=1)
    r = referee(truth, y, odds={"a": sharp, "b": soft}, paths=True)
    a = referee(truth, y, odds=sharp, paths=True)["paths"]["information"]
    b = referee(truth, y, odds=soft, paths=True)["paths"]["information"]
    assert np.allclose(r["paths"]["information"], np.minimum(a, b))
    assert "against each of 2 bookmakers" in r["verdict"]
    assert r["accuracy"]["vs_every_devig"]["members"] == 2 * 41


def test_profit_uses_the_best_price_and_flags_arbitrage():
    truth, y, sharp, soft = _world(seed=2)
    r = referee(truth, y, odds={"a": sharp, "b": soft})
    best = np.maximum(sharp, soft)
    assert r["profit"]["line_shopping"]
    assert r["profit"]["arbitrage_events"] == int(((1 / best).sum(axis=1) < 1).sum())
    if r["profit"]["arbitrage_events"]:
        assert "guaranteed a profit" in r["verdict"]
    with pytest.raises(ValueError, match="odds for b"):
        referee(truth, y, odds={"a": sharp, "b": soft[:10]})


def test_edge_map_takes_the_smallest_e_value_per_segment():
    truth, y, sharp, soft = _world(seed=3)
    copy = 1.0 / sharp
    copy /= copy.sum(axis=1, keepdims=True)
    m = edge_map(copy, y, odds={"sharp": sharp, "soft": soft})
    assert m["books"] == 2
    assert not any(r["certified"] for r in m["rows"])
    assert any(r["certified"] for r in edge_map(copy, y, odds=soft)["rows"])


def test_cli_reads_one_column_set_per_bookmaker(tmp_path, capsys):
    from ladder_holdout.cli import main

    truth, y, sharp, soft = _world(n=300, seed=4)
    lines = ["outcome,model_h,model_d,model_a,odds_pin_h,odds_pin_d,odds_pin_a,odds_b365_h,odds_b365_d,odds_b365_a"]
    for i in range(len(y)):
        lines.append(f"{y[i]}," + ",".join(f"{v:.6f}" for v in [*truth[i], *sharp[i], *soft[i]]))
    path = tmp_path / "books.csv"
    path.write_text("\n".join(lines) + "\n")
    assert main(["referee", str(path)]) == 0
    assert "against each of 2 bookmakers" in capsys.readouterr().out
    assert main(["report", str(path), "--out", str(tmp_path / "r.html")]) == 0
    assert "for each of 2 bookmakers (pin, b365)" in (tmp_path / "r.html").read_text()
    for cmd in ("edgemap", "detect"):
        assert main([cmd, str(path)]) == 0


def test_report_from_python_with_several_books_and_no_source_file():
    """The page fingerprints the inputs itself when no file is given, also for odds by bookmaker."""
    from ladder_holdout.report import html_report

    rng = np.random.default_rng(3)
    q = rng.dirichlet(np.ones(3) * 3, 200)
    p = rng.dirichlet(np.ones(3) * 3, 200)
    y = np.array([rng.choice(3, p=x) for x in q])
    page = html_report(p, y, odds={"a": 1 / (q * 1.05), "b": 1 / (q * 1.06)})
    assert "SHA-256" in page and "for each of 2 bookmakers" in page


def test_leaderboard_certifies_against_every_book():
    """On the board too, copying the sharp book is certified against the soft book alone, never against both."""
    from ladder_holdout.eprocess import NullFamily
    from ladder_holdout.multiple import Leaderboard

    truth, y, sharp, soft = _world(n=900, seed=5)
    copy = 1.0 / sharp
    copy /= copy.sum(axis=1, keepdims=True)
    boards = {}
    for kind in ("soft", "both"):
        b = Leaderboard(null=NullFamily.power())
        b.submit("copy")
        b.submit("truth")
        for i in range(len(y)):
            mkt = soft[i] if kind == "soft" else {"sharp": sharp[i], "soft": soft[i]}
            b.event(int(y[i]), {"copy": copy[i], "truth": truth[i]}, odds=mkt)
        boards[kind] = {r["model"]: r for r in b.table()}
    assert boards["soft"]["copy"]["certified"]
    assert not boards["both"]["copy"]["certified"]
    assert boards["both"]["copy"]["hardest_book"] == "sharp"
    assert boards["soft"]["truth"]["certified"]
    assert boards["both"]["truth"]["max_e"] <= boards["soft"]["truth"]["max_e"] + 1e-9
    assert "hardest_book" not in boards["soft"]["copy"]
    single = referee(copy, y, odds={"sharp": sharp, "soft": soft}, paths=True)["paths"]["information"]
    assert boards["both"]["copy"]["max_e"] == pytest.approx(np.exp(np.max(np.concatenate([[0.0], single]))))
    with pytest.raises(ValueError, match="same bookmakers"):
        b.event(0, {"copy": copy[0]}, odds={"sharp": sharp[0]})


def test_cli_leaderboard_with_several_books(tmp_path, capsys):
    from ladder_holdout.cli import main

    truth, y, sharp, soft = _world(n=600, seed=6)
    copy = 1.0 / sharp
    copy /= copy.sum(axis=1, keepdims=True)
    head = ["outcome"] + [f"m.{m}.{k}" for m in ("copy", "truth") for k in "hda"]
    head += [f"odds_{b}_{k}" for b in ("pin", "soft") for k in "hda"]
    lines = [",".join(head)]
    for i in range(len(y)):
        lines.append(f"{y[i]}," + ",".join(f"{v:.6f}" for v in [*copy[i], *truth[i], *sharp[i], *soft[i]]))
    path = tmp_path / "lb.csv"
    path.write_text("\n".join(lines) + "\n")
    assert main(["leaderboard", str(path), "--null", "power"]) == 0
    out = capsys.readouterr().out
    assert "2 bookmakers" in out
    copy_line = next(line for line in out.splitlines() if line.strip().startswith("copy"))
    assert "CERTIFIED" not in copy_line
