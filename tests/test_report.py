import re
import xml.etree.ElementTree as ET

import numpy as np

from ladder_holdout.report import html_report
from ladder_holdout.simulate import draw_outcomes, market_odds, noisy_forecast, simulate_league


def _data(seed=1, seasons=1):
    lg = simulate_league(20, seasons, seed=seed)
    odds, _ = market_odds(lg.true_probs, seed=seed + 1)
    return noisy_forecast(lg.true_probs, 0.04, seed=seed + 2), draw_outcomes(lg.true_probs, seed=seed + 3), odds


def test_report_is_self_contained_html_with_a_valid_chart():
    p, y, odds = _data()
    page = html_report(p, y, odds=odds, title="T <&> test", null="power")
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert "T &lt;&amp;&gt; test" in page  # the title is escaped
    assert "http://" not in page.replace('http://www.w3.org', '') and "https://" not in page  # no external assets
    svg = re.search(r'<svg id="lh-svg".*?</svg>', page, re.S).group(0)
    ET.fromstring(svg)  # well-formed
    assert svg.count("<polyline") == 2  # information and profit
    for q in ("know something the market does not", "make money", "more accurate", "Where is the edge", "start late"):
        assert q in page


def test_report_with_market_probs_has_no_profit_line():
    p, y, odds = _data(seed=5)
    q = 1 / odds
    q = q / q.sum(1, keepdims=True)
    page = html_report(p, y, market_probs=q, null="point")
    svg = re.search(r'<svg id="lh-svg".*?</svg>', page, re.S).group(0)
    assert svg.count("<polyline") == 1 and "make money" not in page


def test_report_cli(tmp_path, capsys):
    from ladder_holdout.cli import main

    p, y, odds = _data(seed=9)
    f = tmp_path / "f.csv"
    rows = ["outcome,model_h,model_d,model_a,odds_h,odds_d,odds_a"]
    rows += [",".join([str(int(y[i]))] + [f"{v:.6f}" for v in p[i]] + [f"{v:.4f}" for v in odds[i]]) for i in range(len(y))]
    f.write_text("\n".join(rows) + "\n")
    out = tmp_path / "r.html"
    assert main(["report", str(f), "--out", str(out), "--null", "point"]) == 0
    page = out.read_text()
    assert "f.csv: model vs market" in page
    import hashlib

    assert hashlib.sha256(f.read_bytes()).hexdigest() in page
    assert np.isfinite(len(page))


def test_report_reliability_table_matches_the_data():
    p, y, odds = _data(seed=7)
    page = html_report(p, y, odds=odds, labels=["home", "draw", "away"])
    assert "What it said, and what happened" in page and "calibration: max e" in page
    row = re.search(r"<td>all forecasts for draw</td><td class=n>([\d,]+)</td><td class=n>([\d.]+)%</td>"
                    r"<td class=n>([\d.]+)%</td>", page)
    pn = p / p.sum(axis=1, keepdims=True)
    assert int(row.group(1).replace(",", "")) == len(y)
    assert abs(float(row.group(2)) - 100 * pn[:, 1].mean()) < 0.051
    assert abs(float(row.group(3)) - 100 * (y == 1).mean()) < 0.051
