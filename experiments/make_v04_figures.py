"""Draw the v0.4 README figures. Reads results/*.json and examples/naive_elo_bets.csv; the evidence-path figure
reruns one small simulation (seeded) and says so in its title. Invents nothing.

    python experiments/make_v04_figures.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ladder_holdout.eprocess import BettingCS, KellyWealthEProcess, MarketEProcess, NullFamily, bet_log_eprocess  # noqa: E402
from ladder_holdout.simulate import market_odds, noisy_forecast, simulate_league  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# validated categorical slots 1-3 (light surface); two sit below 3:1 contrast, so every series is labelled directly
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})
LOG20 = math.log(20)


def peeking() -> None:
    d = json.loads((RES / "peeking.json").read_text())
    fp, se = d["false_positive_rate"], d["se"]
    rows = [
        ("Peeking, model has no edge", None),
        ("Diebold-Mariano, looked at once", "s1_dm_fixed"),
        ("Diebold-Mariano, checked every 20 matches", "s1_dm_peek"),
        ("Market e-process, checked every match", "s1_eprocess"),
        ("Margin choice, model = bookmaker's own belief", None),
        ("Diebold-Mariano vs proportional de-vig", "s2_dm_fixed"),
        ("e-process, proportional de-vig only", "s2_e_point"),
        ("e-process, margin-robust null", "s2_e_robust"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    y, labels, ticks, bold = 0, [], [], []
    for name, key in rows:
        ticks.append(y)
        labels.append(name)
        bold.append(key is None)
        if key is not None:
            v = fp[key]
            ax.barh(y, v, height=0.62, color=BLUE)
            ax.errorbar(v, y, xerr=1.96 * se[key], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
            ax.text(v + 1.96 * se[key] + 0.012, y, f"{100 * v:.1f}%", va="center", fontsize=8.5, color=INK)
        y -= 1
    ax.axvline(d["alpha"], color=ORANGE, lw=1.2, ls="--")
    ax.text(d["alpha"] + 0.008, 0.35, "promised rate, 5%", color=INK2, fontsize=8, va="bottom")
    ax.set_yticks(ticks, labels)
    for lab, b in zip(ax.get_yticklabels(), bold):
        if b:
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(y + 0.5, 0.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(f"false alarms: share of {d['reps']:,} simulated leagues that claimed a non-existent edge")
    ax.grid(axis="y", visible=False)
    fig.suptitle("Two ways to find an edge that is not there (simulated, 4,560 matches per league)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "peeking.png", dpi=170)
    plt.close(fig)


def evidence_paths() -> None:
    lg = simulate_league(20, 12, seed=7)
    odds, _ = market_odds(lg.true_probs, noise_sd=0.12, margin=0.05, longshot_theta=1.1, seed=8)
    series = [("sharp model (noise 0.06): information", noisy_forecast(lg.true_probs, 0.06, seed=9), BLUE, "info"),
              ("same model: profit at the real odds", noisy_forecast(lg.true_probs, 0.06, seed=9), ORANGE, "kelly"),
              ("pure-noise model: information", noisy_forecast(lg.true_probs, 1.0, seed=10), AQUA, "info")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    n = len(lg.y)
    x = np.arange(1, n + 1)
    for name, p, col, kind in series:
        if kind == "info":
            path = np.asarray(MarketEProcess(null=NullFamily.power()).run(p, lg.y, odds=odds)) / math.log(10)
        else:
            path = np.asarray(KellyWealthEProcess().run(p, lg.y, odds)) / math.log(10)
        ax.plot(x, path, color=col, lw=1.4)
        ax.text(n * 1.01, path[-1], name, color=INK, fontsize=8, va="center")
    ax.axhline(LOG20 / math.log(10), color=INK2, lw=1, ls="--")
    ax.text(n * 1.01, LOG20 / math.log(10) - 0.75, "dashed: e = 20, the 5% bar,\nvalid whenever you stop", color=INK2, fontsize=8, va="center")
    ax.set_xlim(0, n * 1.42)
    ax.set_xticks(range(0, n + 1, 1000))
    ax.spines["bottom"].set_bounds(0, n)
    ax.set_xlabel("matches settled")
    ax.set_ylabel("evidence, log10 e-value")
    ax.set_title("Evidence accumulates match by match (simulated league, 5% margin, longshot bias)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "evidence_paths.png", dpi=170)
    plt.close(fig)


def real_bet_log() -> None:
    rows = list(csv.DictReader(open(ROOT / "examples" / "naive_elo_bets.csv", newline="")))
    odds = np.array([float(r["odds"]) for r in rows])
    won = np.array([float(r["won"]) for r in rows])
    q = np.array([float(r["close_prob"]) for r in rows])
    pnl = np.where(won == 1, odds - 1, -1.0)
    n = len(won)
    x = np.arange(1, n + 1)
    cs_roi = BettingCS(lo=-1, hi=float(odds.max() - 1))
    cs_ex = BettingCS(lo=-1, hi=1)
    roi_lo, roi_hi, ex_lo, ex_hi = [], [], [], []
    for a, b in zip(pnl, won - q):
        lo, hi = cs_roi.update(a)
        roi_lo.append(lo), roi_hi.append(hi)
        lo, hi = cs_ex.update(b)
        ex_lo.append(lo), ex_hi.append(hi)
    two = bet_log_eprocess(won, q, one_sided=False)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    ax = axes[0]
    ax.fill_between(x, roi_lo, roi_hi, color=BLUE, alpha=0.18, lw=0)
    ax.plot(x, np.cumsum(pnl) / x, color=BLUE, lw=1.4)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-0.6, 0.4)
    ax.set_title("ROI per bet, 95% anytime band", loc="left", fontsize=9.5)
    ax.text(n, roi_lo[-1] - 0.04, f"ends {100 * pnl.mean():.1f}%, band [{100 * roi_lo[-1]:.1f}%, {100 * roi_hi[-1]:.1f}%]",
            ha="right", va="top", fontsize=8)
    ax = axes[1]
    ax.fill_between(x, ex_lo, ex_hi, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(x, np.cumsum(won - q) / x, color=ORANGE, lw=1.4)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-0.15, 0.15)
    ax.set_title("Win rate minus closing price", loc="left", fontsize=9.5)
    ax.text(n, ex_lo[-1] - 0.01, f"ends {100 * (won - q).mean():+.1f} points", ha="right", va="top", fontsize=8)
    ax = axes[2]
    path = np.asarray(two["log_e_path"]) / math.log(10)
    ax.plot(x, path, color=AQUA, lw=1.4)
    ax.axhline(LOG20 / math.log(10), color=INK2, lw=1, ls="--")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.text(n * 0.02, LOG20 / math.log(10) + 0.05, "e = 20", color=INK2, fontsize=8)
    ax.set_ylim(-1.2, 1.6)
    ax.set_title("Evidence picks differ from the close, log10 e", loc="left", fontsize=9.5)
    ax.text(n, -1.1, f"peak e = {math.exp(two['max_log_e']):.1f}, short of 20", ha="right", fontsize=8)
    for a in axes:
        a.set_xlabel("bets, in match order")
    fig.suptitle(f"Real record: {n:,} bets from a free Elo model, holdout 2023-25 (football-data.co.uk closing odds)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "real_bet_log.png", dpi=170)
    plt.close(fig)


def power() -> None:
    p = RES / "power.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    rows = sorted(d["rows"], key=lambda r: -r["model_noise"])
    noise = [r["model_noise"] for r in rows]
    xs = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    series = [("information e-process (margin-robust)", [r["eprocess_power"] for r in rows], BLUE, "o"),
              ("profit e-process (Kelly, 5% margin)", [r["kelly_profit_test_power"] for r in rows], ORANGE, "s"),
              (f"Diebold-Mariano, model alone, n = {max(int(k) for k in rows[0]['dm_power'])}",
               [r["dm_power"][str(max(int(k) for k in r["dm_power"]))] for r in rows], AQUA, "^")]
    for name, vals, col, mk in series:
        ax.plot(xs, vals, color=col, marker=mk, ms=5, lw=1.4)
        ax.text(xs[-1] + 0.12, vals[-1], name, color=INK, fontsize=8, va="center")
    ax.set_xticks(xs, [f"{v:g}" for v in noise])
    ax.set_xlim(-0.2, len(rows) + 1.9)
    ax.set_ylim(-0.03, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("model noise (bookmaker noise is 0.12; smaller = sharper model)")
    ax.set_ylabel("share of leagues where the edge is proven")
    ax.set_title(f"Power within 4,560 matches ({d['reps']} simulated leagues per point)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "power.png", dpi=170)
    plt.close(fig)


def leaderboard() -> None:
    """One seeded run of experiments/online_fdr.py: 150 models' evidence and the board's moving bar."""
    sys.path.insert(0, str(ROOT / "experiments"))
    import online_fdr as of

    from ladder_holdout.multiple import OnlineEFDR, uniform_gamma

    paths, sub, edge, rounds = of.simulate(0)  # the first seed, not a chosen one
    lg10 = paths / math.log(10)
    board, added, bar, cert = OnlineEFDR(of.ALPHA, uniform_gamma(of.M)), 0, [], {}
    for t in range(rounds):
        while added < of.M and sub[added] <= t:
            board.add()
            added += 1
        if added:
            for j in board.update(np.exp(np.minimum(paths[:added, t], 700.0))):
                cert[j] = t
        d = sum(board.rejected)
        bar.append(math.log10(of.M / (of.ALPHA * (d + 1))))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = np.arange(rounds)
    for j in np.nonzero(~edge)[0]:
        ax.plot(x[sub[j]:], lg10[j, sub[j]:], color="#b8b8b8", lw=0.5, alpha=0.6)
    for j in np.nonzero(edge)[0]:
        ax.plot(x[sub[j]:], lg10[j, sub[j]:], color=BLUE, lw=0.9)
    for j, t in cert.items():
        ax.plot(t, lg10[j, t], "o", color=BLUE if edge[j] else ORANGE, ms=4.5, mec="white", mew=0.8, zorder=5)
    ax.step(x, bar, where="post", color=ORANGE, lw=1.8)
    ax.axhline(math.log10(20), color=INK2, lw=1, ls="--")
    ax.text(rounds * 1.01, bar[-1] + 0.15, "orange: the e-LOND bar, which\ndrops each time a model is certified",
            color=INK, fontsize=8, va="bottom")
    ax.text(rounds * 1.01, math.log10(20) - 0.15, "dashed: e = 20, each model\ntested on its own", color=INK2, fontsize=8,
            va="top")
    top = max(np.max(lg10), bar[0]) + 0.5
    ax.text(rounds * 1.01, -1.6, "blue: 22 models with a real edge\ngrey: 128 with none\ndots: certified", color=INK,
            fontsize=8, va="top")
    ax.set_ylim(-3, min(top, 12))
    ax.set_xlim(0, rounds * 1.36)
    ax.set_xticks(range(0, rounds + 1, 100))
    ax.spines["bottom"].set_bounds(0, rounds)
    ax.set_xlabel("round (10 matches per league)")
    ax.set_ylabel("evidence, log10 e-value")
    n_true = sum(edge[j] for j in cert)
    ax.set_title(f"A live leaderboard, one simulated run: {n_true} of 22 real edges certified, {len(cert) - n_true} false",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "leaderboard.png", dpi=170)
    plt.close(fig)


def edge_onset() -> None:
    """The first run of experiments/edge_onset.py's late-edge world: three alarms, each relative to its own level."""
    sys.path.insert(0, str(ROOT / "experiments"))
    import edge_onset as eo

    from ladder_holdout.detect import EdgeOnsetDetector
    from ladder_holdout.eprocess import MarketEProcess

    model, y, mkt, nu = eo.world(5000, True)  # the first seed of the late-edge world, not a chosen one
    n = len(y)
    day_one = (MarketEProcess().run(model, y, market_probs=mkt) - math.log(20)) / math.log(10)
    rolling = (eo.rolling_log_e(model, y, mkt, eo.WINDOW) - math.log(20)) / math.log(10)
    det = EdgeOnsetDetector(horizon=n)
    detector = (det.run(model, y, market_probs=mkt) - det.log_threshold) / math.log(10)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(n)
    ax.axvspan(nu, n, color="#f2f7fd", lw=0)
    ax.plot(x, day_one, color=INK2, lw=1.0)
    ax.plot(x, rolling, color=ORANGE, lw=1.0)
    ax.plot(x, detector, color=BLUE, lw=1.6)
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    for path, col in ((day_one, INK2), (rolling, ORANGE), (detector, BLUE)):
        hit = np.nonzero(path >= 0)[0]
        if len(hit):
            ax.plot(hit[0], 0, "o", color=col, ms=5, mec="white", mew=0.8, zorder=5)
    ax.text(nu + 20, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 0.5, "edge starts here", color=INK, fontsize=8,
            va="top")
    ax.text(n * 1.01, detector[-1], "change detector\n(false alarms <= 5%)", color=BLUE, fontsize=8, va="center")
    ax.text(n * 1.01, rolling[-1], "last two seasons only\n(no guarantee)", color=ORANGE, fontsize=8, va="center")
    ax.text(n * 1.01, day_one[-1], "e-process from day one", color=INK2, fontsize=8, va="center")
    ax.set_xlim(0, n * 1.25)
    ax.set_xticks(range(0, n + 1, 1000))
    ax.spines["bottom"].set_bounds(0, n)
    ax.set_xlabel("match")
    ax.set_ylabel("log10 of statistic / its alarm level")
    ax.set_title("An edge that starts halfway: each rule alarms when its line crosses 0 (one simulated run)",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "edge_onset.png", dpi=170)
    plt.close(fig)


def report_chart() -> None:
    """The evidence chart of `ladder-holdout report` on the demo CSV, rendered to PNG (needs the optional cairosvg)."""
    import re
    import subprocess

    try:
        import cairosvg
    except ImportError:
        print("report_chart: pip install cairosvg to render this figure; skipped")
        return
    from ladder_holdout.cli import _load_referee
    from ladder_holdout.report import html_report

    root = Path(__file__).resolve().parents[1]
    csv_path = root / "examples" / "out" / "demo_forecasts.csv"
    if not csv_path.exists():
        subprocess.run([sys.executable, str(root / "examples" / "make_demo_csv.py")], check=True)
    p, y, mk = _load_referee(str(csv_path))
    page = html_report(p, y, title="demo", **mk)
    svg = re.search(r'<svg id="lh-svg".*?</svg>', page, re.S).group(0)
    light = {"--border": "#e4e4e0", "--text-secondary": "#666666", "--text-primary": "#191919",
             "--series-1": "#257de0", "--series-2": "#f47230"}
    for k, v in light.items():
        svg = svg.replace(f"var({k})", v)
    svg = svg.replace('<svg id="lh-svg"', '<svg xmlns="http://www.w3.org/2000/svg" style="background:#fff;font-family:sans-serif"')
    svg = svg.replace('width="100%"', 'width="900" height="300"').replace("<text ", '<text fill="#666666" font-size="12" ')
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(FIG / "report_chart.png"), output_width=1350)
    print("wrote figures/report_chart.png")


def every_price() -> None:
    """Murphy diagram of an overconfident model against a noisy market: one seeded simulation, said in the title."""
    from ladder_holdout.dominance import murphy

    lg = simulate_league(n_seasons=12, seed=5)
    r = lg.true_probs
    q = noisy_forecast(r, 0.35, seed=7)
    lp = np.log(r) * 1.6
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    th = tuple(np.round(np.arange(0.05, 0.951, 0.01), 2))
    m = murphy(p, lg.y, market_probs=q, thetas=th, names=["home win", "draw", "away win"])
    curve = 100 * np.asarray(m["curve"])
    bands = m["bands"]
    nb = len(bands) - 1
    good, bad = "#008a17", "#d0451b"
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    for i, ax in enumerate(axes):
        spans = []  # adjacent certified bands with the same answer are shaded and labelled once
        for j in range(nb):
            row = m["rows"][i * nb + j]
            tag = "better" if row["better"] else "worse" if row["worse"] else None
            if tag and spans and spans[-1][0] == tag and spans[-1][2] == bands[j]:
                spans[-1][2] = bands[j + 1]
            elif tag:
                spans.append([tag, bands[j], bands[j + 1]])
        for tag, a, b in spans:
            ax.axvspan(a, b, color=good if tag == "better" else bad, alpha=0.10, lw=0)
            ax.text(0.5 * (a + b), 0.97, tag, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.plot(th, curve[i], color=BLUE, lw=2)
        ax.set_title(m["names"][i], fontsize=9.5, loc="left")
        ax.set_xlim(0.05, 0.95)
        ticks = [0.1, 0.25, 0.5, 0.75, 0.9]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}\n({1 / t:.3g})" for t in ticks])
        ax.set_xlabel("price (decimal odds)")
    axes[0].set_ylabel("model bettor's extra profit\nper 100 matches")
    axes[0].set_ylim(curve.min() * 1.1, curve.max() * 1.35)  # headroom so the band labels clear the curve
    fig.suptitle("Following an overconfident model: better at middling odds, worse at the extremes"
                 " (one simulated league, 4,560 matches)", fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "every_price.png", dpi=160)
    plt.close(fig)


def per_match() -> None:
    """Runs 0-19 of experiments/per_match_null.py's per-match worlds: evidence paths of three nulls."""
    sys.path.insert(0, str(ROOT / "experiments"))
    import per_match_null as pm

    from ladder_holdout.numeraire import HullEProcess

    runs = 20
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        lg = simulate_league(20, pm.SEASONS, seed=seed)
        n = len(lg.y)
        fair = noisy_forecast(lg.true_probs, 0.12, seed=seed + 1)
        odds = pm.quote(fair, rng.uniform(0.95, 1.25, n))
        y0 = pm.draw_outcomes(fair, seed=seed + 2)
        model = noisy_forecast(lg.true_probs, 0.06, seed=seed + 5)
        y1 = pm.draw_outcomes(lg.true_probs, seed=seed + 4)
        x = np.arange(n)
        for ax, p, y, rival, rcol in ((axes[0], fair, y0, 0, ORANGE), (axes[1], model, y1, 10, INK2)):
            ep = MarketEProcess(null=NullFamily.power(), max_changes=rival)
            ax.plot(x, ep.run(p, y, odds=odds) / math.log(10), color=rcol, lw=0.6, alpha=0.55)
            ax.plot(x, HullEProcess(null=NullFamily.power()).run(p, y, odds=odds) / math.log(10), color=BLUE, lw=0.6,
                    alpha=0.7)
    for ax in axes:
        ax.axhline(LOG20 / math.log(10), color=INK, lw=0.8, ls="--")
        ax.set_xlabel("match")
        ax.set_xlim(0, n)
    axes[0].set_ylim(-1.5, 6)
    axes[0].set_ylabel("log10 e-value")
    axes[0].set_title("No information, bookmaker re-shades every match", loc="left", fontsize=9)
    axes[1].set_title("Real model against the same bookmaker", loc="left", fontsize=9)
    axes[0].text(n * 0.02, 5.4, "one theta for the whole record:\nfalse alarm in 39% of 200 leagues", color=ORANGE,
                 fontsize=7.5, va="top")
    axes[0].text(n * 0.02, -1.0, "per-match hull: 0%", color=BLUE, fontsize=7.5)
    axes[1].text(n * 0.02, 5.4, "per-match hull: proven in 95%", color=BLUE, fontsize=7.5, va="top")
    axes[1].text(n * 0.55, -1.0, "10 switches allowed: 25.5%", color=INK2, fontsize=7.5)
    axes[0].text(n * 0.98, LOG20 / math.log(10) + 0.12, "e = 20", color=INK, fontsize=7.5, ha="right")
    fig.suptitle(f"Evidence paths, {runs} simulated leagues of 4,560 matches each", fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "per_match.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["per_match"]:
        per_match()
        sys.exit(0)
    if sys.argv[1:] == ["every_price"]:
        every_price()
        sys.exit(0)
    per_match()
    every_price()
    report_chart()
    edge_onset()
    leaderboard()
    peeking()
    evidence_paths()
    real_bet_log()
    power()
    print("wrote", sorted(p.name for p in FIG.iterdir()))
