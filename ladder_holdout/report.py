"""One self-contained HTML page that answers "does this model beat the market?" for a non-statistician.

    from ladder_holdout.report import html_report
    page = html_report(model, outcomes, odds=odds, title="Elo v3 vs closing odds")

or `ladder-holdout report forecasts.csv --out report.html`. The page has no external assets: the evidence chart is
inline SVG with a small script for the hover readout, it follows the reader's light or dark setting, and every number
on it is also in a table. It runs the referee (information, profit, accuracy), the edge map and the late-edge detector
on the same data, so the reader sees the four questions answered separately, where any edge lives, and whether one
appeared part-way through.
"""

from __future__ import annotations

import hashlib
import html
import json
import math

import numpy as np

from .detect import EdgeOnsetDetector
from .dominance import _merged
from .edgemap import edge_map
from .eprocess import NullFamily
from .referee import _p, referee

_FAMILIES = {"point": NullFamily.point, "power": NullFamily.power, "shin": NullFamily.shin, "robust": NullFamily.robust}

_CSS = """
.lh{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--border:#e4e4e0;--text-primary:#191919;
--text-secondary:#666666;--series-1:#257de0;--series-2:#f47230;--good:#008a17;--muted:#8a8a86;
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary);background:var(--surface-1);
max-width:960px;margin:0 auto;padding:32px 24px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .lh{color-scheme:dark;--surface-1:#191919;
--surface-2:#222221;--border:#333331;--text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;
--series-2:#e76624;--good:#0aac23;--muted:#77776f}}
:root[data-theme="dark"] .lh{color-scheme:dark;--surface-1:#191919;--surface-2:#222221;--border:#333331;
--text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;--series-2:#e76624;--good:#0aac23;--muted:#77776f}
.lh h1{font-size:24px;margin:0 0 4px}.lh h2{font-size:17px;margin:32px 0 8px}
.lh .sub{color:var(--text-secondary);margin:0 0 24px}
.lh .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
.lh .card{background:var(--surface-2);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.lh .card .q{color:var(--text-secondary);font-size:13px}.lh .card .a{font-size:20px;font-weight:600;margin:2px 0 6px}
.lh .card .a .mark{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;vertical-align:1px}
.lh .yes{background:var(--good)}.lh .no{background:var(--muted)}.lh .warn{background:var(--series-2)}
.lh .card .d{color:var(--text-secondary);font-size:13px}
.lh table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.lh th,.lh td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--border)}
.lh th{color:var(--text-secondary);font-weight:500}.lh td.n{text-align:right}
.lh .chart{position:relative}.lh svg text{fill:var(--text-secondary);font-size:12px}
.lh .tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);
border-radius:6px;padding:6px 8px;font-size:12px;display:none;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,.12)}
.lh .legend{display:flex;gap:16px;font-size:13px;color:var(--text-secondary);margin:4px 0}
.lh .legend i{display:inline-block;width:14px;height:2px;margin-right:6px;vertical-align:4px}
.lh .foot{color:var(--text-secondary);font-size:12px;margin-top:32px}
.lh code{font-size:12px}
.lh .tag{color:var(--text-secondary);font-size:12px;white-space:nowrap}
.lh .tag .mark{display:inline-block;width:8px;height:8px;border-radius:50%;margin:0 4px 0 6px;vertical-align:0}
"""

_JS = """
(function(){var d=JSON.parse(document.getElementById('lh-data').textContent);var svg=document.getElementById('lh-svg');
var tip=document.getElementById('lh-tip');var cross=document.getElementById('lh-cross');if(!svg)return;
svg.addEventListener('mousemove',function(ev){var r=svg.getBoundingClientRect();var x=(ev.clientX-r.left)*d.w/r.width;
if(x<d.x0||x>d.x1){tip.style.display='none';cross.setAttribute('visibility','hidden');return;}
var i=Math.round((x-d.x0)/(d.x1-d.x0)*(d.n-1));i=Math.max(0,Math.min(d.n-1,i));var px=d.x0+(d.x1-d.x0)*i/(d.n-1);
cross.setAttribute('x1',px);cross.setAttribute('x2',px);cross.setAttribute('visibility','visible');
var h='<b>after event '+d.t[i]+'</b>';d.s.forEach(function(s){var v=s.v[i];
h+='<br>'+s.name+': e = '+(v>=4?Math.pow(10,v).toExponential(1):Math.pow(10,v).toPrecision(3));});
tip.innerHTML=h;tip.style.display='block';var left=(px/d.w)*r.width+12;if(left>r.width-170)left-=190;
tip.style.left=left+'px';tip.style.top='8px';});
svg.addEventListener('mouseleave',function(){tip.style.display='none';cross.setAttribute('visibility','hidden');});})();
"""


def _fmt_e(log_e: float) -> str:
    if log_e > 700:
        return "> 1e300"
    e = math.exp(log_e)
    return f"{e:.3g}" if e < 1e4 else f"{e:.2e}"


def _evidence_svg(series: list[tuple[str, str, np.ndarray]], alpha: float, n: int, max_points: int = 600) -> tuple[str, dict]:
    w, h, x0, x1, ytop, ybot = 900, 300, 56, 820, 16, 262
    idx = np.unique(np.linspace(0, n - 1, min(n, max_points)).round().astype(int))
    vals = [np.asarray(v, float)[idx] / math.log(10) for _, _, v in series]
    thr = math.log10(1 / alpha)
    lo = math.floor(min(-1.0, *(v.min() for v in vals)))
    hi = math.ceil(max(thr + 0.5, *(v.max() for v in vals)))
    lo = max(lo, -6)

    def sy(v):
        return ytop + (hi - np.clip(v, lo, hi)) / (hi - lo) * (ybot - ytop)

    def sx(i):
        return x0 + (x1 - x0) * i / max(len(idx) - 1, 1)

    parts = [f'<svg id="lh-svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Evidence against the market over time">']
    step = max(1, (hi - lo) // 6)
    for g in range(lo, hi + 1, step):
        y = sy(g)
        label = f"{10 ** g:g}" if -3 <= g <= 4 else f"1e{g}"
        parts.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--border)" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{label}</text>')
    yt = sy(thr)
    parts.append(f'<line x1="{x0}" x2="{x1}" y1="{yt:.1f}" y2="{yt:.1f}" stroke="var(--text-secondary)" stroke-width="1" '
                 f'stroke-dasharray="4 4"/>')
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        i = int(round(frac * (len(idx) - 1)))
        parts.append(f'<text x="{sx(i):.1f}" y="{ybot + 18}" text-anchor="middle">{idx[i] + 1}</text>')
    parts.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{h - 2}" text-anchor="middle">events, in time order</text>')
    parts.append(f'<text x="14" y="{(ytop + ybot) / 2:.0f}" transform="rotate(-90 14 {(ytop + ybot) / 2:.0f})" '
                 f'text-anchor="middle">e-value (log scale)</text>')
    ends = []
    for (name, var, _), v in zip(series, vals):
        pts = " ".join(f"{sx(i):.1f},{sy(val):.1f}" for i, val in enumerate(v))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="var({var})" stroke-width="2" stroke-linejoin="round"/>')
        ends.append([sy(v[-1]), name, var])
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 15)
    for y, name, _ in ends:
        parts.append(f'<text x="{x1 + 8}" y="{y + 4:.1f}" style="fill:var(--text-primary)">{html.escape(name)}</text>')
    parts.append(f'<line id="lh-cross" x1="0" x2="0" y1="{ytop}" y2="{ybot}" stroke="var(--text-secondary)" '
                 f'stroke-width="1" visibility="hidden"/>')
    parts.append("</svg>")
    data = {"w": w, "x0": x0, "x1": x1, "n": int(len(idx)), "t": [int(i) + 1 for i in idx],
            "s": [{"name": name, "v": [round(float(x), 4) for x in v]} for (name, _, _), v in zip(series, vals)]}
    return "".join(parts), data


def _card(question: str, yes: bool, answer_yes: str, answer_no: str, detail: str, yes_cls: str = "yes") -> str:
    cls, ans = (yes_cls, answer_yes) if yes else ("no", answer_no)
    return (f'<div class="card"><div class="q">{html.escape(question)}</div><div class="a"><span class="mark {cls}"></span>'
            f'{html.escape(ans)}</div><div class="d">{detail}</div></div>')


def html_report(model, outcomes, odds=None, market_probs=None, *, title: str = "Model vs market", alpha: float = 0.05,
                null: str = "robust", max_changes: int = 0, periods=None, source_bytes: bytes | None = None,
                labels=None, batches=None, closing=None) -> str:
    """Run the referee, edge map and late-edge detector and return one HTML page (a string).

    `labels` names the outcomes (e.g. ["home", "draw", "away"]) where the page mentions one.
    `batches` (one label per event, e.g. the matchday) makes the referee and the edge map settle a batch at a time,
    valid however results inside a batch depend on each other; the late-edge detector still reads event by event.
    """
    from . import __version__

    if null not in _FAMILIES:
        raise ValueError(f"unknown null {null!r}; choose one of {sorted(_FAMILIES)}")
    p = np.asarray(model, float)
    y = np.asarray(outcomes, int)
    if isinstance(odds, dict):
        mk = {"odds": {str(b): np.asarray(v, float) for b, v in odds.items()}}
    else:
        mk = {"odds": np.asarray(odds, float)} if odds is not None else {"market_probs": np.asarray(market_probs, float)}
    first = mk
    if isinstance(mk.get("odds"), dict):
        first = {"odds": next(iter(mk["odds"].values()))}  # the late-edge detector uses the first bookmaker
    r = referee(p, y, alpha=alpha, null=null, max_changes=max_changes, periods=periods, paths=True,
                labels=labels, batches=batches, closing=closing, **mk)
    fam = _FAMILIES[null]() if odds is not None else NullFamily.point()
    em = edge_map(p, y, alpha=alpha, null=fam, periods=periods, batches=batches, **mk)
    det = EdgeOnsetDetector(alpha=alpha, horizon=len(y), null=fam, window=2000 if len(fam.params) > 1 else None)
    det.run(p, y, **first)
    ds = det.summary()
    n = len(y)

    info, prof, acc = r["information"], r["profit"], r["accuracy"]
    lo, hi = acc["gain_cs_log_loss"]
    alo, ahi = acc["gain_asymptotic_cs_log_loss"]
    every = acc.get("vs_every_devig")
    acc_yes = lo > 0 and (every is None or every["lower_exact"] > 0)
    acc_asym = ((not acc_yes) and alo > 0 and acc.get("gain_asymptotic_cs_trusted", True)
                and (every is None or (every["lower_asymptotic"] > 0 and every.get("asymptotic_trusted", True))))
    null_txt = {"point": "the market's proportional fair price", "power": "every power de-vig of the odds",
                "shin": "every Shin de-vig of the odds", "robust": "every power and Shin de-vig of the odds"}[null]
    if odds is None:
        null_txt = "the market's price"
    books = info.get("books")
    if books:
        null_txt += (f" for each of {len(books)} bookmakers ({', '.join(html.escape(b) for b in books)}), so it has to beat"
                     f" all of them; the hardest was {html.escape(info['hardest_book'])}")
    cards = [
        _card("Does the model know something the market does not?", info["rejected_at_alpha"], "Yes, shown", "Not shown",
              f"Evidence peaked at e = {_fmt_e(info['max_log_e'])} (anytime p = {_p(info['anytime_p'])}) against {null_txt}"
              + (f", allowing {max_changes} changes" if max_changes else "") + "."),
    ]
    if prof is not None:
        cards.append(_card("Could it make money at these odds, margin included?", prof["rejected_at_alpha"], "Yes, shown",
                           "Not shown", f"Best evidence e = {_fmt_e(prof['max_log_e'])} (anytime p = {_p(prof['anytime_p'])}) "
                           + ("for a Kelly bettor taking the best price across the bookmakers."
                              + (f" On {prof['arbitrage_events']} events those best prices together guaranteed a profit,"
                                 " so this answer can come from those alone." if prof["arbitrage_events"] else "")
                              if prof.get("line_shopping") else "for a Kelly bettor at the quoted prices.")))
    acc_detail = (f"Average log-loss gain {acc['gain_log_loss']:+.4f} per event. {100 * (1 - alpha):.0f}% interval, valid at "
                  f"every moment: [{lo:+.4f}, {hi:+.4f}]; large-sample: [{alo:+.4f}, {ahi:+.4f}]"
                  + ("" if acc.get("gain_asymptotic_cs_trusted", True) else
                     " (not trusted yet: the gains are too lopsided or too few for the large-sample formula)")
                  + ".")
    if every is not None:
        acc_detail += f" Against all {every['members']} margin removals the exact lower bound is {every['lower_exact']:+.4f}."
    cards.append(_card("Is it more accurate than the market?", acc_yes or acc_asym,
                       "Yes" if acc_yes else "Yes, large-sample only", "Not shown", html.escape(acc_detail)))

    cal = r["calibration"]
    flag = cal.get("outcome_flag")
    cal_detail = (f"Evidence that the model's own probabilities are off peaked at e = {_fmt_e(cal['max_log_e'])} "
                  f"(anytime p = {_p(cal['anytime_p'])}).")
    if flag is None or abs(cal["beta_posterior_mean"] - 1) >= 0.05:
        cal_detail += (f" The record supports raising them to the power {cal['beta_posterior_mean']:.2f} and"
                       f" renormalising (below 1 flattens them).")
    if flag is not None:
        name = flag.get("label", f"outcome {flag['outcome']}")
        cal_detail += (f" The model gave {name} {100 * flag['model_mean']:.1f}% on average, and {name} happened"
                       f" {100 * flag['observed']:.1f}% of the time, so it {flag['direction'][:-1]}s that outcome.")
    cards.append(_card("Is it honest about its own confidence?", cal["rejected_at_alpha"],
                       cal["verdict"].capitalize(), "No evidence it is off", html.escape(cal_detail), yes_cls="warn"))
    cl = r.get("closing_line")
    if cl is not None:
        cards.append(_card("Does the price move its way before kick-off?", cl["rejected_at_alpha"], "Yes, shown", "Not shown",
                           html.escape(f"Evidence peaked at e = {_fmt_e(cl['max_log_e'])} (anytime p = {_p(cl['anytime_p'])})"
                                       f" against a market whose fair price is a martingale until the close."
                                       f" {100 * cl['share_moving_towards_model']:.0f}% of prices moved the model's way, and"
                                       f" the fair price of its top pick moved {100 * cl['mean_clv_top_pick']:+.2f}% on"
                                       " average. This needs no results.")))

    ep = r.get("every_price")
    ep_html = ""
    if ep is not None:
        allr = ep["rows"][-1]
        good, bad = _merged(ep["rows"][:-1], "better"), _merged(ep["rows"][:-1], "worse")
        ep_detail = (f"Two bettors back an outcome whenever its probability is above the price: one using the model,"
                     f" one using the market. Pooled over every price and outcome, the model's bettor made"
                     f" {100 * allr['gain']:+.2f} per 100 matches more (a winning bet pays 1)."
                     + (f" Shown better on {', '.join(good)}." if good else "")
                     + (f" Shown worse on {', '.join(bad)}." if bad else (" Shown worse nowhere." if good else "")))
        cards.append(_card("Should a bettor follow it, at every price?", allr["better"],
                           "Yes, pooled over prices" if not bad else "Yes overall, not at every price",
                           "No, the market is better" if allr["worse"] else "Not shown", html.escape(ep_detail),
                           yes_cls="yes" if not bad else "warn"))
        names = ep["names"]
        bands = ep["bands"]
        head = "".join(f'<th style="text-align:right">odds {1 / hi:.2f} to {1 / lo:.2f}</th>'
                       for lo, hi in zip(bands[:-1], bands[1:]))
        body_rows = []
        nb = len(bands) - 1
        for i, name in enumerate(names):
            cells = []
            for j in range(nb):
                x = ep["rows"][i * nb + j]
                if not x["disagree"]:
                    cells.append('<td class=n style="color:var(--text-secondary)">-</td>')
                    continue
                tag = (' <span class="tag"><span class="mark yes"></span>better</span>' if x["better"] else
                       ' <span class="tag"><span class="mark warn"></span>worse</span>' if x["worse"] else "")
                cells.append(f"<td class=n>{100 * x['gain']:+.2f}{tag}</td>")
            body_rows.append(f"<tr><td>{html.escape(str(name))}</td>{''.join(cells)}</tr>")
        ep_html = f"""<h2>At which odds does following it pay?</h2>
<p class="sub">At each price, one bettor backs an outcome when the model gives it more than the price, another when the
market does. Each cell is how much more the model's bettor made per 100 matches (a winning bet pays 1; a dash means
the two never disagreed there). Better and worse are certified with false-discovery control at {alpha:g} in both
directions, against every margin removal; a cell is certified when following the model was better (or worse) on
at least some of its matches beyond what luck explains, and its average points the same way.</p>
<table><thead><tr><th>outcome</th>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"""

    series = [("information", "--series-1", np.asarray(r["paths"]["information"]))]
    if r["paths"]["profit"] is not None:
        series.append(("profit", "--series-2", np.asarray(r["paths"]["profit"])))
    svg, data = _evidence_svg(series, alpha, n)
    legend = "".join(f'<span><i style="background:var({v})"></i>{nm}</span>' for nm, v, _ in series)
    legend += (f'<span><i style="background:none;border-top:1px dashed var(--text-secondary);height:0"></i>'
               f'bar for a yes: e = {1 / alpha:g}</span>')

    rows = []
    for row in em["rows"]:
        if not row["tested"]:
            continue
        cert = "certified" if row["certified"] else ""
        gain = f"{row.get('log_loss_gain', float('nan')):+.4f}"
        rows.append(f"<tr><td>{html.escape(str(row['segment']))}</td><td class=n>{row['events']}</td><td class=n>{gain}</td>"
                    f"<td class=n>{row['e_value']:.3g}</td><td>{cert}</td></tr>")
    if ds["alarmed"]:
        det_txt = (f"An edge appeared part-way through: the detector raised its alarm after event {ds['alarm_at']} and "
                   f"estimates it began around event {ds['onset_estimate']}.")
    else:
        det_txt = "No late-starting edge was detected."
    det_txt += f" Guarantee: {html.escape(ds['guarantee'])}."
    if books:
        det_txt += f" The detector uses the first bookmaker's prices ({html.escape(next(iter(books)))})."
    if batches is not None:
        det_txt += (" The detector reads one event at a time, so unlike the tests above it assumes the results inside"
                    " a batch do not move together.")

    # reliability, descriptive: every (event, outcome) forecast pooled into fixed probability bands
    pn = p / p.sum(axis=1, keepdims=True)
    pf, hit = pn.ravel(), (y[:, None] == np.arange(p.shape[1])[None]).ravel()
    edges = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-9])
    band = np.searchsorted(edges, pf, side="right") - 1
    rel_rows = []
    for b in range(len(edges) - 1):
        m = band == b
        if m.sum() < 20:
            continue
        rel_rows.append(f"<tr><td>{100 * edges[b]:.0f} to {min(100, 100 * edges[b + 1]):.0f}%</td><td class=n>{int(m.sum()):,}</td>"
                        f"<td class=n>{100 * pf[m].mean():.1f}%</td><td class=n>{100 * hit[m].mean():.1f}%</td></tr>")
    if labels is not None:
        for k, name in enumerate(labels):
            rel_rows.append(f"<tr><td>all forecasts for {html.escape(str(name))}</td><td class=n>{n:,}</td>"
                            f"<td class=n>{100 * pn[:, k].mean():.1f}%</td><td class=n>{100 * (y == k).mean():.1f}%</td></tr>")

    fp = hashlib.sha256(source_bytes if source_bytes is not None else json.dumps(
        {"p": p.round(10).tolist(), "y": y.tolist(),
         **{k: ({b: np.asarray(o).round(10).tolist() for b, o in v.items()} if isinstance(v, dict)
                else np.asarray(v).round(10).tolist()) for k, v in mk.items()}}).encode()
    ).hexdigest()
    tested = [x for x in em["rows"] if x["tested"]]
    cert_n = sum(x["certified"] for x in tested)
    body = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{_CSS}</style></head><body style="margin:0"><div class="lh">
<h1>{html.escape(title)}</h1>
<p class="sub">{n:,} events. Each answer below stays valid however often the record was checked and whenever it was
stopped: the chance of a false "yes" is at most {alpha:g}.</p>
<div class="cards">{''.join(cards)}</div>
<h2>Evidence over time</h2>
<div class="legend">{legend}</div>
<div class="chart">{svg}<div class="tip" id="lh-tip"></div></div>
<p class="sub">An e-value is what a fair bet against the market would have turned 1 into. Under "no edge" it stays below
{1 / alpha:g} with probability at least {1 - alpha:g}, at every moment at once.</p>
<h2>Where is the edge?</h2>
<p class="sub">Slices fixed from pre-match information only. {cert_n} of {len(tested)} certified with false-discovery control
at {alpha:g} (half the budget on the whole record).</p>
<table><thead><tr><th>slice</th><th style="text-align:right">events</th><th style="text-align:right">log-loss gain</th>
<th style="text-align:right">e-value</th><th></th></tr></thead><tbody>{''.join(rows)}</tbody></table>
{ep_html}
<h2>Did an edge start late?</h2><p>{det_txt}</p>
<h2>What it said, and what happened</h2>
<p class="sub">Every forecast the model made, grouped by the probability it gave. A calibrated model's two percentages
match up to noise. This table only describes; the test is the card above.</p>
<table><thead><tr><th>model said</th><th style="text-align:right">forecasts</th><th style="text-align:right">on average</th>
<th style="text-align:right">happened</th></tr></thead><tbody>{''.join(rel_rows)}</tbody></table>
<h2>All numbers</h2>
<table><tbody>
<tr><td>information: final e, max e, anytime p</td><td class=n>{_fmt_e(info['log_e'])}, {_fmt_e(info['max_log_e'])}, {_p(info['anytime_p'])}</td></tr>
{f"<tr><td>information: weight on the model inside the best bettor</td><td class=n>{info['lambda_posterior_mean']:.2f}</td></tr>" if "lambda_posterior_mean" in info else ""}
{f"<tr><td>profit: final e, max e, anytime p</td><td class=n>{_fmt_e(prof['log_e'])}, {_fmt_e(prof['max_log_e'])}, {_p(prof['anytime_p'])}</td></tr>" if prof else ""}
<tr><td>calibration: max e, anytime p, tempering the record supports</td><td class=n>{_fmt_e(cal['max_log_e'])}, {_p(cal['anytime_p'])}, {cal['beta_posterior_mean']:.2f}</td></tr>
<tr><td>mean log loss: model, market</td><td class=n>{acc['mean_log_loss_model']:.4f}, {acc['mean_log_loss_market']:.4f}</td></tr>
<tr><td>Diebold-Mariano p (fixed-sample, for comparison only)</td><td class=n>{acc['dm_p_two_sided']:.3g}</td></tr>
<tr><td>late-edge detector: alarm at, onset estimate</td><td class=n>{ds['alarm_at'] or '-'}, {ds['onset_estimate'] or '-'}</td></tr>
</tbody></table>
<p class="foot">ladder-holdout {__version__}. Null family: {html.escape(null)}{f", up to {max_changes} changes" if max_changes else ""}.{f" Settled in {r['batches']} batches, so the tests and the segment map hold however results inside a batch depend on each other." if batches is not None else ""}
Input fingerprint (SHA-256): <code>{fp}</code>. Valid only if each forecast was fixed before its outcome; lock forecasts
in advance with <code>ladder-holdout ledger</code> to prove it. Methods and proofs: THEORY.md.</p>
</div><script type="application/json" id="lh-data">{json.dumps(data)}</script><script>{_JS}</script></body></html>"""
    return body
