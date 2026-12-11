"""One call, four questions: the full referee for a forecaster against a market.

A forecaster "beating the market" can mean three different things, and they need three different tests; a fourth
asks whether the model's own probabilities can be taken at face value:

1. information   Do the model's probabilities carry information the market price does not?
                 Anytime-valid e-process against a composite, margin-robust null (MarketEProcess).
2. profit        Could a bettor turn that information into money at the real odds, margin included?
                 Kelly-wealth e-process (KellyWealthEProcess); its null is "no betting strategy grows wealth".
3. accuracy      Is the model's average loss lower than the de-vigged market's?
                 Log-loss gain with an anytime-valid confidence sequence, plus Diebold-Mariano (HAC) for reference.
4. calibration   Is the model honest about its own confidence? Anytime test against tempered forecasts p ** beta
                 (CalibrationEProcess); needs no market and reports the tempering the record supports.

Plus the reliability picture for both sides (CORP decomposition: miscalibration, discrimination, uncertainty).
The answers can disagree, and the disagreement is the point: a model can carry information (1) that is too small
to beat the margin (2), or have lower average loss (3) only because the market is noisy on a few matches.
"""

from __future__ import annotations

import math

import numpy as np

from .calibration import corp_decomposition, one_vs_rest
from .dominance import murphy
from .eprocess import (
    CALIBRATION_SHIFTS,
    BatchMarketEProcess,
    BettingCS,
    CalibrationEProcess,
    ClosingLineEProcess,
    KellyWealthEProcess,
    MarketEProcess,
    NullFamily,
    asymptotic_cs,
    batch_bounds,
    betting_cs_batch,
    devig,
)
from .inference import diebold_mariano
from .ledger import scaled_gain
from .numeraire import HullEProcess


def _log_loss(p: np.ndarray, y: np.ndarray, clip: float) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], clip, 1.0))


def referee(model, outcomes, odds=None, market_probs=None, alpha: float = 0.05, clip_p: float = 0.01,
            null: str = "power", max_changes: int = 0, periods=None, paths: bool = False, labels=None,
            batches=None, closing=None, every_price: bool = True, per_match: bool = False) -> dict:
    """Run the four-question referee on (n, K) model probabilities, outcomes in 0..K-1 and the market.

    Rows must be in time order and the model's row t must have been fixed before outcome t was known.
    `odds` are decimal odds (margin included); `market_probs` are already-fair probabilities (an exchange mid,
    a prediction-market price). With market_probs the profit question is skipped (there is no margin to beat).
    `null` picks the de-vig family the information test must beat: "point" (proportional only), "power", "shin",
    or "robust" (power and Shin together). `max_changes` lets the bookmaker's de-vig member change up to that many
    times over the record (a drifting favourite-longshot bias); 0 means one member for the whole record.
    `periods` (one label per row, for example the season) allows those switches only where the label changes,
    which costs much less power than allowing them anywhere. Labels must come from the calendar, not the results.
    `paths=True` adds out["paths"]: the log e-value after every event for the information and profit tests.
    `labels` (one name per outcome, e.g. ["home", "draw", "away"]) names the outcome the calibration line flags.
    `odds` may also be a dict {bookmaker: (n, K) odds}. The model then has to beat every bookmaker (the information
    evidence is the running minimum over books, each with the full de-vig family; accuracy is checked against every
    member of every book), and the profit test bets at the best price across the books (line shopping). The first
    bookmaker is the reference for the averages.
    `closing` (n, K) adds a fifth answer, "does the market move towards the model?": closing odds when `odds` are
    given (the odds are then the prices at forecast time), closing fair prices with `market_probs`. It needs no results
    (ClosingLineEProcess).
    `every_price=True` adds out["every_price"] (dominance.murphy): at which prices does taking yes/no decisions from the
    model beat taking them from the market, and where does it cost, against every member of the null family.
    `batches` (one label per row, for example the matchday or the kick-off date; a batch's rows consecutive) settles
    the events of a batch together, so every test stays valid however the results of one batch depend on each other
    (a common shock, weather, a refereeing directive). The information, profit and calibration tests then use one
    betting factor per batch, and the accuracy intervals use the batch means of the gain. It costs a little power.
    `per_match=True` makes the information test hold against a bookmaker who may pick a different de-vig member, or
    any mixture of members, on every single match, chosen with hindsight of everything before it (HullEProcess, the
    numeraire e-variable of the convex hull of the family). It replaces `max_changes`, which it covers.
    """
    p = np.asarray(model, dtype=float)
    y = np.asarray(outcomes, dtype=int)
    if p.ndim != 2 or len(p) != len(y):
        raise ValueError("model must be (n, K) and outcomes length n")
    if (odds is None) == (market_probs is None):
        raise ValueError("give exactly one of odds or market_probs")
    if len(y) < 3:
        raise ValueError("need at least three events")
    if not np.isfinite(p).all() or (p < 0).any() or (p.sum(axis=1) <= 0).any():
        raise ValueError("model probabilities must be finite, non-negative and not all zero in a row")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError(f"outcomes must be integers from 0 to {p.shape[1] - 1} (the model's columns)")
    if labels is not None and len(labels) != p.shape[1]:
        raise ValueError("labels must name every outcome")
    if batches is not None:
        if np.shape(batches) != (len(y),):
            raise ValueError("batches must be one label per event")
        if max_changes:
            raise ValueError("batches and max_changes cannot be combined yet")
        starts = batch_bounds(batches)
    if per_match and max_changes:
        raise ValueError("per_match already allows a change on every match; leave max_changes at 0")
    families = {"point": NullFamily.point, "power": NullFamily.power, "shin": NullFamily.shin, "robust": NullFamily.robust}
    if null not in families:
        raise ValueError(f"unknown null {null!r}; choose one of {sorted(families)}")
    p = p / p.sum(axis=1, keepdims=True)
    book_odds = None
    if isinstance(odds, dict):
        if not odds:
            raise ValueError("odds by bookmaker must name at least one bookmaker")
        book_odds = {str(b): np.asarray(v, dtype=float) for b, v in odds.items()}
        for b, v in book_odds.items():
            if v.shape != p.shape or not np.isfinite(v).all() or (v <= 1).any():
                raise ValueError(f"odds for {b} must be (n, K) decimal odds above 1, like the model")
        if len(book_odds) == 1:
            odds, book_odds = next(iter(book_odds.values())), None
    if book_odds is not None:
        o = next(iter(book_odds.values()))  # the first bookmaker is the reference for the averages below
        q = devig(o, "multiplicative")
        fam = families[null]()
    elif odds is not None:
        o = np.asarray(odds, dtype=float)
        q = devig(o, "multiplicative")
        fam = families[null]()
    else:
        o = None
        q = np.asarray(market_probs, dtype=float)
        q = q / q.sum(axis=1, keepdims=True)
        fam = NullFamily.point()
    n, k = p.shape

    out: dict = {"events": n, "outcomes_per_event": k, "alpha": alpha}

    if batches is not None:
        out["batches"] = len(starts)

    def information(o_b):
        if per_match and o_b is not None:
            e = HullEProcess(alpha=alpha, null=fam)
            e.run(p, y, odds=o_b, batches=batches)
            return e
        if batches is not None:
            e = BatchMarketEProcess(alpha=alpha, null=fam)
            if o_b is not None:
                e.run(p, y, batches, odds=o_b)
            else:
                e.run(p, y, batches, market_probs=q)
        else:
            e = MarketEProcess(alpha=alpha, null=fam, max_changes=max_changes if o_b is not None else 0)
            if o_b is not None:
                e.run(p, y, odds=o_b, periods=periods if max_changes else None)
            else:
                e.run(p, y, market_probs=q)
        return e

    if book_odds is None:
        ep = information(o)
        info_path = np.asarray(ep.path)
        out["information"] = ep.summary()
    else:
        # Beat every bookmaker: each book's e-process is a test martingale if that book (one of its de-vig members)
        # is calibrated, so the running minimum over books is bounded by the true book's and Ville's bound holds for
        # the null "at least one of these bookmakers is calibrated".
        eps = {b: information(v) for b, v in book_odds.items()}
        book_paths = np.vstack([np.asarray(e.path) for e in eps.values()])
        info_path = book_paths.min(axis=0)
        hard = list(eps)[int(np.argmin(book_paths.max(axis=1)))]
        info = eps[hard].summary()
        info.update({"log_e": float(info_path[-1]), "max_log_e": float(info_path.max()),
                     "anytime_p": min(1.0, math.exp(-float(info_path.max()))),
                     "rejected_at_alpha": bool(info_path.max() >= math.log(1 / alpha)),
                     "books": {b: float(e.max_log_e) for b, e in eps.items()}, "hardest_book": hard})
        info.pop("lambda_posterior_mean", None)
        out["information"] = info

    if every_price:
        mk = {"odds": book_odds if book_odds is not None else o} if o is not None else {"market_probs": q}
        out["every_price"] = murphy(p, y, null=fam if o is not None else None, alpha=alpha, batches=batches,
                                    names=labels, **mk)
        out["every_price"].pop("curve_best", None)

    if closing is not None:
        if book_odds is not None:
            raise ValueError("closing prices work with one bookmaker's odds")
        c = np.asarray(closing, dtype=float)
        if c.shape != p.shape or not np.isfinite(c).all():
            raise ValueError("closing must be (n, K) like the model")
        q_close = devig(c, "multiplicative") if o is not None else c / c.sum(axis=1, keepdims=True)
        cl = ClosingLineEProcess(alpha=alpha)
        cl.run(p, q, q_close, batches=batches)
        out["closing_line"] = cl.summary()

    if o is not None:
        kw = KellyWealthEProcess(alpha=alpha)
        if book_odds is None:
            kw.run(p, y, o, batches=batches)
            out["profit"] = kw.summary()
        else:
            # Line shopping: bet each outcome with whichever bookmaker pays most. The null "no outcome has positive
            # value at the best price on offer" keeps every bettor's wealth a supermartingale.
            best = np.max(np.stack(list(book_odds.values())), axis=0)
            kw.run(p, y, best, batches=batches)
            out["profit"] = kw.summary() | {
                "line_shopping": True,
                "arbitrage_events": int(((1.0 / best).sum(axis=1) < 1.0).sum()),
                "note_books": "at the best price across the bookmakers for each outcome"}
    else:
        out["profit"] = None

    def by_batch(x):
        """Batch means of a per-event series (the series itself without batches): one draw per batch."""
        if batches is None:
            return x
        return np.add.reduceat(x, starts, axis=-1) / np.diff(np.append(starts, n))

    cs = BettingCS(alpha=alpha)
    sg = np.array([scaled_gain(p[t], q[t], int(y[t]), clip_p) for t in range(n)])
    for v in by_batch(sg):
        cs.update(float(v))
    m = -math.log(clip_p)
    lo, hi = cs.interval
    ll_model, ll_market = _log_loss(p, y, clip_p), _log_loss(q, y, clip_p)
    dm = diebold_mariano(ll_model, ll_market)
    acs = asymptotic_cs(by_batch(ll_market - ll_model), alpha=alpha)
    out["accuracy"] = {
        "mean_log_loss_model": float(ll_model.mean()),
        "mean_log_loss_market": float(ll_market.mean()),
        "gain_log_loss": float((ll_market - ll_model).mean()),
        "gain_cs_log_loss": [lo * m, hi * m],
        "gain_cs_log_loss_note": "exact for any data distribution (bounded via clip_p), conservative",
        "gain_cs_no_constant_mean": cs.empty,
        "gain_asymptotic_cs_log_loss": list(acs["interval"]),
        "gain_asymptotic_cs_note": "time-uniform CLT (Waudby-Smith et al. 2024): tighter, valid as n grows",
        "gain_asymptotic_cs_trusted": acs["clt_ok"],
        "gain_skewness": acs["skewness"],
        "dm_stat": dm.stat,
        "dm_p_two_sided": dm.p_two_sided,
        "dm_note": "fixed-sample test: valid only if n was fixed in advance and looked at once",
    }
    if batches is not None:
        out["accuracy"]["batch_note"] = ("the intervals cover the average over batches of each batch's mean gain"
                                         " (equal to the per-event mean when batches are the same size)")

    if o is not None and (len(fam.params) > 1 or book_odds is not None):
        # Accuracy against every de-vig member at once (intersection-union test): "the model beats every member"
        # is false only if some fixed member is at least as good, and that member's own (1 - alpha) lower bound is
        # then <= 0 with probability >= 1 - alpha. So the smallest lower bound needs no multiplicity correction.
        qf = np.concatenate([fam.probs(v) for v in (book_odds or {"": o}).values()])  # (G * books, n, K)
        ll_f = -np.log(np.clip(qf[:, np.arange(n), y], clip_p, 1.0))  # (G, n)
        g = ll_f - ll_model[None, :]
        gb = by_batch(g)
        exact = betting_cs_batch(gb / m, alpha=alpha) * m
        arows = [asymptotic_cs(row, alpha=alpha) for row in gb]
        alow = np.array([a["interval"][0] for a in arows])
        hard = int(np.argmin(g.mean(axis=1)))
        names = [(b, *m) if book_odds else m for b in (book_odds or [None]) for m in fam.members()]
        out["accuracy"]["vs_every_devig"] = {
            "members": len(names),
            "smallest_gain": float(g.mean(axis=1).min()),
            "hardest_member": names[hard],
            "lower_exact": float(exact[:, 0].min()),
            "lower_asymptotic": float(alow.min()),
            "asymptotic_trusted": all(a["clt_ok"] for a in arows),
            "note": "intersection-union: lower bounds hold for 'model beats every de-vig member' with no multiplicity cost",
        }

    cal = CalibrationEProcess(alpha=alpha, shifts=CALIBRATION_SHIFTS if p.shape[1] <= 3 else None)
    cal.run(p, y, batches=batches)
    out["calibration"] = cal.summary()
    flag = out["calibration"].get("outcome_flag")
    if flag is not None and labels is not None:
        flag["label"] = str(labels[flag["outcome"]])
        out["calibration"]["verdict"] = out["calibration"]["verdict"].replace(f"outcome {flag['outcome']}", flag["label"])

    def corp(probs):
        parts = [corp_decomposition(xi, yi, "brier") for xi, yi in one_vs_rest(probs, y)]
        return {"score": sum(d.score for d in parts), "miscalibration": sum(d.mcb for d in parts),
                "discrimination": sum(d.dsc for d in parts), "uncertainty": sum(d.unc for d in parts)}

    out["reliability_brier"] = {"model": corp(p), "market": corp(q)}
    if paths:
        out["paths"] = {"information": info_path.tolist(), "profit": list(kw.path) if o is not None else None}
    out["verdict"] = _verdict(out)
    return out


def _p(x: float) -> str:
    """An anytime p-value for print: one below the smallest float reads as a bound, not as 0."""
    return f"{x:.3g}" if x > 0 else "below 1e-300"


def _verdict(r: dict) -> str:
    a = r["alpha"]
    info, prof, acc = r["information"], r["profit"], r["accuracy"]
    lines = []
    lines.append(("information: YES" if info["rejected_at_alpha"] else "information: not shown")
                 + f" (anytime p {_p(info['anytime_p'])}, max e {math.exp(min(info['max_log_e'], 700)):.3g},"
                   + (f" model weight {info['lambda_posterior_mean']:.2f}," if "lambda_posterior_mean" in info else "")
                   + f" null {info['null_method']}"
                   + (f" with up to {info['null_max_changes']} switches" if info.get("null_max_changes") else "")
                   + (", free to change on every match" if str(info.get("null_scope", "")).startswith("per match") else "")
                   + (f", settled by {info['batches']} batches" if "batches" in info else "")
                   + (f", against each of {len(info['books'])} bookmakers, hardest {info['hardest_book']}"
                      if "books" in info else "") + ")")
    if prof is not None:
        where = "at the real odds, margin included"
        if prof.get("line_shopping"):
            where = f"at the best price across {len(info.get('books', {})) or 'several'} bookmakers, margins included"
            if prof["arbitrage_events"]:
                where += (f"; on {prof['arbitrage_events']} events the best prices together guaranteed a profit,"
                          " so this answer can come from those alone")
        lines.append(("profit: YES" if prof["rejected_at_alpha"] else "profit: not shown")
                     + f" (anytime p {_p(prof['anytime_p'])} {where})")
    lo, hi = acc["gain_cs_log_loss"]
    alo, ahi = acc["gain_asymptotic_cs_log_loss"]
    fam = acc.get("vs_every_devig")
    if lo > 0:
        word = "accuracy: model better"
    elif hi < 0:
        word = "accuracy: market better"
    elif (alo > 0 or ahi < 0) and not acc.get("gain_asymptotic_cs_trusted", True):
        word = ("accuracy: undecided (the asymptotic CS leans " + ("model" if alo > 0 else "market")
                + f", but the gains are too skewed to trust it yet: skewness {acc['gain_skewness']:.1f} needs"
                  f" {max(100, math.ceil(25 * acc['gain_skewness'] ** 2))} {'batches' if 'batches' in r else 'events'})")
    elif alo > 0:
        word = "accuracy: model better (asymptotic CS only)"
    elif ahi < 0:
        word = "accuracy: market better (asymptotic CS only)"
    else:
        word = "accuracy: undecided"
    if fam is not None and word.startswith("accuracy: model better"):
        key = "lower_exact" if lo > 0 else "lower_asymptotic"
        if fam[key] <= 0 or (key == "lower_asymptotic" and not fam.get("asymptotic_trusted", True)):
            word = (f"accuracy: better than proportional de-vig only, not shown against every margin removal"
                    f" (hardest member {fam['hardest_member']})")
    cal = r.get("calibration")
    calline = None
    if cal is not None:
        calline = (f"calibration: {cal['verdict']} (anytime p {_p(cal['anytime_p'])};"
                   f" the record supports tempering by {cal['beta_posterior_mean']:.2f})")
        flag = cal.get("outcome_flag")
        if flag is not None:
            calline += (f"; {flag.get('label', 'outcome ' + str(flag['outcome']))}: model {100 * flag['model_mean']:.1f}%"
                        f" on average, happened {100 * flag['observed']:.1f}%")
    lines.append(f"{word} (log-loss gain {acc['gain_log_loss']:+.5f}; {100 * (1 - a):.0f}% anytime CS exact [{lo:+.4f}, {hi:+.4f}],"
                 f" asymptotic [{alo:+.4f}, {ahi:+.4f}])")
    if fam is not None:
        across = f" across {len(info['books'])} bookmakers" if "books" in info else ""
        lines.append(f"  against every one of {fam['members']} de-vig members{across}: lower bound exact {fam['lower_exact']:+.4f},"
                     f" asymptotic {fam['lower_asymptotic']:+.4f}")
    if calline:
        lines.append(calline)
    ep = r.get("every_price")
    if ep is not None:
        lines.append(ep["verdict"])
    cl = r.get("closing_line")
    if cl is not None:
        lines.append(("closing line: YES, the market moved towards the model" if cl["rejected_at_alpha"]
                      else "closing line: not shown")
                     + f" (anytime p {_p(cl['anytime_p'])}; {100 * cl['share_moving_towards_model']:.0f}% of prices moved"
                       f" its way; the top pick's fair price moved {100 * cl['mean_clv_top_pick']:+.2f}% on average)")
    return "\n".join(lines)
