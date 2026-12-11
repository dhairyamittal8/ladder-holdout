"""Where is the edge? The information test run on segments of the record, with false discovery rate control.

A model rarely beats the market everywhere. It may know something about heavy favourites and nothing about
close matches, or only about draws. Slicing the record and testing each slice is the classic way to fool
yourself: with twelve slices one of them will look good by luck. edge_map runs the margin-robust e-process
(MarketEProcess) separately on each segment and certifies segments with e-BH, so the expected share of certified
segments where the market is in fact calibrated stays below alpha, under any dependence between segments
(they can overlap, and the "all" row contains all of them). By default half of the error budget goes to the
whole record ("all"), so the map never costs more than a factor 2 on the overall question (weighted e-BH).

Validity needs two things:
  * every segment is defined by information available before the match (the market's prices, the model's own
    forecast, the calendar), never by the result. The default segments are: which outcome the model leans to
    relative to the market, how strong the market favourite is (fixed cut points), how far the model and market
    disagree (fixed cut points), and the period label if given;
  * the list of segments is fixed before the results are looked at. e-BH pays for every segment on the list, not
    for lists you tried and threw away.
Each segment's e-value is read once, at the end of the record (a fixed time), so it is an e-value for that
segment's null: "on matches of this kind, outcomes follow the de-vigged market".
"""

from __future__ import annotations

import numpy as np

from .eprocess import BatchMarketEProcess, MarketEProcess, NullFamily, batch_bounds, devig
from .multiple import e_bh
from .numeraire import HullEProcess

FAV_CUTS = (0.45, 0.60)
GAP_CUTS = (0.03, 0.08)


def default_segments(p, q, names=None, periods=None) -> dict:
    """Segments built from pre-match information only. p, q: (n, K) model and de-vigged market probabilities."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    k = p.shape[1]
    names = list(names) if names is not None else ([("home", "draw", "away")[i] for i in range(k)] if k == 3 else
                                                    [str(i) for i in range(k)])
    seg = {"all": np.ones(len(p), dtype=bool)}
    lean = np.argmax(p - q, axis=1)
    for i in range(k):
        seg[f"model leans {names[i]}"] = lean == i
    fav = q.max(axis=1)
    lo, hi = FAV_CUTS
    seg[f"market favourite < {lo:.2f}"] = fav < lo
    seg[f"market favourite {lo:.2f}-{hi:.2f}"] = (fav >= lo) & (fav < hi)
    seg[f"market favourite >= {hi:.2f}"] = fav >= hi
    gap = np.abs(p - q).max(axis=1)
    lo, hi = GAP_CUTS
    seg[f"disagreement < {lo:.2f}"] = gap < lo
    seg[f"disagreement {lo:.2f}-{hi:.2f}"] = (gap >= lo) & (gap < hi)
    seg[f"disagreement >= {hi:.2f}"] = gap >= hi
    if periods is not None:
        per = np.asarray(periods)
        for label in dict.fromkeys(per.tolist()):
            seg[f"period {label}"] = per == label
    return seg


def edge_map(model, outcomes, odds=None, market_probs=None, segments=None, alpha: float = 0.05,
             null: NullFamily | None = None, periods=None, names=None, min_events: int = 30,
             all_weight: float = 0.5, batches=None, per_match: bool = False) -> dict:
    """Information test per segment, certified with weighted e-BH. Returns rows sorted by evidence, and settings.

    segments: dict name -> boolean mask (length n), fixed before looking at results; default_segments() if None.
    Segments with fewer than min_events matches are reported but not tested (their e-value is 1).
    all_weight: share of the error budget given to the whole-record row "all" (if present); the rest is split
    equally between the other segments. The default 0.5 keeps the overall test within a factor 2 of running it
    alone, so slicing never hides an edge that the whole record shows.
    odds may be a dict {bookmaker: (n, K) odds}: each segment's e-value is then the smallest over the books (the
    segment's null is "at least one bookmaker is calibrated on it"), and segments use the first book's prices.
    batches: one label per event (e.g. the matchday). Each segment's test then settles a batch's matches of that
    segment together (BatchMarketEProcess), valid however results inside a batch depend on each other.
    per_match=True tests each segment against the per-match hull null (HullEProcess): the bookmaker may pick any
    de-vig member, or mixture of members, on every match.
    """
    if not 0 <= all_weight < 1:
        raise ValueError("all_weight must be in [0, 1)")
    p = np.asarray(model, dtype=float)
    y = np.asarray(outcomes, dtype=int)
    if (odds is None) == (market_probs is None):
        raise ValueError("give exactly one of odds or market_probs")
    if p.ndim != 2 or len(p) != len(y):
        raise ValueError("model must be (n, K) and outcomes length n")
    if len(y) and (y.min() < 0 or y.max() >= p.shape[1]):
        raise ValueError("outcomes must be indices 0..K-1")
    p = p / p.sum(axis=1, keepdims=True)
    if odds is None and null is not None and len(null.params) > 1:
        raise ValueError("a null family needs odds; with market_probs the given probabilities are the null")
    books = None
    if isinstance(odds, dict):
        books = [np.asarray(v, dtype=float) for v in odds.values()]
        odds = books[0]  # segments are built from the first bookmaker's prices
        if len(books) == 1:
            books = None
    if odds is not None:
        o = np.asarray(odds, dtype=float)
        q = devig(o, "multiplicative")
        fam = null or NullFamily.robust()
    else:
        o = None
        q = np.asarray(market_probs, dtype=float)
        q = q / q.sum(axis=1, keepdims=True)
        fam = NullFamily.point()
    if batches is not None:
        if np.shape(batches) != y.shape:
            raise ValueError("batches must be one label per event")
        batch_bounds(batches)  # checks that each batch's rows are consecutive
        batches = np.asarray(batches)
    segs = default_segments(p, q, names, periods) if segments is None else dict(segments)
    rows = []
    for name, mask in segs.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != y.shape:
            raise ValueError(f"segment {name!r} needs one flag per event")
        n_s = int(mask.sum())
        row = {"segment": name, "events": n_s, "tested": n_s >= min_events, "e_value": 1.0}
        if n_s:
            idx = np.arange(len(y))[mask]
            gain = np.log(np.clip(p[idx, y[idx]], 1e-12, 1)) - np.log(np.clip(q[idx, y[idx]], 1e-12, 1))
            row["log_loss_gain"] = float(gain.mean())
        if row["tested"]:
            log_e = []
            for ob in (books or [o]):  # with several bookmakers: the smallest e-value, one per book
                mk = {"odds": ob[mask]} if ob is not None else {"market_probs": q[mask]}
                if per_match and ob is not None:
                    e = HullEProcess(alpha=alpha, null=fam)
                    e.run(p[mask], y[mask], batches=batches[mask] if batches is not None else None, **mk)
                elif batches is not None:
                    e = BatchMarketEProcess(alpha=alpha, null=fam)
                    e.run(p[mask], y[mask], batches[mask], **mk)
                else:
                    e = MarketEProcess(alpha=alpha, null=fam)
                    e.run(p[mask], y[mask], **mk)
                    if books is None:
                        row["model_weight"] = e.lam_mean
                log_e.append(e.log_e)
            row["e_value"] = float(np.exp(min(min(log_e), 700.0)))
        rows.append(row)
    names_ = [r["segment"] for r in rows]
    w = np.ones(len(rows))
    if "all" in names_ and len(rows) > 1:
        w = np.full(len(rows), (1 - all_weight) / (len(rows) - 1))
        w[names_.index("all")] = all_weight
    cert = e_bh(np.array([r["e_value"] for r in rows]), alpha, weights=w)
    for r, c in zip(rows, cert):
        r["certified"] = bool(c)
    rows.sort(key=lambda r: (not r["certified"], -r["e_value"]))
    return {"alpha": alpha, "segments": len(rows), "null_method": fam.method, "null_size": len(fam.params),
            "all_weight": all_weight, "batched": batches is not None, "per_match": bool(per_match and o is not None),
            "books": len(books) if books else 1, "rows": rows}
