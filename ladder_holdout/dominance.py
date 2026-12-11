"""Who should follow the model? An anytime-valid Murphy diagram: model against market at every price.

Every proper scoring rule for a yes/no event is a mixture of elementary scores, one per threshold theta
(Schervish 1989; Ehm, Gneiting, Jordan and Kruger 2016). The elementary score has a plain betting meaning. At a
price theta (decimal odds 1/theta, no margin), a follower backs outcome k whenever its forecast for k is above
theta. Per unit staked times theta, the follower earns z - theta on a backed bet (z = 1 if k happened) and nothing
otherwise. The difference between following the model and following the market is

    d = (1{p_k > theta} - 1{q_k > theta}) * (z_k - theta),     d in [-1, 1],

which is non-zero only when the two forecasts fall on opposite sides of theta. A model that is better on average
for every theta and every outcome is better under every proper scoring rule, so every user who makes yes/no
decisions from it, whatever their cost-loss ratio, gains. A model can win on log loss and still lose at some prices:
an overconfident model can beat the market in the middle and cost money on longshots. This module says, price by
price, where the model is certifiably better, where it is certifiably worse, and where the record cannot tell.

Validity. For one (outcome, theta) cell the null is "on every event, given the past, following the model is no
better than following the market on average": E[d_t | past] <= 0. No assumption on how outcomes are generated is
needed. Before the outcome both forecasts are known, so the worst value d_t can take is known too; the e-process
bets a share u of what that worst case allows, prod_t (1 + u d_t / (-worst_t)), averaged over a fixed grid of
shares, a test supermartingale under that null (Henzi and Ziegel 2022 build e-values for comparing binary probability forecasts this
way; Choe and Ramdas 2024 give anytime confidence sequences for score differences). With odds, the market's forecast
is ambiguous (which way to remove the margin), so each cell's e-value is the smallest over every member of the null
family: the claim is that the model beats each of them (an intersection-union test). If one of those members is the
true probability, every cell's null holds for that member, so the information test's null implies all of these.
Cells are certified with e-BH on the e-values at the end of the record (a fixed time), which keeps the expected share
of false certifications below alpha under any dependence between cells, in both directions at once.

With batches (matchdays), each batch contributes one factor 1 + lambda * mean(d over the batch), valid however the
results inside a batch depend on each other.
"""

from __future__ import annotations

import numpy as np

from .eprocess import NullFamily, batch_bounds, devig
from .multiple import e_bh

THETAS = tuple(round(x, 2) for x in np.arange(0.05, 0.951, 0.05))
BANDS = (0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95)
SHARES = (0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25, 0.4, 0.6, 0.85)


def elementary_diff(p, q, y, thetas=THETAS) -> np.ndarray:
    """(n, K, J) score differences d: positive when following the model beat following the market at price theta."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    th = np.asarray(thetas, float)
    z = np.zeros_like(p)
    z[np.arange(len(p)), np.asarray(y, int)] = 1.0
    act_p = p[:, :, None] > th
    act_q = q[:, :, None] > th
    return (act_p.astype(float) - act_q) * (z[:, :, None] - th)


def band_diffs(p, q, lo, hi):
    """Average of d over prices theta spread evenly on [lo, hi), if outcome k happens (pos) or not (neg).

    d is non-zero only for theta between q_k and p_k, where it is sign(p_k - q_k) * (z - theta), so the average is an
    exact integral. p, q: (n, K); lo, hi: (B,). Returns pos, neg: (n, K, B).
    """
    p, q = np.asarray(p, float)[..., None], np.asarray(q, float)[..., None]
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    a = np.maximum(lo, np.minimum(p, q))
    b = np.minimum(hi, np.maximum(p, q))
    length = np.clip(b - a, 0.0, None)
    half_sq = np.where(length > 0, (b * b - a * a) / 2, 0.0)
    s = np.sign(p - q) / (hi - lo)
    return s * (length - half_sq), s * (-half_sq)


def _mix_log_e(d: np.ndarray, worst: np.ndarray, shares=SHARES) -> np.ndarray:
    """log of the share-mixture e-value after the last row. d, worst: (T, H), worst <= min(d, 0) known in advance.

    Each share u bets lambda_t = u / (-worst_t) on row t, so the factor 1 + lambda_t d_t is at least 1 - u whatever
    happens. worst_t is known before the outcome (it is the smallest d over the possible outcomes), so lambda_t is
    predictable and every share's product is a test supermartingale under E[d_t | past] <= 0. Returns (H,).
    """
    scale = np.where(worst < 0, -1.0 / np.where(worst < 0, worst, -1.0), 0.0)
    x = d * scale
    logs = np.stack([np.log1p(u * x).sum(axis=0) for u in shares])
    return np.logaddexp.reduce(logs, axis=0) - np.log(len(shares))


def _batch_means(d: np.ndarray, batches) -> np.ndarray:
    starts = batch_bounds(batches)
    sums = np.add.reduceat(d, starts, axis=0)
    counts = np.diff(np.append(starts, len(d)))
    return sums / counts.reshape((-1,) + (1,) * (d.ndim - 1))


def _band_label(lo: float, hi: float) -> str:
    """'odds 2.00-2.86' for prices 0.35-0.50 (decimal odds are 1/price)."""
    return f"odds {1 / hi:.2f}-{1 / lo:.2f}"


def murphy(model, outcomes, odds=None, market_probs=None, null: NullFamily | None = None, alpha: float = 0.05,
           bands=BANDS, thetas=THETAS, batches=None, names=None, all_weight: float = 0.5,
           shares=SHARES) -> dict:
    """Model against market at every price, pooled into price bands, certified with e-BH in both directions.

    A band [lo, hi) is the average of the elementary score differences over the prices theta inside it: still a
    difference of proper scores, so its null is "following the model is no better than following the market for a
    user who picks a price in this band at random", and the test pools the evidence of nearby prices. The
    hypotheses are each outcome in each band, and the whole record ("all": every outcome, every price), in both
    directions (better, worse). all_weight is the share of the error budget given to the two "all" rows together,
    so the overall comparison loses at most a factor 1/all_weight to the slicing.

    Returns rows (one per outcome and band, then "all") with the e-values that following the model is better and
    worse, the average gain per event (the smallest over the null family's members) and what is certified, plus the
    Murphy curve: the average gain at each price in thetas (smallest over members), for plotting.
    odds may be a dict {bookmaker: odds}: the market is then every member of the null family for every book.
    """
    p = np.asarray(model, dtype=float)
    y = np.asarray(outcomes, dtype=int)
    if (odds is None) == (market_probs is None):
        raise ValueError("give exactly one of odds or market_probs")
    if p.ndim != 2 or len(p) != len(y) or len(y) == 0:
        raise ValueError("model must be (n, K) and outcomes length n > 0")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("outcomes must be indices 0..K-1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not 0 < all_weight < 1:
        raise ValueError("all_weight must be in (0, 1)")
    th = np.asarray(thetas, float)  # only for the Murphy curve; the tests integrate over each band exactly
    bd = np.asarray(bands, float)
    if th.ndim != 1 or len(th) == 0 or th.min() <= 0 or th.max() >= 1:
        raise ValueError("thetas must be prices strictly between 0 and 1")
    if bd.ndim != 1 or len(bd) < 2 or np.any(np.diff(bd) <= 0) or bd[0] <= 0 or bd[-1] >= 1:
        raise ValueError("bands must be increasing prices strictly between 0 and 1")
    p = p / p.sum(axis=1, keepdims=True)
    k = p.shape[1]
    names = list(names) if names is not None else ([("home", "draw", "away")[i] for i in range(k)] if k == 3 else
                                                    [str(i) for i in range(k)])
    if odds is not None:
        books = list(odds.values()) if isinstance(odds, dict) else [odds]
        fam = null or NullFamily.robust()
        markets = [devig(np.asarray(o, float), m, prm) for o in books for m, prm in fam.members()]
    else:
        if null is not None and len(null.params) > 1:
            raise ValueError("a null family needs odds; with market_probs the given probabilities are the null")
        q = np.asarray(market_probs, dtype=float)
        markets = [q / q.sum(axis=1, keepdims=True)]
    for q in markets:
        if q.shape != p.shape:
            raise ValueError("market prices must have the same shape as the model")
    if batches is not None and np.shape(batches) != y.shape:
        raise ValueError("batches must be one label per event")

    nb = len(bd) - 1
    n = len(y)
    width = np.diff(bd)
    z = np.zeros_like(p)
    z[np.arange(n), y] = 1.0
    lo_b = lo_w = None  # smallest over members of the final log e-value, (H,)
    curve_b = curve_w = None  # smallest (and minus the largest) over members of the gain at each price, (K, J)
    band_b = band_hi = None  # smallest and largest over members of the average gain per event, per hypothesis, (H,)
    disagree = np.zeros((k, nb), dtype=bool)
    for q in markets:
        cb = elementary_diff(p, q, y, th).mean(axis=0)
        curve_b = cb if curve_b is None else np.minimum(curve_b, cb)
        curve_w = -cb if curve_w is None else np.minimum(curve_w, -cb)
        pos, neg = band_diffs(p, q, bd[:-1], bd[1:])  # (n, K, nb): d averaged over each band if k happens / not
        d = np.where(z[:, :, None] == 1, pos, neg)
        # the whole record: every outcome, every price from the first band's start to the last band's end
        all_of = lambda x: (x * width).sum(axis=-1) / width.sum()  # noqa: E731
        s_neg = all_of(neg).sum(axis=1)  # (n,)
        all_alt = (s_neg[:, None] + all_of(pos) - all_of(neg)) / k  # (n, K): if outcome j happens
        h = np.concatenate([d.reshape(n, -1), all_alt[np.arange(n), y][:, None]], axis=1)
        gb = h.mean(axis=0)
        band_b = gb if band_b is None else np.minimum(band_b, gb)
        band_hi = gb if band_hi is None else np.maximum(band_hi, gb)
        # the values h could have taken, known before the outcome: per band, outcome k happens or not; for the
        # whole record, each possible outcome j
        lo_h = np.concatenate([np.minimum(pos, neg).reshape(n, -1), all_alt.min(axis=1)[:, None]], axis=1)
        hi_h = np.concatenate([np.maximum(pos, neg).reshape(n, -1), all_alt.max(axis=1)[:, None]], axis=1)
        disagree |= (pos != 0).any(axis=0)
        if batches is not None:
            h, lo_h, hi_h = (_batch_means(x, batches) for x in (h, lo_h, hi_h))
        b, w = _mix_log_e(h, lo_h, shares), _mix_log_e(-h, -hi_h, shares)
        lo_b = b if lo_b is None else np.minimum(lo_b, b)
        lo_w = w if lo_w is None else np.minimum(lo_w, w)

    e_b, e_w = np.exp(np.minimum(lo_b, 700)), np.exp(np.minimum(lo_w, 700))
    # Under the null of one direction the other can hold too: on some matches the model is better and on others
    # worse. A cell is certified only in the direction its average gain points, against every member: e times an
    # indicator is still an e-value (it can only be smaller), so this keeps e-BH valid and never says both.
    e_b = np.where(band_b > 0, e_b, 0.0)
    e_w = np.where(band_hi < 0, e_w, 0.0)
    n_h = len(e_b)
    w = np.full(n_h, (1 - all_weight) / (n_h - 1))
    w[-1] = all_weight
    cert = e_bh(np.concatenate([e_b, e_w]), alpha, weights=np.concatenate([w, w]))
    better, worse = cert[:n_h], cert[n_h:]
    rows = []
    for i in range(k):
        for j, (lo, hi) in enumerate(zip(bd[:-1], bd[1:])):
            h_ = i * nb + j
            rows.append({"outcome": names[i], "prices": [float(lo), float(hi)], "band": _band_label(lo, hi),
                         "disagree": bool(disagree[i, j]), "gain": float(band_b[h_]),
                         "gain_best": float(band_hi[h_]),
                         "e_better": float(e_b[h_]), "e_worse": float(e_w[h_]),
                         "better": bool(better[h_]), "worse": bool(worse[h_])})
    rows.append({"outcome": "all", "prices": [float(bd[0]), float(bd[-1])], "band": "every price",
                 "disagree": bool(disagree.any()), "gain": float(band_b[-1]), "gain_best": float(band_hi[-1]),
                 "e_better": float(e_b[-1]), "e_worse": float(e_w[-1]),
                 "better": bool(better[-1]), "worse": bool(worse[-1])})
    out = {
        "alpha": alpha, "members": len(markets), "events": len(y), "batched": batches is not None,
        "names": names, "bands": [float(x) for x in bd], "rows": rows,
        "n_better": int(better[:-1].sum()), "n_worse": int(worse[:-1].sum()),
        "n_bands_with_disagreement": int(disagree.sum()),
        "thetas": [float(t) for t in th], "curve": curve_b.tolist(), "curve_best": (-curve_w).tolist(),
    }
    out["verdict"] = _verdict(out)
    return out


def _merged(rows, key) -> list:
    """'home at odds 1.54-2.86' for certified bands, adjacent bands of one outcome merged."""
    out, cur = [], None
    for x in rows:
        if x[key] and cur is not None and cur[0] == x["outcome"] and abs(cur[2] - x["prices"][0]) < 1e-12:
            cur[2] = x["prices"][1]
            continue
        if cur is not None:
            out.append(f"{cur[0]} at {_band_label(cur[1], cur[2])}")
            cur = None
        if x[key]:
            cur = [x["outcome"], x["prices"][0], x["prices"][1]]
    if cur is not None:
        out.append(f"{cur[0]} at {_band_label(cur[1], cur[2])}")
    return out


def _verdict(r: dict) -> str:
    all_row = r["rows"][-1]
    rows = r["rows"][:-1]
    if not all_row["disagree"]:
        return "every price: the model and the market never fall on opposite sides of a price"
    good, bad = _merged(rows, "better"), _merged(rows, "worse")
    if all_row["better"]:
        head = "every price: YES, following the model beats following the market (pooled over every price and outcome"
    elif all_row["worse"]:
        head = "every price: NO, following the market beats following the model (pooled over every price and outcome"
    else:
        head = "every price: undecided (pooled over every price and outcome"
    head += f", e {max(all_row['e_better'], all_row['e_worse']):.3g})" if all_row["better"] or all_row["worse"] else ")"
    if good:
        head += "; better on " + ", ".join(good)
    if bad:
        head += "; worse on " + ", ".join(bad)
    elif good:
        head += "; worse on none"
    return head
