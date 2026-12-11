"""How many events until the referee can say yes? A planner for anytime-valid tests.

Before a record exists, the useful question is not "is my model better?" but "if it is as good as I think, how long
until the evidence shows it, and what if it is only half as good?". The planner answers that by simulation:

  1. take the model's and the market's probabilities for a set of events (a past season, or the upcoming fixtures),
     cycled to the planning horizon;
  2. draw outcomes from a "truth" in which the model is right to a chosen degree: truth = s * p + (1 - s) * q for
     a strength s (1 = the model is exactly right, 0.5 = half of its disagreement with the market is real,
     0 = no edge at all);
  3. run the same e-processes the referee runs (information against the chosen de-vig family, and profit at the
     quoted odds) and record when each first reaches 1 / alpha.

It reports, per strength, the chance of a yes within the horizon and the median and 80th percentile of the number
of events needed. Strength 0 is the no-edge case, so its "chance of a yes" is a simulated false alarm rate that
should stay below alpha.

The analytic guide next to it is the expected log growth of the best fixed bettor, g = mean_t E_truth log(r_t(y) / q_t(y))
maximised over the trust weight; log(1 / alpha) / g is roughly how many events a test with that growth needs. The
mixture over trust weights and the composite null cost a little more, which the simulation includes.

This is planning, not inference: it assumes the chosen truth. The referee's guarantees do not depend on it.
"""

from __future__ import annotations

import math

import numpy as np

from .eprocess import MarketEProcess, NullFamily, devig, kelly_fractions_batch

FAMILIES = {"point": NullFamily.point, "power": NullFamily.power, "shin": NullFamily.shin, "robust": NullFamily.robust}


def _first_crossing(path: np.ndarray, bar: float) -> int | None:
    hit = np.flatnonzero(path >= bar)
    return int(hit[0]) + 1 if hit.size else None


def _kelly_growth_table(p: np.ndarray, q: np.ndarray, o: np.ndarray, lambdas, scales) -> np.ndarray:
    """log wealth factor for every (event, bettor, outcome): the profit e-process without its per-event loop."""
    n, k = p.shape
    out = np.empty((n, len(lambdas) * len(scales), k))
    j = 0
    for lam in lambdas:
        b = kelly_fractions_batch(lam * p + (1 - lam) * q, o)
        staked = b.sum(axis=1, keepdims=True)
        for c in scales:
            out[:, j] = np.log(np.maximum(1.0 - c * staked + c * b * o, 1e-300))
            j += 1
    return out


def _quantile(times: list, q: float, horizon: int) -> int | None:
    """Quantile of the crossing time, counting runs that never crossed as later than the horizon."""
    t = np.sort([horizon + 1 if x is None else x for x in times])
    v = int(t[min(len(t) - 1, math.ceil(q * len(t)) - 1)])
    return None if v > horizon else v


def plan(model, odds=None, market_probs=None, *, alpha: float = 0.05, null: str = "robust", max_changes: int = 0,
         horizon: int | None = None, strengths=(1.0, 0.5, 0.0), sims: int = 200, seed: int = 0,
         per_match: bool = False) -> dict:
    """Simulate the referee on the model's own events. See the module docstring.

    model         (n, K) the model's probabilities for a representative set of events
    odds          (n, K) decimal odds, or market_probs (n, K) fair market probabilities (then no profit test)
    horizon       events to plan for (default n); the n events are cycled in order to reach it
    strengths     how right the model is assumed to be, 1 = exactly right, 0 = no edge
    per_match     plan for the per-match hull null (HullEProcess) instead; its bets do not depend on the outcomes,
                  so they are solved once and every simulation reuses them
    """
    p = np.asarray(model, dtype=float)
    if p.ndim != 2 or len(p) < 2:
        raise ValueError("model must be (n, K) with at least two events")
    if (odds is None) == (market_probs is None):
        raise ValueError("give exactly one of odds or market_probs")
    if null not in FAMILIES:
        raise ValueError(f"unknown null {null!r}; choose one of {sorted(FAMILIES)}")
    if not 0 < alpha < 1 or sims < 1:
        raise ValueError("need 0 < alpha < 1 and sims >= 1")
    p = p / p.sum(axis=1, keepdims=True)
    n0, k = p.shape
    horizon = int(horizon or n0)
    idx = np.arange(horizon) % n0
    p = p[idx]
    if odds is not None:
        o = np.asarray(odds, dtype=float)
        if o.shape != (n0, k):
            raise ValueError("odds must have the same shape as model")
        o = o[idx]
        q = devig(o, "multiplicative")
        fam = FAMILIES[null]()
    else:
        o = None
        q = np.asarray(market_probs, dtype=float)
        if q.shape != (n0, k):
            raise ValueError("market_probs must have the same shape as model")
        q = (q / q.sum(axis=1, keepdims=True))[idx]
        fam = NullFamily.point()
    bar = math.log(1.0 / alpha)
    lambdas, scales = np.linspace(0.1, 1.0, 10), (0.25, 0.5, 1.0)
    kelly = _kelly_growth_table(p, q, o, lambdas, scales) if o is not None else None
    rng = np.random.default_rng(seed)
    hull_log = None
    if per_match and o is not None:
        if max_changes:
            raise ValueError("per_match already allows a change on every match; leave max_changes at 0")
        from .numeraire import numeraire
        hull_lams = np.linspace(0.0, 1.0, 11)
        Q = np.maximum(fam.probs(o), 1e-12)
        hull_log = np.zeros((len(hull_lams), horizon, k))  # log E_t(k) for each belief, the same in every simulation
        for j, lam in enumerate(hull_lams[1:], start=1):
            r = np.maximum(lam * p + (1 - lam) * q, 1e-12)
            hull_log[j] = np.log(numeraire(r / r.sum(axis=1, keepdims=True), Q))
    rows = []
    for s in strengths:
        s = float(s)
        if not 0.0 <= s <= 1.0:
            raise ValueError("strengths must lie in [0, 1]")
        truth = s * p + (1.0 - s) * q
        # analytic guide: best fixed trust weight's expected log growth per event against the reference market
        lam = np.linspace(0.0, 1.0, 41)
        r = lam[:, None, None] * p[None] + (1 - lam[:, None, None]) * q[None]
        growth = float((truth[None] * np.log(r / q[None])).sum(axis=2).mean(axis=1).max())
        if hull_log is not None:  # against the hull: the best belief's growth with the numeraire bets
            growth = float((truth[None] * hull_log).sum(axis=2).mean(axis=1).max())
        info_t, prof_t = [], []
        cum = truth.cumsum(axis=1)
        for _ in range(sims):
            u = rng.random(horizon)
            y = np.minimum((u[:, None] > cum).sum(axis=1), k - 1)
            if hull_log is not None:
                cum_l = np.cumsum(hull_log[:, np.arange(horizon), y], axis=1)
                path = np.logaddexp.reduce(cum_l, axis=0) - math.log(len(cum_l))
            else:
                ep = MarketEProcess(alpha=alpha, null=fam, max_changes=max_changes if o is not None else 0)
                path = ep.run(p, y, odds=o) if o is not None else ep.run(p, y, market_probs=q)
            info_t.append(_first_crossing(np.asarray(path), bar))
            if kelly is not None:
                logw = np.cumsum(kelly[np.arange(horizon), :, y], axis=0)
                lp = np.logaddexp.reduce(logw, axis=1) - math.log(logw.shape[1])
                prof_t.append(_first_crossing(lp, bar))
        row = {"strength": s, "growth_per_event": growth,
               "events_guide": (math.ceil(bar / growth) if growth > 1e-12 else None),
               "information": {"chance_of_yes": float(np.mean([t is not None for t in info_t])),
                               "median_events": _quantile(info_t, 0.5, horizon),
                               "p80_events": _quantile(info_t, 0.8, horizon)}}
        if kelly is not None:
            row["profit"] = {"chance_of_yes": float(np.mean([t is not None for t in prof_t])),
                             "median_events": _quantile(prof_t, 0.5, horizon),
                             "p80_events": _quantile(prof_t, 0.8, horizon)}
        rows.append(row)
    return {"events_given": n0, "horizon": horizon, "alpha": alpha, "null": null if o is not None else "point",
            "max_changes": max_changes if o is not None else 0, "per_match": bool(hull_log is not None),
            "sims": sims, "rows": rows,
            "note": "assumes the stated truth; planning only, the referee's guarantees do not depend on it"}
