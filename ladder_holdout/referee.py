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
from .eprocess import (
    CALIBRATION_SHIFTS,
    BatchMarketEProcess,
    BettingCS,
    CalibrationEProcess,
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


def _log_loss(p: np.ndarray, y: np.ndarray, clip: float) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], clip, 1.0))


def referee(model, outcomes, odds=None, market_probs=None, alpha: float = 0.05, clip_p: float = 0.01,
            null: str = "power", max_changes: int = 0, periods=None, paths: bool = False, labels=None,
            batches=None) -> dict:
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
    `batches` (one label per row, for example the matchday or the kick-off date; a batch's rows consecutive) settles
    the events of a batch together, so every test stays valid however the results of one batch depend on each other
    (a common shock, weather, a refereeing directive). The information, profit and calibration tests then use one
    betting factor per batch, and the accuracy intervals use the batch means of the gain. It costs a little power.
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
    families = {"point": NullFamily.point, "power": NullFamily.power, "shin": NullFamily.shin, "robust": NullFamily.robust}
    if null not in families:
        raise ValueError(f"unknown null {null!r}; choose one of {sorted(families)}")
    p = p / p.sum(axis=1, keepdims=True)
    if odds is not None:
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
        ep = BatchMarketEProcess(alpha=alpha, null=fam)
        if o is not None:
            ep.run(p, y, batches, odds=o)
        else:
            ep.run(p, y, batches, market_probs=q)
    else:
        ep = MarketEProcess(alpha=alpha, null=fam, max_changes=max_changes if o is not None else 0)
        if o is not None:
            ep.run(p, y, odds=o, periods=periods if max_changes else None)
        else:
            ep.run(p, y, market_probs=q)
    out["information"] = ep.summary()

    if o is not None:
        kw = KellyWealthEProcess(alpha=alpha)
        kw.run(p, y, o, batches=batches)
        out["profit"] = kw.summary()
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

    if o is not None and len(fam.params) > 1:
        # Accuracy against every de-vig member at once (intersection-union test): "the model beats every member"
        # is false only if some fixed member is at least as good, and that member's own (1 - alpha) lower bound is
        # then <= 0 with probability >= 1 - alpha. So the smallest lower bound needs no multiplicity correction.
        qf = fam.probs(o)  # (G, n, K)
        ll_f = -np.log(np.clip(qf[:, np.arange(n), y], clip_p, 1.0))  # (G, n)
        g = ll_f - ll_model[None, :]
        gb = by_batch(g)
        exact = betting_cs_batch(gb / m, alpha=alpha) * m
        arows = [asymptotic_cs(row, alpha=alpha) for row in gb]
        alow = np.array([a["interval"][0] for a in arows])
        hard = int(np.argmin(g.mean(axis=1)))
        out["accuracy"]["vs_every_devig"] = {
            "members": len(fam.params),
            "smallest_gain": float(g.mean(axis=1).min()),
            "hardest_member": fam.members()[hard],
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
        out["paths"] = {"information": list(ep.path), "profit": list(kw.path) if o is not None else None}
    out["verdict"] = _verdict(out)
    return out


def _verdict(r: dict) -> str:
    a = r["alpha"]
    info, prof, acc = r["information"], r["profit"], r["accuracy"]
    lines = []
    lines.append(("information: YES" if info["rejected_at_alpha"] else "information: not shown")
                 + f" (anytime p {info['anytime_p']:.3g}, max e {math.exp(min(info['max_log_e'], 700)):.3g},"
                   + (f" model weight {info['lambda_posterior_mean']:.2f}," if "lambda_posterior_mean" in info else "")
                   + f" null {info['null_method']}"
                   + (f" with up to {info['null_max_changes']} switches" if info.get("null_max_changes") else "")
                   + (f", settled by {info['batches']} batches" if "batches" in info else "") + ")")
    if prof is not None:
        lines.append(("profit: YES" if prof["rejected_at_alpha"] else "profit: not shown")
                     + f" (anytime p {prof['anytime_p']:.3g} at the real odds, margin included)")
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
                  f" {max(100, math.ceil(25 * acc['gain_skewness'] ** 2))} events)")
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
        calline = (f"calibration: {cal['verdict']} (anytime p {cal['anytime_p']:.3g};"
                   f" the record supports tempering by {cal['beta_posterior_mean']:.2f})")
        flag = cal.get("outcome_flag")
        if flag is not None:
            calline += (f"; {flag.get('label', 'outcome ' + str(flag['outcome']))}: model {100 * flag['model_mean']:.1f}%"
                        f" on average, happened {100 * flag['observed']:.1f}%")
    lines.append(f"{word} (log-loss gain {acc['gain_log_loss']:+.5f}; {100 * (1 - a):.0f}% anytime CS exact [{lo:+.4f}, {hi:+.4f}],"
                 f" asymptotic [{alo:+.4f}, {ahi:+.4f}])")
    if fam is not None:
        lines.append(f"  against every one of {fam['members']} de-vig members: lower bound exact {fam['lower_exact']:+.4f},"
                     f" asymptotic {fam['lower_asymptotic']:+.4f}")
    if calline:
        lines.append(calline)
    return "\n".join(lines)
