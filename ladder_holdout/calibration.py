"""Why does a forecast lose? CORP score decomposition and calibration tests.

For a proper score S (Brier or log), the mean score splits exactly into

    mean S(x, y) = MCB - DSC + UNC

UNC  uncertainty: the score of always forecasting the base rate (property of the data, not the forecaster)
DSC  discrimination: how much the optimally recalibrated forecast improves on the base rate (higher is better)
MCB  miscalibration: how much is lost by not being calibrated (lower is better, 0 = perfectly calibrated)

The recalibration is isotonic (pool-adjacent-violators), which is the CORP approach of Dimitriadis, Gneiting and
Jordan (2021, PNAS): consistent, optimally binned, reproducible, and needs no bin choice an analyst could tune.
For a bettor this is the whole story in three numbers: a model that loses to the market either knows less (lower
DSC) or knows the same but states it badly (higher MCB), and only the second is cheaply fixable.

Also here: reliability-diagram points with consistency bands (resampling under the hypothesis that the forecast is
calibrated) and a resampling test of calibration based on MCB.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def pav(x, y, w=None) -> np.ndarray:
    """Isotonic (non-decreasing in x) least-squares fit of y on x, returned in the original order.

    Tied x values are pooled first, so equal forecasts always get equal recalibrated values (CORP requirement).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    order = np.argsort(x, kind="mergesort")
    xs, ys, ws = x[order], y[order], w[order]
    # pool ties
    uniq, start = np.unique(xs, return_index=True)
    sw = np.add.reduceat(ws, start)
    sy = np.add.reduceat(ws * ys, start)
    counts = np.diff(np.append(start, len(xs)))
    # PAV on the tie-pooled blocks
    vals, wts, sizes = [], [], []
    for v, wt, c in zip(sy / sw, sw, counts):
        vals.append(v)
        wts.append(wt)
        sizes.append(c)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), sizes.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), sizes.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            sizes.append(c1 + c2)
    fitted_sorted = np.repeat(vals, sizes)
    out = np.empty_like(fitted_sorted)
    out[order] = fitted_sorted
    return out


def _score(p, y, kind: str) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if kind == "brier":
        return (p - y) ** 2
    if kind == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -(y * np.log(p) + (1 - y) * np.log1p(-p))
        # 0 * log 0 = 0 where the recalibrated value is exactly 0 or 1 and agrees with every outcome in its block
        return np.where(((p == 0) & (y == 0)) | ((p == 1) & (y == 1)), 0.0, s)
    raise ValueError("kind must be 'brier' or 'log'")


@dataclass(frozen=True)
class Decomposition:
    score: float
    mcb: float
    dsc: float
    unc: float
    kind: str
    n: int

    def text(self, name: str = "forecast") -> str:
        return (f"{name}: mean {self.kind} score {self.score:.5f} = MCB {self.mcb:.5f} - DSC {self.dsc:.5f} + UNC {self.unc:.5f}  (n={self.n})")


def corp_decomposition(x, y, kind: str = "brier", clip: float = 1e-6) -> Decomposition:
    """CORP decomposition of a binary probability forecast x for outcomes y in {0, 1}."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or not np.isin(y, (0.0, 1.0)).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("need forecasts in [0, 1] and 0/1 outcomes of equal length")
    xc = np.clip(x, clip, 1 - clip) if kind == "log" else x
    xhat = pav(x, y)
    base = np.full_like(y, y.mean())
    s, s_hat, s_ref = _score(xc, y, kind).mean(), _score(xhat, y, kind).mean(), _score(base, y, kind).mean()
    return Decomposition(float(s), float(s - s_hat), float(s_ref - s_hat), float(s_ref), kind, len(y))


def one_vs_rest(probs, outcomes):
    """Turn (n, K) probabilities and class outcomes into K binary (forecast, outcome) pairs, one per class."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    return [(probs[:, k], (outcomes == k).astype(float)) for k in range(probs.shape[1])]


@dataclass(frozen=True)
class CalibrationTest:
    mcb: float
    p_value: float
    reps: int

    def text(self) -> str:
        return f"calibration test: MCB {self.mcb:.5f}, p = {self.p_value:.4f} against 'forecast is calibrated' ({self.reps} resamples)"


def calibration_test(x, y, kind: str = "brier", reps: int = 1000, seed: int = 0) -> CalibrationTest:
    """Resampling test of H0: P(y = 1 | x) = x. Outcomes are redrawn from the forecast itself and MCB recomputed."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    obs = corp_decomposition(x, y, kind).mcb
    rng = np.random.default_rng(seed)
    sims = np.array([corp_decomposition(x, (rng.random(len(x)) < x).astype(float), kind).mcb for _ in range(reps)])
    return CalibrationTest(obs, float((1 + (sims >= obs).sum()) / (reps + 1)), reps)


def reliability_curve(x, y, reps: int = 300, level: float = 0.9, seed: int = 0) -> dict:
    """CORP reliability diagram: unique forecast values, their recalibrated (PAV) values, and a consistency band.

    The band is where the recalibrated curve would lie (pointwise, at `level`) if the forecast were calibrated.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    xs = x[order]
    fit = pav(x, y)[order]
    rng = np.random.default_rng(seed)
    sims = np.empty((reps, len(x)))
    for r in range(reps):
        ys = (rng.random(len(x)) < x).astype(float)
        sims[r] = pav(x, ys)[order]
    lo = np.quantile(sims, (1 - level) / 2, axis=0)
    hi = np.quantile(sims, 1 - (1 - level) / 2, axis=0)
    ux, first = np.unique(xs, return_index=True)
    return {"forecast": ux, "recalibrated": fit[first], "band_lo": lo[first], "band_hi": hi[first]}


def spiegelhalter_z(x, y) -> tuple[float, float]:
    """Spiegelhalter (1986) z-test of calibration for the Brier score. Returns (z, two-sided p)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    num = float(((y - x) * (1 - 2 * x)).sum())
    den = math.sqrt(float(((1 - 2 * x) ** 2 * x * (1 - x)).sum()))
    z = num / den
    return z, math.erfc(abs(z) / math.sqrt(2))
