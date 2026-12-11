"""Fixed-sample forecast comparison with dependence and data-snooping corrections.

The e-process in eprocess.py answers "has this one pre-committed model beaten the market yet?" at any time.
This module answers the classical batch questions an econometrics referee will ask about a finished backtest:

diebold_mariano        is model A's expected loss different from B's? HAC (Newey-West) variance with the
                       Harvey-Leybourne-Newbold small-sample correction.
reality_check / spa    after trying M models, does the *best* one really beat the benchmark, or is it the best
                       of M lucky draws? White (2000) Reality Check and Hansen (2005) Superior Predictive
                       Ability (consistent, lower and upper p-values), both via the stationary bootstrap.
model_confidence_set   which models are statistically indistinguishable from the best? Hansen, Lunde and
                       Nason (2011), T_max elimination rule.
stationary bootstrap   Politis and Romano (1994), with the automatic block length of Politis and White (2004)
                       as corrected by Patton, Politis and White (2009).

Everything is numpy-only. Losses are "lower is better"; a positive gain means the model beats the benchmark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._special import norm_sf, t_sf

# ---------------------------------------------------------------- long-run variance


def newey_west_lag(n: int) -> int:
    """Newey and West (1994) plug-in rule floor(4 (n/100)^(2/9))."""
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def long_run_variance(x, lag: int | None = None) -> float:
    """Bartlett-kernel HAC estimate of the long-run variance of a scalar series."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        raise ValueError("need at least 3 observations")
    lag = newey_west_lag(n) if lag is None else int(lag)
    e = x - x.mean()
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(e[k:] @ e[:-k]) / n
    return max(v, 1e-300)


# ---------------------------------------------------------------- Diebold-Mariano


@dataclass(frozen=True)
class DMResult:
    mean_diff: float  # mean of loss_a - loss_b (negative: A better)
    stat: float
    p_two_sided: float
    p_a_better: float  # one-sided p for H1: A has lower expected loss
    n: int
    lag: int

    def text(self) -> str:
        return (f"Diebold-Mariano (HLN-corrected, HAC lag {self.lag}): mean loss diff {self.mean_diff:+.5f}, stat {self.stat:+.3f}, "
                f"two-sided p {self.p_two_sided:.4f}, one-sided p (A better) {self.p_a_better:.4f}, n={self.n}")


def diebold_mariano(loss_a, loss_b, h: int = 1, lag: int | None = None, hln: bool = True) -> DMResult:
    """Diebold and Mariano (1995) test of equal predictive accuracy, with the HLN (1997) correction.

    h is the forecast horizon (1 for one-step-ahead, e.g. one match ahead). With hln=True the statistic is scaled
    by sqrt((n + 1 - 2h + h(h-1)/n) / n) and compared with Student t(n-1), which has much better size in small
    samples than the asymptotic normal.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    lag = max(h - 1, newey_west_lag(n)) if lag is None else int(lag)
    lrv = long_run_variance(d, lag)
    stat = float(d.mean() / math.sqrt(lrv / n))
    if hln:
        stat *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        p_less = 1.0 - t_sf(stat, n - 1)
        p_two = 2.0 * min(t_sf(stat, n - 1), p_less)
    else:
        p_less = 1.0 - float(norm_sf(stat))
        p_two = 2.0 * float(min(norm_sf(stat), p_less))
    return DMResult(float(d.mean()), stat, min(1.0, p_two), p_less, n, lag)


# ---------------------------------------------------------------- stationary bootstrap


def optimal_block_length(x) -> float:
    """Expected block length for the stationary bootstrap (Politis-White 2004, Patton-Politis-White 2009)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 10:
        return 1.0
    e = x - x.mean()
    kn = max(5, int(math.ceil(math.sqrt(math.log10(n)))))
    mmax = int(math.ceil(math.sqrt(n))) + kn
    bmax = math.ceil(min(3 * math.sqrt(n), n / 3))
    c = 2.0 * math.sqrt(math.log10(n) / n)
    g0 = float(e @ e) / n
    acf = np.array([float(e[k:] @ e[:-k]) / n / g0 for k in range(1, mmax + 1)])
    mhat = mmax
    for m in range(1, mmax - kn + 1):
        if np.all(np.abs(acf[m - 1 : m - 1 + kn]) < c):
            mhat = m
            break
    M = min(2 * mhat, mmax)
    ks = np.arange(-M, M + 1)
    gam = np.array([float(e[abs(k):] @ e[: n - abs(k)]) / n for k in ks])
    t = np.abs(ks) / M if M > 0 else np.zeros_like(ks, dtype=float)
    lam = np.where(t <= 0.5, 1.0, np.where(t <= 1.0, 2.0 * (1.0 - t), 0.0))
    G = float((lam * np.abs(ks) * gam).sum())
    g = float((lam * gam).sum())
    D = 2.0 * g * g
    if D <= 0 or G == 0:
        return 1.0
    b = (2.0 * G * G / D) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(b, 1.0), bmax))


def stationary_bootstrap_indices(n: int, reps: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """(reps, n) resampling indices: geometric block lengths with mean `mean_block`, wrapping around the end."""
    p = 1.0 / max(float(mean_block), 1.0)
    start = rng.integers(0, n, (reps, n))
    new = rng.random((reps, n)) < p
    new[:, 0] = True
    idx = np.empty((reps, n), dtype=np.int64)
    idx[:, 0] = start[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], start[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def _boot_means(x: np.ndarray, idx: np.ndarray, chunk: int = 200) -> np.ndarray:
    """Means of resampled columns: x (n, M), idx (B, n) -> (B, M). Chunked to bound memory."""
    out = np.empty((idx.shape[0], x.shape[1]))
    for s in range(0, idx.shape[0], chunk):
        out[s : s + chunk] = x[idx[s : s + chunk]].mean(axis=1)
    return out


# ---------------------------------------------------------------- Reality Check and SPA


@dataclass(frozen=True)
class SPAResult:
    best_model: int
    best_mean_gain: float
    stat: float
    p_consistent: float
    p_lower: float
    p_upper: float  # = White's Reality Check p-value applied to studentised gains
    p_reality_check: float  # White's original, non-studentised
    n_models: int
    block: float
    reps: int

    def text(self) -> str:
        return (f"Hansen SPA over {self.n_models} models (stationary bootstrap, mean block {self.block:.1f}, {self.reps} reps): "
                f"best model #{self.best_model} mean gain {self.best_mean_gain:+.5f}; p consistent {self.p_consistent:.4f}, "
                f"lower {self.p_lower:.4f}, upper {self.p_upper:.4f}; White Reality Check p {self.p_reality_check:.4f}")


def spa_test(bench_loss, model_losses, reps: int = 2000, block: float | None = None, seed: int = 0) -> SPAResult:
    """Hansen (2005) test of H0: no model beats the benchmark, i.e. max_k E[L_bench - L_k] <= 0.

    bench_loss: (n,); model_losses: (n, M). Rejecting H0 (small p) means at least one model has a real edge
    after accounting for the search over all M of them. Use p_consistent as the headline.
    """
    b = np.asarray(bench_loss, dtype=float)
    L = np.atleast_2d(np.asarray(model_losses, dtype=float))
    if L.shape[0] != len(b):
        L = L.T
    if L.shape[0] != len(b):
        raise ValueError("model_losses must be (n, M) with n = len(bench_loss)")
    n, M = L.shape
    d = b[:, None] - L  # gains, positive = model better
    dbar = d.mean(axis=0)
    block = optimal_block_length(d[:, int(np.argmax(dbar))]) if block is None else float(block)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, reps, block, rng)
    dstar = _boot_means(d, idx)  # (B, M)
    omega = np.sqrt(np.maximum(n * ((dstar - dbar) ** 2).mean(axis=0), 1e-300))
    sq = math.sqrt(n)
    T = max(0.0, float((sq * dbar / omega).max()))
    thr = -math.sqrt(2.0 * math.log(math.log(n))) if n > 15 else -np.inf
    # Hansen's recentring: Z* = dbar* - g(dbar), i.e. a shift of (dbar - g(dbar)) relative to dbar* - dbar.
    # g_u(x) = x (Reality Check), g_l(x) = max(x, 0), g_c(x) = x * 1{sqrt(n) x / omega >= -sqrt(2 log log n)}.
    # Clearly bad models are pushed far below zero and stop inflating the null distribution.
    shift_c = np.where(sq * dbar / omega >= thr, 0.0, dbar)
    shift_l = np.minimum(dbar, 0.0)
    pv = {}
    for name, mu in (("c", shift_c), ("l", shift_l), ("u", np.zeros(M))):
        Tb = np.maximum(0.0, (sq * (dstar - dbar + mu) / omega).max(axis=1))
        pv[name] = float((Tb >= T).mean())
    T_rc = float((sq * dbar).max())
    Tb_rc = (sq * (dstar - dbar)).max(axis=1)
    p_rc = float((Tb_rc >= T_rc).mean())
    k = int(np.argmax(sq * dbar / omega))
    return SPAResult(k, float(dbar[k]), T, pv["c"], pv["l"], pv["u"], p_rc, M, block, reps)


# ---------------------------------------------------------------- Model Confidence Set


@dataclass(frozen=True)
class MCSResult:
    included: list[int]
    pvalues: list[float]  # MCS p-value per model (a model is in the 1-alpha MCS iff its p-value >= alpha)
    elimination_order: list[int]
    alpha: float

    def text(self, names=None) -> str:
        nm = (lambda i: names[i]) if names is not None else (lambda i: f"#{i}")
        inc = ", ".join(nm(i) for i in self.included)
        return f"{int(100 * (1 - self.alpha))}% Model Confidence Set: {{{inc}}}; p-values " + ", ".join(f"{nm(i)}={p:.3f}" for i, p in enumerate(self.pvalues))


def model_confidence_set(losses, alpha: float = 0.1, reps: int = 2000, block: float | None = None, seed: int = 0) -> MCSResult:
    """Hansen, Lunde and Nason (2011) Model Confidence Set with the T_max statistic.

    losses: (n, M). Returns the set of models that cannot be distinguished from the best at level alpha.
    """
    L = np.asarray(losses, dtype=float)
    n, M = L.shape
    rng = np.random.default_rng(seed)
    if block is None:
        block = float(np.median([optimal_block_length(L[:, j] - L.mean(axis=1)) for j in range(M)]))
    idx = stationary_bootstrap_indices(n, reps, block, rng)
    Lbar = L.mean(axis=0)
    Lstar = _boot_means(L, idx)  # (B, M)
    alive = list(range(M))
    pvals = np.ones(M)
    order: list[int] = []
    running = 0.0
    while len(alive) > 1:  # eliminate all the way down; MCS p-values are running maxima of the step p-values
        a = np.array(alive)
        di = Lbar[a] - Lbar[a].mean()  # d_i. : loss relative to the average of the surviving models
        dstar = (Lstar[:, a] - Lstar[:, a].mean(axis=1, keepdims=True)) - di
        sd = np.sqrt(np.maximum((dstar**2).mean(axis=0), 1e-300))
        t = di / sd
        Tb = (dstar / sd).max(axis=1)
        running = max(running, float((Tb >= t.max()).mean()))
        worst = int(a[int(np.argmax(t))])
        pvals[worst] = running
        alive.remove(worst)
        order.append(worst)
    pvals[alive[0]] = 1.0
    included = [i for i in range(M) if pvals[i] >= alpha]
    return MCSResult(included, [float(x) for x in pvals], order, alpha)
