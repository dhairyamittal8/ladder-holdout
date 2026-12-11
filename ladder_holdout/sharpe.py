"""Is a betting or trading strategy's Sharpe ratio real once you count every strategy you tried?

probabilistic_sharpe   P(true Sharpe > benchmark) given the observed Sharpe, track length, skewness and kurtosis
                       (Bailey and Lopez de Prado 2012). Betting returns are far from normal: backing favourites
                       gives negative skew and fat tails, where the normal-theory standard error overstates
                       confidence (longshot backing has positive skew and the error goes the other way).
deflated_sharpe        the same, with the benchmark raised to the Sharpe the best of N skill-less trials would
                       reach by luck (Bailey and Lopez de Prado 2014). This is the multiple-testing correction for
                       "I tried 200 staking rules and kept the best".
min_track_record       how many bets are needed before an observed Sharpe is significant.
pbo_cscv               probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey,
                       Borwein, Lopez de Prado and Zhu 2017): how often the in-sample winner is below the median
                       out of sample.

Sharpe ratios here are per period (per bet), not annualised.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ._special import norm_cdf, norm_ppf

EULER_GAMMA = 0.5772156649015329


def _moments(r) -> tuple[float, float, float, int]:
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 3:
        raise ValueError("need at least 3 returns")
    mu, sd = r.mean(), r.std(ddof=1)
    if sd == 0:
        raise ValueError("returns have zero variance")
    z = (r - mu) / r.std(ddof=0)
    return float(mu / sd), float((z**3).mean()), float((z**4).mean()), n


def _sr_se(sr: float, skew: float, kurt: float, n: int) -> float:
    return math.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr, 1e-12) / (n - 1))


def probabilistic_sharpe(returns, sr_benchmark: float = 0.0) -> float:
    sr, g3, g4, n = _moments(returns)
    return float(norm_cdf((sr - sr_benchmark) / _sr_se(sr, g3, g4, n)))


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """Expected maximum Sharpe of n_trials skill-less strategies whose Sharpe estimates have variance var_trial_sr."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    a = norm_ppf(1.0 - 1.0 / n_trials)
    b = norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_trial_sr) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


@dataclass(frozen=True)
class DSR:
    sharpe: float
    benchmark: float
    dsr: float
    n_trials: int
    n_obs: int
    skew: float
    kurt: float

    def text(self) -> str:
        return (f"Sharpe per bet {self.sharpe:+.4f} over {self.n_obs} bets (skew {self.skew:+.2f}, kurtosis {self.kurt:.2f}); "
                f"best-of-{self.n_trials} luck benchmark {self.benchmark:.4f}; deflated Sharpe ratio (P[true skill]) {self.dsr:.3f}")


def deflated_sharpe(returns, n_trials: int, var_trial_sr: float | None = None, trial_sharpes=None) -> DSR:
    """Deflated Sharpe ratio of the selected strategy's returns after n_trials were tried.

    Give either var_trial_sr or the Sharpe ratios of all trials (their variance is then estimated). With neither,
    the variance under the null of no skill, 1/(n-1), is used.
    """
    sr, g3, g4, n = _moments(returns)
    if var_trial_sr is None:
        var_trial_sr = float(np.var(trial_sharpes, ddof=1)) if trial_sharpes is not None else 1.0 / (n - 1)
    bench = expected_max_sharpe(n_trials, var_trial_sr)
    return DSR(sr, bench, float(norm_cdf((sr - bench) / _sr_se(sr, g3, g4, n))), n_trials, n, g3, g4)


def min_track_record(returns, sr_benchmark: float = 0.0, confidence: float = 0.95) -> float:
    """Number of observations needed for PSR >= confidence at the observed Sharpe (inf if not above benchmark)."""
    sr, g3, g4, _ = _moments(returns)
    if sr <= sr_benchmark:
        return math.inf
    z = norm_ppf(confidence)
    return 1.0 + (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr) * (z / (sr - sr_benchmark)) ** 2


@dataclass(frozen=True)
class PBO:
    pbo: float
    logits: np.ndarray
    is_perf: np.ndarray
    oos_perf: np.ndarray
    degradation_slope: float
    n_splits: int

    def text(self) -> str:
        return (f"probability of backtest overfitting {self.pbo:.3f} over {self.n_splits} CSCV splits; "
                f"OOS-vs-IS slope {self.degradation_slope:+.3f} (negative = in-sample winners fade out of sample)")


def pbo_cscv(returns_matrix, n_blocks: int = 16, metric: str = "sharpe", max_splits: int | None = None, seed: int = 0) -> PBO:
    """Probability of backtest overfitting by CSCV.

    returns_matrix: (T, N) per-period returns of N strategy variants over the same T periods (in time order).
    Rows are cut into n_blocks contiguous blocks; every half of the blocks serves once as the in-sample set.
    """
    R = np.asarray(returns_matrix, dtype=float)
    T, N = R.shape
    if n_blocks % 2 or n_blocks < 2 or T < n_blocks:
        raise ValueError("n_blocks must be even, >= 2 and <= number of rows")
    blocks = np.array_split(np.arange(T), n_blocks)
    # per-block sufficient statistics, so each split is O(N)
    cnt = np.array([len(b) for b in blocks], dtype=float)
    s1 = np.stack([R[b].sum(axis=0) for b in blocks])
    s2 = np.stack([(R[b] ** 2).sum(axis=0) for b in blocks])

    def perf(sel):
        n = cnt[sel].sum()
        m = s1[sel].sum(axis=0) / n
        if metric == "mean":
            return m
        v = np.maximum(s2[sel].sum(axis=0) / n - m * m, 1e-300)
        return m / np.sqrt(v)

    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    if max_splits is not None and len(combos) > max_splits:
        rng = np.random.default_rng(seed)
        combos = [combos[i] for i in rng.choice(len(combos), max_splits, replace=False)]
    logits, isp, oosp = [], [], []
    allb = np.arange(n_blocks)
    for c in combos:
        tr = np.array(c)
        te = np.setdiff1d(allb, tr)
        pi, po = perf(tr), perf(te)
        best = int(np.argmax(pi))
        rank = (po < po[best]).sum() + 0.5 * ((po == po[best]).sum() - 1) + 1  # 1..N, ties averaged
        omega = rank / (N + 1)
        logits.append(math.log(omega / (1 - omega)))
        isp.append(pi[best])
        oosp.append(po[best])
    logits, isp, oosp = np.array(logits), np.array(isp), np.array(oosp)
    slope = float(np.polyfit(isp, oosp, 1)[0]) if np.ptp(isp) > 0 else 0.0
    return PBO(float((logits <= 0).mean()), logits, isp, oosp, slope, len(combos))
