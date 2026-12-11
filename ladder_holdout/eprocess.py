"""Anytime-valid tests of "this model beats the market" (testing by betting).

The idea in one paragraph. Suppose the market is right: every outcome y_t is drawn from the market's fair
probabilities q_t. A bettor who stakes wealth at those fair odds on any belief r_t chosen *before* y_t is seen has
wealth W_t = prod_s r_s(y_s) / q_s(y_s), and under the null that product is a nonnegative martingale with
W_0 = 1. Ville's inequality then gives P(sup_t W_t >= 1/alpha) <= alpha: you may look at the evidence after every
match, stop whenever you like, and the false-positive rate is still at most alpha. Classical tests (t-test,
Diebold-Mariano) lose that guarantee the moment you peek; see experiments/peeking.py.

What this module adds on top of the textbook construction:

1. A *model-agnostic numerator*. The bettor's belief is r = lam * p_model + (1 - lam) * q, mixed over a grid of
   lam with a prior (a Bayesian or "universal portfolio" mixture). It never needs to know the right amount of trust
   in the model, and its log wealth is within O(log t) of the best fixed lam chosen in hindsight.
2. A *composite, margin-robust null*. Bookmaker odds carry a margin, and how you strip it (proportional, power,
   Shin, ...) is a modelling choice an analyst can quietly tune. Here the null is a whole family
   {q^theta : theta in Theta} of de-margined markets, and the denominator is the best of them in hindsight
   (universal inference, Wasserman, Ramdas and Balakrishnan 2020). The statistic is upper-bounded by the true-theta
   test martingale, so it is an e-process for every member of the family at once: rejecting means the model beat
   *every* de-margining in Theta, not just a convenient one.
   Two extensions widen the null further: NullFamily.union() (for example power and Shin together, see
   NullFamily.robust()), and max_changes=C, which lets the true member switch up to C times over the record (a
   bookmaker whose favourite-longshot shading drifts). The denominator is then the likelihood of the best member
   path with at most C switches, updated by one Viterbi step per event, and the statistic is bounded by the test
   martingale for the true path, so validity holds for every such path at once. Each extra switch costs power.
3. A *betting confidence sequence* for the mean per-event log-loss gain (Waudby-Smith and Ramdas 2023, hedged
   capital), valid uniformly over time.

The null family is exactly the grid you pass (a finite set); it is not silently extended to a continuum.
References are in the README. Research tooling, not betting advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ._special import logsumexp

# ---------------------------------------------------------------- de-margining ("de-vigging") families


def implied(odds) -> np.ndarray:
    o = np.asarray(odds, dtype=float)
    if (o <= 1.0).any():
        raise ValueError("decimal odds must be > 1")
    return 1.0 / o


def devig(odds, method: str = "multiplicative", param: float | None = None) -> np.ndarray:
    """Decimal odds (..., K) to fair probabilities (..., K) that sum to 1.

    multiplicative: pi / sum(pi)                                   (no parameter)
    power:          pi**theta / sum(pi**theta), theta = param       (theta > 1 shrinks longshots)
    shin:           Shin (1993) insider-trading model at insider share z = param, then renormalised
    additive:       pi - (sum(pi) - 1) / K, floored at 1e-9, renormalised
    """
    pi = implied(odds)
    s = pi.sum(axis=-1, keepdims=True)
    if method == "multiplicative":
        q = pi / s
    elif method == "power":
        theta = 1.0 if param is None else float(param)
        q = pi**theta
        q = q / q.sum(axis=-1, keepdims=True)
    elif method == "shin":
        z = 0.0 if param is None else float(param)
        if not 0.0 <= z < 1.0:
            raise ValueError("shin z must be in [0, 1)")
        q = (np.sqrt(z * z + 4.0 * (1.0 - z) * pi * pi / s) - z) / (2.0 * (1.0 - z))
        q = q / q.sum(axis=-1, keepdims=True)
    elif method == "additive":
        k = pi.shape[-1]
        q = np.maximum(pi - (s - 1.0) / k, 1e-9)
        q = q / q.sum(axis=-1, keepdims=True)
    else:
        raise ValueError(f"unknown method {method!r}")
    return q


def shin_z(odds, tol: float = 1e-12) -> np.ndarray:
    """The Shin insider share z that makes the unnormalised Shin probabilities sum to exactly 1, per row."""
    pi = np.atleast_2d(implied(odds))
    out = np.empty(len(pi))
    for i, row in enumerate(pi):
        s = row.sum()
        lo, hi = 0.0, 0.999
        f = lambda z: ((np.sqrt(z * z + 4 * (1 - z) * row * row / s) - z) / (2 * (1 - z))).sum() - 1.0  # noqa: E731, B023 (used at once, inside the loop)
        if f(lo) <= 0:
            out[i] = 0.0
            continue
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        out[i] = 0.5 * (lo + hi)
    return out


@dataclass(frozen=True)
class NullFamily:
    """A finite family of de-margined markets. The null hypothesis is: one fixed member is calibrated."""

    method: str = "multiplicative"
    params: tuple = (None,)

    @staticmethod
    def point() -> "NullFamily":
        return NullFamily("multiplicative", (None,))

    @staticmethod
    def power(lo: float = 0.85, hi: float = 1.25, n: int = 41) -> "NullFamily":
        return NullFamily("power", tuple(float(x) for x in np.linspace(lo, hi, n)))

    @staticmethod
    def shin(hi: float = 0.12, n: int = 25) -> "NullFamily":
        return NullFamily("shin", tuple(float(x) for x in np.linspace(0.0, hi, n)))

    @staticmethod
    def union(*families: "NullFamily") -> "NullFamily":
        """Every member of every family: the model must beat all of these de-vig methods at once.

        Universal inference stays valid for a union, because the denominator is still at least the likelihood of
        whichever member is true. Members are stored as (method, param) pairs.
        """
        members = []
        for f in families:
            members.extend(f.members())
        return NullFamily("union", tuple(members))

    @staticmethod
    def robust() -> "NullFamily":
        """Power and Shin de-vig families together (66 members), the default for the information test."""
        return NullFamily.union(NullFamily.power(), NullFamily.shin())

    def members(self) -> list:
        if self.method == "union":
            return [tuple(m) for m in self.params]
        return [(self.method, p) for p in self.params]

    def to_json(self) -> dict:
        return {"method": self.method, "params": [list(m) if self.method == "union" else m for m in self.params]}

    @staticmethod
    def from_json(d: dict) -> "NullFamily":
        if d["method"] == "union":
            return NullFamily("union", tuple((str(m), p) for m, p in d["params"]))
        return NullFamily(d["method"], tuple(d["params"]))

    def probs(self, odds) -> np.ndarray:
        """(G, ..., K) fair probabilities, one slice per family member."""
        return np.stack([devig(odds, m, p) for m, p in self.members()])


# ---------------------------------------------------------------- the market e-process


def _check_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.min() < 0 or not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError("probabilities must be non-negative and sum to 1")
    return p


@dataclass
class MarketEProcess:
    """Sequential "does this model beat the market?" test that stays valid under continuous monitoring.

    Feed events one at a time with update(). The model's probabilities must be fixed before the outcome is known
    (use ledger.PrecommitLedger to make that verifiable). Market input is either decimal odds (then the null
    family is used) or already-fair probabilities such as an exchange mid price (point null).

    reference    de-vig used for the market part of the bettor's belief: "multiplicative" (default), any devig()
                 method, or "plugin" (the null's best-fitting member so far, which is predictable). On simulated
                 leagues plugin and multiplicative had the same power, because the lambda mixture already adapts.

    e_value      current evidence against the null (1 = none; 20 = reject at alpha = 0.05)
    anytime_p    min(1, 1 / max e so far), a p-value valid at any stopping time
    lam_mean     posterior mean weight on the model inside the bettor's belief (0 = trust the market fully)
    """

    alpha: float = 0.05
    null: NullFamily = field(default_factory=NullFamily.point)
    lambdas: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, 41))
    prior: np.ndarray | None = None
    reference: str = "multiplicative"
    max_changes: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if int(self.max_changes) < 0:
            raise ValueError("max_changes must be >= 0")
        self.max_changes = int(self.max_changes)
        self.lambdas = np.asarray(self.lambdas, dtype=float)
        if self.lambdas.min() < 0 or self.lambdas.max() > 1:
            raise ValueError("lambdas must lie in [0, 1]")
        w = np.ones(len(self.lambdas)) if self.prior is None else np.asarray(self.prior, dtype=float)
        self._logw = np.log(w / w.sum())
        self._lognum = np.zeros(len(self.lambdas))
        # _V[c, g]: best null log-likelihood so far among member paths that use c switches and sit at member g now
        self._V = np.full((self.max_changes + 1, len(self.null.params)), -np.inf)
        self._V[0] = 0.0
        self._last_period = None
        self.t = 0
        self.log_e = 0.0
        self.max_log_e = 0.0
        self.path: list[float] = []

    # one event
    def update(self, p_model, y: int, odds=None, market_probs=None, period=None) -> float:
        """One event. With max_changes > 0, `period` (for example the season) restricts where the null member may
        switch: only at an event whose period differs from the previous event's. None allows a switch anywhere.
        Period labels must be known before the outcomes (a calendar, not a data-driven split)."""
        p = _check_probs(p_model)
        if (odds is None) == (market_probs is None):
            raise ValueError("give exactly one of odds or market_probs")
        y = int(y)
        if not 0 <= y < len(p):
            raise ValueError("outcome index out of range")
        if odds is not None:
            q_null = self.null.probs(odds)
            if self.reference == "plugin" and self.t > 0:
                q_ref = q_null[int(np.argmax(self._V.max(axis=0)))]  # best-fitting member so far: predictable
            else:
                q_ref = devig(odds, "multiplicative" if self.reference == "plugin" else self.reference)
        else:
            q_ref = _check_probs(market_probs)
            q_null = q_ref[None, :]
        return self._advance(p, y, q_null, q_ref, period)

    def _advance(self, p, y: int, q_null, q_ref, period=None) -> float:
        """One event from already-checked inputs: q_null (G, K) null members, q_ref (K,) the bettor's market part."""
        if q_ref.shape != p.shape:
            raise ValueError("model and market must have the same number of outcomes")
        r_y = self.lambdas * p[y] + (1.0 - self.lambdas) * q_ref[y]
        with np.errstate(divide="ignore"):
            self._lognum += np.log(r_y)
        can = period is None or self.t == 0 or period != self._last_period
        self._last_period = period
        self._step_den(np.log(np.maximum(q_null[:, y], 1e-300)), can)
        self.t += 1
        self.log_e = float(logsumexp(self._logw + self._lognum) - self._V.max())
        self.max_log_e = max(self.max_log_e, self.log_e)
        self.path.append(self.log_e)
        return self.log_e

    def run(self, p_model, y, odds=None, market_probs=None, periods=None) -> np.ndarray:
        """Feed a whole sequence (in time order). Returns the log e-value path. `periods`: see update()."""
        if (odds is None) == (market_probs is None):
            raise ValueError("give exactly one of odds or market_probs")
        y = np.asarray(y, dtype=int)
        if y.size == 0:
            return np.asarray(self.path)
        p = _check_probs(p_model)
        if p.ndim != 2 or len(y) != len(p) or y.min() < 0 or y.max() >= p.shape[1]:
            raise ValueError("need (n, K) model probabilities and n outcomes in range")
        n, idx = len(y), np.arange(len(y))
        plugin = odds is not None and self.reference == "plugin"
        if odds is not None:
            q_ref = devig(odds, "multiplicative" if plugin else self.reference)
            q_null = self.null.probs(odds)  # (G, n, K)
        else:
            q_ref = _check_probs(market_probs)
            q_null = q_ref[None]
        if q_ref.shape != p.shape:
            raise ValueError("model and market must have the same shape")
        ll = np.log(np.maximum(q_null[:, idx, y], 1e-300))  # (G, n)
        best_before = np.empty(n, dtype=int)  # the null's best member before each event (predictable)
        if self.max_changes == 0:
            den = self._V[0][:, None] + np.cumsum(ll, axis=1)
            den_max = den.max(axis=0)
            best_before[0] = int(np.argmax(self._V[0]))
            best_before[1:] = np.argmax(den[:, :-1], axis=0)
            self._V[0] = den[:, -1]
        else:
            den_max = np.empty(n)
            if periods is not None and len(periods) != n:
                raise ValueError("periods must have one label per event")
            for i in range(n):
                best_before[i] = int(np.argmax(self._V.max(axis=0)))
                per = None if periods is None else periods[i]
                can = per is None or self.t + i == 0 or per != self._last_period
                self._last_period = per
                self._step_den(ll[:, i], can)
                den_max[i] = self._V.max()
        q_ref_y = q_ref[idx, y]
        if plugin:
            use = np.ones(n, dtype=bool)
            if self.t == 0:
                use[0] = False  # nothing seen yet: start from proportional de-vig
            q_ref_y = np.where(use, np.exp(ll[best_before, idx]), q_ref_y)
        r_y = self.lambdas[:, None] * p[idx, y][None, :] + (1.0 - self.lambdas)[:, None] * q_ref_y[None, :]
        with np.errstate(divide="ignore"):
            num = self._lognum[:, None] + np.cumsum(np.log(r_y), axis=1)
        path = logsumexp(self._logw[:, None] + num, axis=0) - den_max
        self._lognum = num[:, -1].copy()
        self.t += n
        self.log_e = float(path[-1])
        self.max_log_e = max(self.max_log_e, float(path.max()))
        self.path.extend(path.tolist())
        return np.asarray(self.path)

    def _step_den(self, ll: np.ndarray, can_switch: bool = True) -> None:
        """One event of the null's best-path likelihood (a Viterbi step over members, at most max_changes switches)."""
        if self.max_changes == 0 or not can_switch:
            self._V += ll[None, :]
            return
        best = self._V.max(axis=1)
        switch = np.concatenate(([-np.inf], best[:-1]))[:, None]
        self._V = ll[None, :] + np.maximum(self._V, switch)

    @property
    def e_value(self) -> float:
        return math.exp(min(self.log_e, 700.0))

    @property
    def anytime_p(self) -> float:
        return min(1.0, math.exp(-self.max_log_e))

    @property
    def rejected(self) -> bool:
        return self.max_log_e >= math.log(1.0 / self.alpha)

    @property
    def lam_mean(self) -> float:
        post = self._logw + self._lognum
        post = np.exp(post - post.max())
        return float((post * self.lambdas).sum() / post.sum())

    @property
    def theta_hat(self):
        """The null family member that fits the outcomes best so far (the adversary's choice; with drift, its current
        member)."""
        return self.null.params[int(np.argmax(self._V.max(axis=0)))]

    def summary(self) -> dict:
        return {
            "events": self.t,
            "log_e": self.log_e,
            "e_value": self.e_value,
            "max_log_e": self.max_log_e,
            "anytime_p": self.anytime_p,
            "rejected_at_alpha": self.rejected,
            "alpha": self.alpha,
            "lambda_posterior_mean": self.lam_mean,
            "null_method": self.null.method,
            "null_size": len(self.null.params),
            "null_max_changes": self.max_changes,
            "null_best_member": self.theta_hat,
        }


# ---------------------------------------------------------------- is the model honest about its own confidence?
def batch_bounds(batches) -> np.ndarray:
    """Start index of each batch, for labels that must stay together (a matchday, a kick-off date).

    Rows of one batch must be consecutive; a label that comes back after another one is an error, because the
    rows would then not be in time order by batch.
    """
    b = np.asarray(batches)
    if b.ndim != 1 or len(b) == 0:
        raise ValueError("batches must be one label per event")
    change = np.flatnonzero(b[1:] != b[:-1]) + 1
    starts = np.concatenate(([0], change))
    labels = b[starts]
    if len(set(labels.tolist())) != len(labels):
        raise ValueError("each batch's rows must be consecutive (a batch label came back after another one)")
    return starts


@dataclass
class BatchMarketEProcess:
    """The information test, valid however the outcomes inside a batch depend on each other.

    MarketEProcess multiplies one betting factor per event, which is a test martingale only if, under the null, each
    outcome follows the market given everything before it, including the other results of the same matchday. Matches
    played at the same time can move together (weather, a refereeing directive, a common shock), and a model that
    leans the same way on every match of a day then gets false alarms (measured in experiments/matchday_dependence.py).

    Here a batch of m events gets one factor, 1 + c * D, where D = mean over the batch of (p_i(y_i) / q_i(y_i) - 1).
    Each term has mean 0 under the null member q whatever the dependence, so D does too; c runs from 0 up to
    c_max = 1 / (-min possible D), which keeps the factor non-negative and is known before the batch. A mixture over
    the share u = c / c_max is a test martingale for each null member; the reported evidence is the minimum over the
    null family's members (universal inference without a likelihood, so no model of the dependence is needed).
    For small edges the best c is about m times the single-event Kelly weight, so little power is lost when c_max
    does not bind. With one event per batch and the point null it is the lambda mixture of MarketEProcess.
    """

    alpha: float = 0.05
    null: NullFamily = field(default_factory=NullFamily.point)
    shares: np.ndarray = field(default_factory=lambda: np.linspace(0.025, 0.975, 39))

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.shares = np.asarray(self.shares, dtype=float)
        if self.shares.min() <= 0 or self.shares.max() >= 1:
            raise ValueError("shares must lie strictly between 0 and 1")
        self.t = 0
        self.batches = 0
        self.log_e = 0.0
        self.max_log_e = 0.0
        self.path: list[float] = []
        self._logW = None  # (G, U) log wealth per null member and share

    def run(self, p_model, y, batches, odds=None, market_probs=None) -> np.ndarray:
        """Whole batches in time order (call again with later batches). Returns the per-event log e path; inside a
        batch the value stays at the previous batch's until the batch is complete."""
        p = _check_probs(p_model)
        y = np.asarray(y, dtype=int)
        if p.ndim != 2 or len(p) != len(y) or (len(y) and (y.min() < 0 or y.max() >= p.shape[1])):
            raise ValueError("need (n, K) model probabilities and n outcomes in range")
        if len(y) == 0:
            return np.asarray(self.path)
        if (odds is None) == (market_probs is None):
            raise ValueError("give exactly one of odds or market_probs")
        q = self.null.probs(np.asarray(odds, float)) if odds is not None else _check_probs(market_probs)[None]
        if q.shape[1:] != p.shape:
            raise ValueError("model and market must have the same shape")
        if np.shape(batches) != (len(y),):
            raise ValueError("batches must be one label per event")
        starts = batch_bounds(batches)
        G, U = q.shape[0], len(self.shares)
        if self._logW is None:
            self._logW = np.zeros((G, U))
        elif self._logW.shape[0] != G:
            raise ValueError("keep to one kind of market input")
        ratio = p[None] / np.maximum(q, 1e-300)  # (G, n, K)
        idx = np.arange(len(y))
        delta_y = ratio[:, idx, y] - 1.0  # (G, n)
        delta_min = ratio.min(axis=2) - 1.0  # (G, n), the worst outcome for each event
        ends = np.concatenate((starts[1:], [len(y)]))
        logU = math.log(U)
        for a, b in zip(starts, ends):
            D = delta_y[:, a:b].mean(axis=1)  # (G,)
            Dmin = delta_min[:, a:b].mean(axis=1)
            cmax = 1.0 / np.maximum(-Dmin, 1e-12)
            cmax = np.minimum(cmax, 1e6)
            with np.errstate(divide="ignore"):
                self._logW += np.log(np.maximum(1.0 + self.shares[None, :] * (cmax * D)[:, None], 0.0))
            per_member = logsumexp(self._logW, axis=1) - logU
            self.log_e = float(per_member.min())
            self.max_log_e = max(self.max_log_e, self.log_e)
            prev = self.path[-1] if self.path else 0.0
            self.path.extend([prev] * (b - a - 1) + [self.log_e])
            self.batches += 1
        self.t += len(y)
        return np.asarray(self.path)

    @property
    def anytime_p(self) -> float:
        return min(1.0, math.exp(-self.max_log_e))

    @property
    def rejected(self) -> bool:
        return self.max_log_e >= math.log(1.0 / self.alpha)

    def summary(self) -> dict:
        return {"events": self.t, "batches": self.batches, "log_e": self.log_e, "max_log_e": self.max_log_e,
                "anytime_p": self.anytime_p, "rejected_at_alpha": self.rejected, "alpha": self.alpha,
                "null_method": self.null.method, "null_size": len(self.null.params),
                "note": "valid under any dependence between the outcomes of one batch"}


@dataclass
class CalibrationEProcess:
    """Anytime-valid test of "outcomes follow the model's own probabilities", aimed at over- and underconfidence.

    Null: y_t ~ p_t given the past. Each alternative tempers the forecast, p_beta proportional to p ** beta: beta < 1
    flattens it (the model was overconfident), beta > 1 sharpens it (underconfident). For each fixed beta,
    prod_t p_beta,t(y_t) / p_t(y_t) is a nonnegative martingale with mean 1 under the null, because p_beta,t is fixed
    once p_t is; the uniform mixture over the beta grid is one too, so Ville's inequality bounds the chance of ever
    reaching 1 / alpha. The posterior mean of beta is the tempering the record supports, a practical fix.

    A model can carry real information and still be overconfident; this test and MarketEProcess answer different
    questions. It needs no market.

    `shifts` (a grid of log-odds offsets, for example np.linspace(-0.4, 0.4, 9)) widens the alternative to
    p_beta,delta proportional to p ** beta * exp(delta_k), which also catches a model that is wrong about one outcome
    in particular (a football model that underrates draws). Outcome 0 is the reference (delta_0 = 0). Half the prior
    weight stays on the pure-tempering members, so the wider family costs at most a factor of 2 against a pure
    tempering alternative. The posterior-mean offsets are reported per outcome.
    """

    alpha: float = 0.05
    betas: np.ndarray = field(default_factory=lambda: np.round(np.linspace(0.5, 1.5, 21), 6))
    shifts: np.ndarray | None = None
    chunk: int = 2048

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.betas = np.asarray(self.betas, dtype=float)
        if self.betas.min() <= 0:
            raise ValueError("betas must be positive")
        if self.shifts is not None:
            self.shifts = np.asarray(self.shifts, dtype=float).ravel()
            if self.shifts.size == 0 or not np.isfinite(self.shifts).all():
                raise ValueError("shifts must be a non-empty grid of finite log-odds offsets")
        self._K: int | None = None
        self._beta = self.betas
        self._delta = None  # (G, K) once K is known
        self._logw = None
        self.t = 0
        self.log_e = 0.0
        self.max_log_e = 0.0
        self.path: list[float] = []
        self._psum = None
        self._ycount = None

    def _build(self, K: int) -> None:
        B = len(self.betas)
        if self.shifts is None:
            self._beta, self._delta = self.betas, np.zeros((B, K))
            prior = np.full(B, 1.0 / B)
        else:
            grids = np.meshgrid(*([self.shifts] * (K - 1)), indexing="ij")
            d = np.stack([g.ravel() for g in grids], axis=1)  # (M, K-1)
            d = np.unique(np.vstack([np.zeros((1, K - 1)), d]), axis=0)
            d = np.hstack([np.zeros((len(d), 1)), d])  # (M, K), outcome 0 is the reference
            zero = ~np.any(d != 0, axis=1)
            M = len(d)
            self._beta = np.repeat(self.betas, M)
            self._delta = np.tile(d, (B, 1))
            z = np.tile(zero, B)
            prior = np.where(z, 0.5 / z.sum(), 0.5 / max((~z).sum(), 1)) if (~z).any() else np.full(B, 1.0 / B)
        self._K = K
        self._logw = np.log(prior)
        self._psum = np.zeros(K)
        self._ycount = np.zeros(K)
        self._zero = ~np.any(self._delta != 0, axis=1)
        self._fsum = np.zeros((len(self._beta), K))

    def run(self, p_model, y, batches=None) -> np.ndarray:
        """Feed events in time order; returns the log e-value path.

        With `batches` (one label per event, a batch's rows consecutive) the test settles a batch at a time and stays
        valid however the outcomes of one batch depend on each other: for each alternative member the batch factor is
        1 + c * mean(p_alt(y) / p(y) - 1), with c up to the largest value that keeps it non-negative, mixed over
        shares of that value (as in BatchMarketEProcess) and then over members with the same prior. The suggested
        tempering and offsets still come from the per-event likelihood, as estimates; only the test changes.
        Keep to one mode per object.
        """
        y = np.asarray(y, dtype=int)
        if y.size == 0:
            return np.asarray(self.path)
        p = _check_probs(p_model)
        if p.ndim != 2 or len(p) != len(y) or y.min() < 0 or y.max() >= p.shape[1]:
            raise ValueError("need (n, K) model probabilities and n outcomes in range")
        mode = "batch" if batches is not None else "event"
        if getattr(self, "_mode", None) not in (None, mode):
            raise ValueError("keep to one way of feeding events (with batches or without)")
        self._mode = mode
        if self._K is None:
            self._build(p.shape[1])
        elif p.shape[1] != self._K:
            raise ValueError("number of outcomes changed between calls")
        if batches is not None:
            return self._run_batches(p, y, batches)
        self._psum += p.sum(axis=0)
        self._ycount += np.bincount(y, minlength=self._K)
        lp_all = np.log(np.clip(p, 1e-12, 1.0))  # (n, K)
        out = []
        for a in range(0, len(y), self.chunk):
            lp, yy = lp_all[a:a + self.chunk], y[a:a + self.chunk]
            idx = np.arange(len(yy))
            tl = self._beta[:, None, None] * lp[None] + self._delta[:, None, :]  # (G, n, K)
            lz = logsumexp(tl, axis=2)  # (G, n)
            ll = tl[:, idx, yy] - lz - lp[idx, yy][None]  # (G, n)
            self._fsum += np.exp(tl - lz[:, :, None]).sum(axis=1)  # each member's forecasts, summed
            cum = self._logw[:, None] + np.cumsum(ll, axis=1)
            out.append(logsumexp(cum, axis=0))
            self._logw = cum[:, -1]
        path = np.concatenate(out)
        self.t += len(y)
        self.log_e = float(path[-1])
        self.max_log_e = max(self.max_log_e, float(path.max()))
        self.path.extend(path.tolist())
        return np.asarray(self.path)

    def _run_batches(self, p, y, batches) -> np.ndarray:
        if np.shape(batches) != (len(y),):
            raise ValueError("batches must be one label per event")
        starts = batch_bounds(batches)
        ends = np.concatenate((starts[1:], [len(y)]))
        shares = np.linspace(0.025, 0.975, 39)
        if not hasattr(self, "_blogw"):
            self._prior = self._logw.copy()  # log prior weights, set by _build
            self._blogw = np.zeros((len(self._beta), len(shares)))
            self.batches = 0
        self._psum += p.sum(axis=0)
        self._ycount += np.bincount(y, minlength=self._K)
        lp_all = np.log(np.clip(p, 1e-12, 1.0))
        logU = math.log(len(shares))
        for a, b in zip(starts, ends):
            lp, yy = lp_all[a:b], y[a:b]
            idx = np.arange(len(yy))
            tl = self._beta[:, None, None] * lp[None] + self._delta[:, None, :]  # (G, m, K)
            lz = logsumexp(tl, axis=2)
            lr = tl - lz[:, :, None] - lp[None]  # log p_alt / p for every outcome
            ll = lr[:, idx, yy]
            self._fsum += np.exp(tl - lz[:, :, None]).sum(axis=1)
            self._logw += ll.sum(axis=1)  # per-event likelihood: estimates only
            D = np.expm1(ll).mean(axis=1)
            Dmin = np.expm1(lr.min(axis=2)).mean(axis=1)
            cmax = np.minimum(1.0 / np.maximum(-Dmin, 1e-12), 1e6)
            with np.errstate(divide="ignore"):
                self._blogw += np.log(np.maximum(1.0 + shares[None, :] * (cmax * D)[:, None], 0.0))
            self.log_e = float(logsumexp(self._blogw + self._prior[:, None]) - logU)
            self.max_log_e = max(self.max_log_e, self.log_e)
            prev = self.path[-1] if self.path else 0.0
            self.path.extend([prev] * (b - a - 1) + [self.log_e])
            self.batches += 1
        self.t += len(y)
        return np.asarray(self.path)

    def _posterior(self) -> np.ndarray:
        w = np.exp(self._logw - self._logw.max())
        return w / w.sum()

    @property
    def shift_means(self) -> np.ndarray | None:
        """Posterior-mean log-odds offset per outcome (outcome 0 is 0); None without shifts or before any event."""
        if self.shifts is None or self._logw is None:
            return None
        return self._posterior() @ self._delta

    @property
    def rejected(self) -> bool:
        return self.max_log_e >= math.log(1.0 / self.alpha)

    @property
    def anytime_p(self) -> float:
        return min(1.0, math.exp(-self.max_log_e))

    @property
    def beta_mean(self) -> float:
        if self._logw is None:
            return 1.0
        return float(self._posterior() @ self._beta)

    def summary(self) -> dict:
        b = self.beta_mean
        lean = "no evidence of miscalibration" if not self.rejected else ("overconfident" if b < 1 else "underconfident")
        out = {"events": self.t, "log_e": self.log_e, "max_log_e": self.max_log_e, "anytime_p": self.anytime_p,
               "rejected_at_alpha": self.rejected, "beta_posterior_mean": b, "verdict": lean,
               "note": "null: outcomes follow the model's own probabilities; beta < 1 means flatten them"}
        if getattr(self, "_mode", None) == "batch":
            out["batches"] = self.batches
            out["note"] += "; batch mode: valid under any dependence between the outcomes of one batch"
        if self._psum is not None and self.t:
            out["mean_model_prob"] = (self._psum / self.t).tolist()
            out["observed_rate"] = (self._ycount / self.t).tolist()
        sm = self.shift_means
        if sm is not None:
            out["shift_posterior_mean"] = sm.tolist()
            parts = []
            if self.rejected:
                # Does the record want more than tempering? Compare the posterior's forecasts with and without the
                # per-outcome offsets, and how strongly the data favour the offsets (a Bayes factor, prior odds 1).
                post, z = self._posterior(), self._zero
                full = post @ self._fsum / self.t
                temper = (post[z] / post[z].sum()) @ self._fsum[z] / self.t
                bf = float(np.exp(logsumexp(self._logw[~z]) - logsumexp(self._logw[z])))
                out["shift_bayes_factor"] = bf
                k = int(np.argmax(np.abs(full - temper)))
                gap = float(full[k] - temper[k])
                if bf >= 3 and abs(gap) >= 0.01:
                    out["outcome_flag"] = {"outcome": k, "model_mean": out["mean_model_prob"][k],
                                           "observed": out["observed_rate"][k],
                                           "direction": "underrated" if gap > 0 else "overrated"}
                if b < 0.95:
                    parts.append("overconfident")
                elif b > 1.05:
                    parts.append("underconfident")
                if "outcome_flag" in out:
                    f = out["outcome_flag"]
                    parts.append(f"{f['direction'][:-1]}s outcome {f['outcome']}")  # "underrates outcome 1"
                out["verdict"] = ", and ".join(parts) if parts else "miscalibrated"
        return out


#: the log-odds offsets the referee uses for two- and three-outcome markets (about -33% to +49% on the odds)
CALIBRATION_SHIFTS = np.round(np.linspace(-0.4, 0.4, 9), 6)


# ---------------------------------------------------------------- can a bettor actually make money? (margin included)


def kelly_fractions(belief, odds) -> np.ndarray:
    """Growth-optimal stakes (fractions of wealth) on mutually exclusive outcomes at decimal odds, cash kept aside.

    Classic exact solution (Kelly 1956; Smoczynski and Tomkins 2010): back outcomes in order of expected return
    belief * odds while it exceeds the reserve rate R = (1 - sum of backed beliefs) / (1 - sum of backed 1/odds).
    """
    r = np.asarray(belief, dtype=float)
    o = np.asarray(odds, dtype=float)
    order = np.argsort(-(r * o))
    backed: list[int] = []
    R = 1.0
    for k in order:
        if r[k] * o[k] <= R:
            break
        cand = backed + [k]
        den = 1.0 - (1.0 / o[cand]).sum()
        R_new = (1.0 - r[cand].sum()) / den if den > 0 else 0.0
        backed = cand
        R = R_new
        if den <= 0:
            break
    b = np.zeros_like(r)
    for k in backed:
        b[k] = max(r[k] - R / o[k], 0.0)
    return b


def kelly_fractions_batch(belief, odds) -> np.ndarray:
    """kelly_fractions for many events at once: belief and odds are (n, K); returns (n, K) stakes.

    The same greedy rule, run as a loop over the K sorted positions with all events in parallel."""
    r = np.asarray(belief, dtype=float)
    o = np.asarray(odds, dtype=float)
    n, k = r.shape
    order = np.argsort(-(r * o), axis=1, kind="stable")
    rs = np.take_along_axis(r, order, axis=1)
    os_ = np.take_along_axis(o, order, axis=1)
    R = np.ones(n)
    active = np.ones(n, dtype=bool)
    nback = np.zeros(n, dtype=int)
    cr, ci = np.zeros(n), np.zeros(n)
    for j in range(k):
        go = active & (rs[:, j] * os_[:, j] > R)
        cr = np.where(go, cr + rs[:, j], cr)
        ci = np.where(go, ci + 1.0 / os_[:, j], ci)
        den = 1.0 - ci
        with np.errstate(divide="ignore", invalid="ignore"):
            rnew = np.where(den > 0, (1.0 - cr) / np.where(den > 0, den, 1.0), 0.0)
        R = np.where(go, rnew, R)
        nback = np.where(go, j + 1, nback)
        active = go & (den > 0)
    bs = np.where(np.arange(k)[None, :] < nback[:, None], np.maximum(rs - R[:, None] / os_, 0.0), 0.0)
    b = np.empty_like(bs)
    np.put_along_axis(b, order, bs, axis=1)
    return b


@dataclass
class ClosingLineEProcess:
    """Does the market move towards the model? An anytime-valid closing-line-value test.

    Professional bettors judge a model by closing line value (CLV): whether the price moves its way between the
    moment it bets and kick-off. It needs no results, so it reacts far faster than any test on outcomes. Null: the
    market's fair price is a martingale between the two times, E[q_close | everything at the open] = q_open (an
    efficient market). For event i the model's lean is s_i = (p_i - q_open,i) / max_k |p_ik - q_open,ik| in [-1, 1]^K,
    fixed at the open, and the move is x_i = s_i . (q_close,i - q_open,i), which has mean 0 under the null. Wherever
    the close lands in the simplex, x_i >= m_i = min_k s_ik - s_i . q_open,i, known at the open; so 1 + c x_i >= 0 for
    c <= c_max = 1 / -m_i. A batch of events (one per batch by default) gets 1 + u c_max mean(x), with c_max from the
    batch's mean m, which is valid however the moves inside a batch depend on each other; the mixture over shares u
    in (0, 1) is a test martingale and Ville's inequality bounds the chance of ever reaching 1/alpha. A payoff that
    is linear in the closing price is the only kind whose mean the null fixes, so c_max is as far as one can bet.

    It answers a different question from MarketEProcess: a model can predict where the price goes (and so get better
    prices than the close) without the close being beatable, and the null can fail because of predictable drift in
    the market (favourites shortening every week) rather than skill; the summary reports the average move either way.
    """

    alpha: float = 0.05
    shares: np.ndarray = field(default_factory=lambda: np.linspace(0.025, 0.975, 39))

    def __post_init__(self) -> None:
        self.shares = np.asarray(self.shares, dtype=float)
        if self.shares.min() <= 0 or self.shares.max() >= 1:
            raise ValueError("shares must lie strictly between 0 and 1")
        self._logw = np.zeros(len(self.shares))
        self.t = 0
        self.batches = 0
        self.log_e = 0.0
        self.max_log_e = 0.0
        self.path: list[float] = []
        self._x: list[float] = []
        self._fav_clv: list[float] = []
        self.cs = BettingCS(alpha=self.alpha, lo=-2.0, hi=2.0)

    @staticmethod
    def moves(p_model, q_open, q_close, worst: bool = False):
        """x_i, the move of the fair price in the direction of the model's lean (positive = towards the model).
        With worst=True also m_i, the smallest x_i any closing price could give (known at the open)."""
        p, qo, qc = _check_probs(p_model), _check_probs(q_open), _check_probs(q_close)
        if not p.shape == qo.shape == qc.shape or p.ndim != 2:
            raise ValueError("model, opening and closing prices must all be (n, K)")
        d = p - qo
        scale = np.abs(d).max(axis=1, keepdims=True)
        s = np.divide(d, scale, out=np.zeros_like(d), where=scale > 0)
        x = (s * (qc - qo)).sum(axis=1)
        return (x, s.min(axis=1) - (s * qo).sum(axis=1)) if worst else x

    def run(self, p_model, q_open, q_close, batches=None) -> np.ndarray:
        """Feed events in time order (fair opening and closing prices, e.g. de-vigged odds). Returns the log e path."""
        x, mw = self.moves(p_model, q_open, q_close, worst=True)
        p, qo, qc = np.asarray(p_model, float), np.asarray(q_open, float), np.asarray(q_close, float)
        k = np.argmax(p / np.maximum(qo, 1e-12), axis=1)  # the outcome the model likes most against the market
        idx = np.arange(len(x))
        self._fav_clv.extend((qc[idx, k] / np.maximum(qo[idx, k], 1e-12) - 1.0).tolist())
        if batches is None:
            starts = np.arange(len(x))
        else:
            if np.shape(batches) != (len(x),):
                raise ValueError("batches must be one label per event")
            starts = batch_bounds(batches)
        ends = np.concatenate((starts[1:], [len(x)]))
        logL = math.log(len(self.shares))
        for a, b in zip(starts, ends):
            m = float(x[a:b].mean())
            cmax = min(1.0 / max(-float(mw[a:b].mean()), 1e-12), 1e6)
            with np.errstate(divide="ignore"):
                self._logw += np.log(np.maximum(1.0 + self.shares * cmax * m, 0.0))
            self.cs.update(m)
            self.log_e = float(logsumexp(self._logw) - logL)
            self.max_log_e = max(self.max_log_e, self.log_e)
            prev = self.path[-1] if self.path else 0.0
            self.path.extend([prev] * (b - a - 1) + [self.log_e])
            self.batches += 1
        self.t += len(x)
        self._x.extend(x.tolist())
        return np.asarray(self.path)

    @property
    def anytime_p(self) -> float:
        return min(1.0, math.exp(-self.max_log_e))

    @property
    def rejected(self) -> bool:
        return self.max_log_e >= math.log(1.0 / self.alpha)

    def summary(self) -> dict:
        x = np.asarray(self._x)
        lo, hi = self.cs.interval
        return {"events": self.t, "batches": self.batches, "log_e": self.log_e, "max_log_e": self.max_log_e,
                "anytime_p": self.anytime_p, "rejected_at_alpha": self.rejected, "alpha": self.alpha,
                "mean_move_towards_model": float(x.mean()) if x.size else 0.0,
                "move_cs": [lo, hi], "share_moving_towards_model": float((x > 0).mean()) if x.size else 0.0,
                "mean_clv_top_pick": float(np.mean(self._fav_clv)) if self._fav_clv else 0.0,
                "note": "null: the fair price is a martingale from forecast time to the close; needs no results"}


@dataclass
class KellyWealthEProcess:
    """Anytime-valid test of "this model can make money at the odds actually on offer" (margin included).

    Null: at every event, no outcome has positive expected value at the quoted odds, i.e. q_k * odds_k <= 1 for
    the true probabilities q. Under that null the wealth of any bettor who stakes a fraction of current wealth
    chosen before the outcome is a nonnegative supermartingale, so Ville's inequality applies to the mixture over
    bettors below. The bettors stake Kelly fractions (scaled by `kelly_scale`) for beliefs
    lam * p_model + (1 - lam) * q_ref, mixed uniformly over (lam, scale).

    Unlike MarketEProcess (information beyond the fair market), this one has to beat the bookmaker's margin, which
    is what matters to anyone who would bet. It is the stricter of the two.
    """

    alpha: float = 0.05
    lambdas: np.ndarray = field(default_factory=lambda: np.linspace(0.1, 1.0, 10))
    kelly_scale: tuple = (0.25, 0.5, 1.0)
    reference: str = "multiplicative"

    def __post_init__(self) -> None:
        self._grid = [(float(l), float(c)) for l in np.asarray(self.lambdas, float) for c in self.kelly_scale]
        self._logw = np.zeros(len(self._grid))
        self._mode: str | None = None
        self.batches = 0
        self.t = 0
        self.log_e = 0.0
        self.max_log_e = 0.0
        self.path: list[float] = []

    def _set_mode(self, mode: str) -> None:
        if self._mode is None:
            self._mode = mode
        elif self._mode != mode:
            raise ValueError("keep to one way of feeding events (with batches or without)")

    def update(self, p_model, y: int, odds) -> float:
        self._set_mode("event")
        p = _check_probs(p_model)
        o = np.asarray(odds, dtype=float)
        q = devig(o, self.reference)
        y = int(y)
        cache: dict[float, tuple[float, float]] = {}
        for j, (lam, c) in enumerate(self._grid):
            if lam not in cache:
                b = kelly_fractions(lam * p + (1 - lam) * q, o)
                cache[lam] = (float(b.sum()), float(b[y] * o[y]))
            staked, payout = cache[lam]
            self._logw[j] += math.log(max(1.0 - c * staked + c * payout, 1e-300))
        self.t += 1
        self.log_e = float(logsumexp(self._logw) - math.log(len(self._grid)))
        self.max_log_e = max(self.max_log_e, self.log_e)
        self.path.append(self.log_e)
        return self.log_e

    def run(self, p_model, y, odds, batches=None) -> np.ndarray:
        """Feed events in time order (vectorised; same numbers as calling update() for each event).

        With `batches` (one label per event, rows of a batch consecutive) the events of a batch are settled together
        and the test stays valid however their results depend on each other: each bettor's batch factor is
        1 + c * (mean net return of the batch's full-Kelly bets), with c up to the largest value that can never lose
        the whole bankroll, mixed over shares of that value (as in BatchMarketEProcess). Keep to one mode per object.
        """
        y = np.asarray(y, dtype=int)
        if y.size == 0:
            return np.asarray(self.path)
        p = _check_probs(p_model)
        o = np.asarray(odds, dtype=float)
        if p.ndim != 2 or o.shape != p.shape or len(y) != len(p) or y.min() < 0 or y.max() >= p.shape[1]:
            raise ValueError("need (n, K) model probabilities and odds and n outcomes in range")
        q = devig(o, self.reference)
        self._set_mode("batch" if batches is not None else "event")
        if batches is not None:
            return self._run_batches(p, y, o, q, batches)
        idx = np.arange(len(y))
        steps = np.empty((len(self._grid), len(y)))
        cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for j, (lam, c) in enumerate(self._grid):
            if lam not in cache:
                b = kelly_fractions_batch(lam * p + (1 - lam) * q, o)
                cache[lam] = (b.sum(axis=1), b[idx, y] * o[idx, y])
            staked, payout = cache[lam]
            steps[j] = np.log(np.maximum(1.0 - c * staked + c * payout, 1e-300))
        cum = self._logw[:, None] + np.cumsum(steps, axis=1)
        path = logsumexp(cum, axis=0) - math.log(len(self._grid))
        self._logw = cum[:, -1].copy()
        self.t += len(y)
        self.log_e = float(path[-1])
        self.max_log_e = max(self.max_log_e, float(path.max()))
        self.path.extend(path.tolist())
        return np.asarray(self.path)

    def _run_batches(self, p, y, o, q, batches) -> np.ndarray:
        if np.shape(batches) != (len(y),):
            raise ValueError("batches must be one label per event")
        starts = batch_bounds(batches)
        lams, shares = np.asarray(self.lambdas, float), np.linspace(0.025, 0.975, 39)
        if not hasattr(self, "_blogw"):
            self._blogw = np.zeros((len(lams), len(shares)))
        idx = np.arange(len(y))
        net_y = np.empty((len(lams), len(y)))
        net_min = np.empty((len(lams), len(y)))
        for j, lam in enumerate(lams):
            b = kelly_fractions_batch(lam * p + (1 - lam) * q, o)
            net = b * o - b.sum(axis=1, keepdims=True)  # (n, K): net return of the full-Kelly bet if k wins
            net_y[j], net_min[j] = net[idx, y], net.min(axis=1)
        ends = np.concatenate((starts[1:], [len(y)]))
        norm = math.log(self._blogw.size)
        for a, b_ in zip(starts, ends):
            D, Dmin = net_y[:, a:b_].mean(axis=1), net_min[:, a:b_].mean(axis=1)
            cmax = np.minimum(1.0 / np.maximum(-Dmin, 1e-12), 1e6)
            with np.errstate(divide="ignore"):
                self._blogw += np.log(np.maximum(1.0 + shares[None, :] * (cmax * D)[:, None], 0.0))
            self.log_e = float(logsumexp(self._blogw) - norm)
            self.max_log_e = max(self.max_log_e, self.log_e)
            prev = self.path[-1] if self.path else 0.0
            self.path.extend([prev] * (b_ - a - 1) + [self.log_e])
            self.batches += 1
        self.t += len(y)
        return np.asarray(self.path)

    @property
    def rejected(self) -> bool:
        return self.max_log_e >= math.log(1.0 / self.alpha)

    @property
    def anytime_p(self) -> float:
        return min(1.0, math.exp(-self.max_log_e))

    def summary(self) -> dict:
        if self._mode == "batch":
            return {"events": self.t, "batches": self.batches, "log_e": self.log_e, "max_log_e": self.max_log_e,
                    "anytime_p": self.anytime_p, "rejected_at_alpha": self.rejected,
                    "note": "batch mode: valid under any dependence between the results of one batch"}
        best = int(np.argmax(self._logw))
        return {"events": self.t, "log_e": self.log_e, "max_log_e": self.max_log_e, "anytime_p": self.anytime_p,
                "rejected_at_alpha": self.rejected, "best_bettor": {"lambda": self._grid[best][0], "kelly_scale": self._grid[best][1],
                                                                    "log_wealth": float(self._logw[best])}}


# ---------------------------------------------------------------- bet-log e-process


def bet_log_eprocess(won, close_prob, deltas=None, one_sided: bool = True, alpha: float = 0.05) -> dict:
    """Anytime-valid test that a bettor's picks win more often than the closing market says.

    Null: bet t wins with probability close_prob[t] (the de-margined closing price), independently given the past.
    Alternative family: win probability sigmoid(logit(close_prob) + delta), mixed uniformly over a grid of delta
    (delta > 0 only when one_sided). Returns the log e-value path and summary numbers.
    """
    w = np.asarray(won, dtype=float)
    q = np.asarray(close_prob, dtype=float)
    if w.size == 0:
        raise ValueError("need at least one bet")
    if len(w) != len(q) or not np.isin(w, (0.0, 1.0)).all() or (q <= 0).any() or (q >= 1).any():
        raise ValueError("need 0/1 outcomes and close_prob strictly inside (0, 1), equal length")
    if deltas is None:
        deltas = np.linspace(0.025, 1.0, 40) if one_sided else np.concatenate([-np.linspace(0.025, 1.0, 40)[::-1], np.linspace(0.025, 1.0, 40)])
    deltas = np.asarray(deltas, dtype=float)
    lq = np.log(q) - np.log1p(-q)
    r = 1.0 / (1.0 + np.exp(-(lq[None, :] + deltas[:, None])))  # (D, n)
    step = np.where(w[None, :] == 1, np.log(r) - np.log(q)[None, :], np.log1p(-r) - np.log1p(-q)[None, :])
    cum = np.cumsum(step, axis=1)
    path = logsumexp(cum - math.log(len(deltas)), axis=0)
    mx = float(np.maximum.accumulate(np.concatenate([[0.0], path]))[-1])
    post = cum[:, -1] - cum[:, -1].max()
    post = np.exp(post) / np.exp(post).sum()
    return {
        "n": int(len(w)),
        "log_e_path": path,
        "log_e": float(path[-1]),
        "max_log_e": mx,
        "anytime_p": min(1.0, math.exp(-mx)),
        "rejected_at_alpha": mx >= math.log(1 / alpha),
        "delta_posterior_mean": float((post * deltas).sum()),
        "observed_minus_expected_wins": float(w.sum() - q.sum()),
    }


# ---------------------------------------------------------------- betting confidence sequence


@dataclass
class BettingCS:
    """Time-uniform confidence sequence for the mean of bounded observations (hedged-capital betting CS).

    Observations must lie in [lo, hi]. After every update, `interval` holds a (1 - alpha) interval that covers the
    true mean simultaneously for all times with probability >= 1 - alpha (Waudby-Smith and Ramdas 2023, Thm. 3,
    with the predictable plug-in bet and c = 1/2). Running intersection is used, which keeps validity.

    The guarantee is for a mean that stays the same over time. If the conditional mean drifts, the running intersection
    can come up empty; `empty` is then set (read it as "no constant mean fits these data") and `interval` keeps the
    last non-empty interval, which contains the empty set and so never claims more than the data support.
    """

    alpha: float = 0.05
    lo: float = -1.0
    hi: float = 1.0
    grid: int = 10000
    c: float = 0.5

    def __post_init__(self) -> None:
        if self.hi <= self.lo:
            raise ValueError("need lo < hi")
        self._m = np.linspace(0.0, 1.0, self.grid + 2)[1:-1]
        self._lkp = np.zeros(self.grid)
        self._lkm = np.zeros(self.grid)
        self._t = 0
        self._sum = 0.0
        self._mu = 0.5
        self._ss = 0.25
        self._l, self._u = 0.0, 1.0
        self._thr = math.log(1.0 / self.alpha)
        self._a, self._b = 0, self.grid  # active window of the grid (see betting_cs_batch)
        self.empty = False

    def update(self, x: float) -> tuple[float, float]:
        z = (float(x) - self.lo) / (self.hi - self.lo)
        if not -1e-12 <= z <= 1 + 1e-12:
            raise ValueError("observation outside [lo, hi]")
        z = min(max(z, 0.0), 1.0)
        self._t += 1
        t = self._t
        sig2 = self._ss / t  # predictable variance estimate (uses data before x)
        lam = math.sqrt(2.0 * math.log(2.0 / self.alpha) / (sig2 * t * math.log(t + 1.0)))
        a, b = self._a, self._b
        m = self._m[a:b]
        lp = np.minimum(lam, self.c / m)
        lm = np.minimum(lam, self.c / (1.0 - m))
        self._lkp[a:b] += np.log1p(lp * (z - m))
        self._lkm[a:b] += np.log1p(-lm * (z - m))
        logk = np.logaddexp(self._lkp[a:b], self._lkm[a:b]) + math.log(0.5)
        inside = a + np.flatnonzero(logk < self._thr)
        if inside.size:
            # the set of means not yet rejected is an interval; widen to the neighbouring grid points so the
            # reported interval contains the exact one (grid rounding must never make the interval too narrow)
            i0, i1 = int(inside[0]), int(inside[-1])
            l = float(self._m[i0 - 1]) if i0 > 0 else 0.0
            u = float(self._m[i1 + 1]) if i1 < self.grid - 1 else 1.0
            l, u = max(self._l, l), min(self._u, u)
            if l <= u:
                self._l, self._u = l, u
            else:
                # The new interval misses everything reported so far: no single constant mean fits the data (the gain
                # changed over time). Keep the last interval, which still contains the empty intersection, and flag it.
                self.empty = True
        else:
            self.empty = True
        self._a = max(0, int(np.searchsorted(self._m, self._l, side="left")) - 1)
        self._b = min(self.grid, int(np.searchsorted(self._m, self._u, side="right")) + 1)
        # update the plug-in mean and variance *after* the bet
        self._sum += z
        self._mu = (0.5 + self._sum) / (t + 1)
        self._ss += (z - self._mu) ** 2
        return self.interval

    @property
    def interval(self) -> tuple[float, float]:
        s = self.hi - self.lo
        return (self.lo + s * self._l, self.lo + s * self._u)

    @property
    def n(self) -> int:
        return self._t


def betting_cs_batch(x, alpha: float = 0.05, lo: float = -1.0, hi: float = 1.0, grid: int = 2000, c: float = 0.5) -> np.ndarray:
    """BettingCS run on G sequences at once: x is (G, n) in [lo, hi]. Returns the final (G, 2) intervals.

    Identical construction to BettingCS (predictable plug-in bet, running intersection, endpoints rounded outward),
    vectorised over rows; a coarser default grid only makes each interval slightly wider, never narrower.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    z = (x - lo) / (hi - lo)
    if z.min() < -1e-12 or z.max() > 1 + 1e-12:
        raise ValueError("observation outside [lo, hi]")
    z = np.clip(z, 0.0, 1.0)
    g_rows, n = z.shape
    m = np.linspace(0.0, 1.0, grid + 2)[1:-1]
    lkp = np.zeros((g_rows, grid))
    lkm = np.zeros((g_rows, grid))
    s = np.zeros(g_rows)
    mu = np.full(g_rows, 0.5)
    ss = np.full(g_rows, 0.25)
    lcur, ucur = np.zeros(g_rows), np.ones(g_rows)
    thr = math.log(1.0 / alpha)
    cap_p, cap_m = c / m, c / (1.0 - m)
    # Grid points outside the running intersection can never be reported again (the intersection only shrinks), so
    # only the window [lowest current lower end - 1, highest current upper end + 1] across rows is updated. The
    # result is identical to updating the whole grid, because the rejection set is an interval and the endpoints
    # outside the window only ever enter through max(lcur, .) and min(ucur, .).
    a, b = 0, grid
    for t in range(1, n + 1):
        zt = z[:, t - 1]
        lam = np.sqrt(2.0 * math.log(2.0 / alpha) / ((ss / t) * t * math.log(t + 1.0)))
        mw = m[a:b]
        lp = np.minimum(lam[:, None], cap_p[None, a:b])
        lm = np.minimum(lam[:, None], cap_m[None, a:b])
        d = zt[:, None] - mw[None, :]
        lkp[:, a:b] += np.log1p(lp * d)
        lkm[:, a:b] += np.log1p(-lm * d)
        inside = (np.logaddexp(lkp[:, a:b], lkm[:, a:b]) + math.log(0.5)) < thr
        any_in = inside.any(axis=1)
        w = b - a
        i0 = a + np.where(any_in, inside.argmax(axis=1), 0)
        i1 = a + np.where(any_in, w - 1 - inside[:, ::-1].argmax(axis=1), w - 1)
        lnew = np.where(i0 > 0, m[np.maximum(i0 - 1, 0)], 0.0)
        unew = np.where(i1 < grid - 1, m[np.minimum(i1 + 1, grid - 1)], 1.0)
        lnext, unext = np.maximum(lcur, lnew), np.minimum(ucur, unew)
        ok = any_in & (lnext <= unext)  # an empty intersection keeps the last interval, as in BettingCS
        lcur = np.where(ok, lnext, lcur)
        ucur = np.where(ok, unext, ucur)
        s += zt
        mu = (0.5 + s) / (t + 1)
        ss += (zt - mu) ** 2
        a = max(0, int(np.searchsorted(m, lcur.min(), side="left")) - 1)
        b = min(grid, int(np.searchsorted(m, ucur.max(), side="right")) + 1)
    span = hi - lo
    return np.stack([lo + span * lcur, lo + span * ucur], axis=1)


# ---------------------------------------------------------------- asymptotic confidence sequence


CLT_MIN_N = 100


def asymptotic_cs(x, alpha: float = 0.05, t_opt: int | None = None) -> dict:
    """Asymptotic confidence sequence for a mean (Waudby-Smith, Arnold, Wu, Wang and Ramdas, Ann. Statist. 2024).

    The time-uniform analogue of a CLT interval: mu_hat_t +- sigma_hat_t * sqrt(2 (t rho^2 + 1) / (t^2 rho^2)
    * log(sqrt(t rho^2 + 1) / alpha)), from a Gaussian (Robbins) mixture. It needs no bounds on the data, adapts
    to the variance and is much tighter than a bounded betting CS when observations are concentrated, at the price
    of being valid only asymptotically (the coverage error vanishes as t grows, uniformly over time).
    rho is tuned so the width is smallest at t_opt (default: the final sample size).
    Returns the path of lower and upper bounds, the final interval and "clt_ok", a check that the sample is big
    enough for the normal approximation to be trusted: at least CLT_MIN_N observations, some spread, and Cochran's
    rule n >= 25 * skewness^2. Without it, rare large values that have not shown up yet make the interval far too
    narrow (see experiments/validity_audit.py); with it, the miss rate stayed under alpha in every case we tried.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("need at least two observations")
    t = np.arange(1, n + 1)
    mean = np.cumsum(x) / t
    var = np.maximum(np.cumsum(x * x) / t - mean**2, 0.0)
    tt = float(t_opt or n)
    la = -2.0 * math.log(alpha)
    rho2 = (la + math.log(la + 1.0)) / tt
    half = np.sqrt(var) * np.sqrt(2.0 * (t * rho2 + 1.0) / (t**2 * rho2) * np.log(np.sqrt(t * rho2 + 1.0) / alpha))
    lo, hi = mean - half, mean + half
    sd = float(np.std(x))
    skew = float(np.mean(((x - x.mean()) / sd) ** 3)) if sd > 1e-9 * max(1e-12, float(np.max(np.abs(x)))) else float("nan")
    clt_ok = bool(n >= CLT_MIN_N and math.isfinite(skew) and n >= 25.0 * skew * skew)
    return {"lo": lo, "hi": hi, "interval": (float(lo[-1]), float(hi[-1])), "mean": float(mean[-1]), "rho2": rho2,
            "skewness": skew, "clt_ok": clt_ok}
