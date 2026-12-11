"""When did the edge start? Sequential change detection with e-detectors.

`MarketEProcess` asks "has this model beaten the market since day one?". That is the right question for a fixed
record, but a poor alarm for a model whose edge appears later (a new data source, a market that got sloppier):
the evidence first has to recover everything the model lost before the change. An e-detector (Shin, Ramdas and
Rinaldo, 2023) restarts the bet at every event and adds the results, a Shiryaev-Roberts statistic built from the
same factors as the e-process:

    M_t = sum_{j <= t} E_{j:t},   E_{j:t} = numerator_{j:t} / null likelihood_{j:t},

where E_{j:t} is the e-process started at event j (the lambda mixture over the trust weight, divided by the best
null member on that window when odds are given). Under the null ("the market is calibrated at every event, for one
fixed de-vig member"), M_t - t is bounded by a martingale started at 0, so for an alarm at the first t with M_t >= c:

    E[alarm time] >= c (average run length), and P(alarm by event n) <= n / c.

So `horizon=n` with `alpha` sets c = n / alpha: over the first n events a false alarm has probability at most alpha,
the same guarantee as Ville's bound for the e-process from day one, but the detector does not carry the losses from
before the change. Proofs: THEORY.md, section 9. The detected start (`onset`) is an estimate, not a guarantee: with
update() (or a window, or a null family) it is the restart with the largest evidence at the alarm; on run()'s fast
path for a point null it is the start of the current CUSUM run, max(C, 1) x factor, for the trust weight with the
largest CUSUM, which needs no per-restart storage. The two usually agree but need not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .eprocess import NullFamily, _check_probs, devig, logsumexp


@dataclass
class EdgeOnsetDetector:
    """Alarm as soon as a model starts beating the market, with a bound on false alarms.

    threshold   alarm when M_t >= threshold (average run length >= threshold under the null). Or give horizon.
    horizon     with alpha, sets threshold = horizon / alpha, so P(false alarm within horizon events) <= alpha.
    null        NullFamily used with odds (default: the point null, proportional de-vig). With market_probs the
                given probabilities are the null.
    window      keep only the last `window` restarts (still valid, a little less power; bounds memory and time when
                the null has several members).
    """

    alpha: float = 0.05
    horizon: int | None = None
    threshold: float | None = None
    null: NullFamily = field(default_factory=NullFamily.point)
    lambdas: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, 41))
    window: int | None = None

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if (self.horizon is None) == (self.threshold is None):
            raise ValueError("give exactly one of horizon or threshold")
        if self.horizon is not None:
            if self.horizon < 1:
                raise ValueError("horizon must be >= 1")
            self.threshold = self.horizon / self.alpha
        if self.threshold <= 1:
            raise ValueError("threshold must be > 1")
        if self.window is not None and self.window < 1:
            raise ValueError("window must be >= 1")
        self.lambdas = np.asarray(self.lambdas, dtype=float)
        if self.lambdas.min() < 0 or self.lambdas.max() > 1:
            raise ValueError("lambdas must lie in [0, 1]")
        self._logw = np.full(len(self.lambdas), -math.log(len(self.lambdas)))
        self._mode: str | None = None  # "general" (one row per restart) or "fast" (point null, recursions)
        self._num = np.zeros((16, len(self.lambdas)))  # per restart: log numerator for each lambda
        self._den = np.zeros((16, len(self.null.params)))  # per restart: log likelihood of each null member
        self._starts = np.zeros(16, dtype=int)
        self._lo = self._hi = 0  # live restarts are rows lo..hi-1
        self.t = 0
        self.log_stat = -math.inf
        self.path: list[float] = []
        self.alarm_at: int | None = None
        self.onset: int | None = None

    @property
    def log_threshold(self) -> float:
        return math.log(self.threshold)

    def _inputs(self, p_model, y, odds, market_probs):
        p = _check_probs(p_model)
        if (odds is None) == (market_probs is None):
            raise ValueError("give exactly one of odds or market_probs")
        if odds is not None:
            q_null, q_ref = self.null.probs(odds), devig(odds, "multiplicative")
        else:
            q_ref = _check_probs(market_probs)
            q_null = q_ref[None]
        if q_ref.shape != p.shape:
            raise ValueError("model and market must have the same shape")
        y = np.asarray(y, dtype=int)
        if y.shape != p.shape[:-1] or y.min() < 0 or y.max() >= p.shape[-1]:
            raise ValueError("outcomes must be indices into the outcome list, one per event")
        return p, y, q_ref, q_null

    def _set_mode(self, mode: str) -> None:
        if self._mode is None:
            self._mode = mode
        elif self._mode != mode:
            raise ValueError("keep to one way of feeding events (update() throughout, or run() with the same inputs)")

    def update(self, p_model, y: int, odds=None, market_probs=None) -> float:
        """One event (index self.t). Returns log M_t. Forecasts must be fixed before the outcome."""
        self._set_mode("general")
        p, y, q_ref, q_null = self._inputs(p_model, int(y), odds, market_probs)
        return self._step(p, int(y), q_ref, q_null)

    def _step(self, p, y: int, q_ref, q_null) -> float:
        """One event from checked inputs: p and q_ref (K,), q_null (G, K)."""
        if self._hi == len(self._starts):  # grow storage (and drop rows that the window has closed)
            keep = slice(self._lo, self._hi)
            cap = max(16, 2 * (self._hi - self._lo))
            num, den, st = (np.zeros((cap, self._num.shape[1])), np.zeros((cap, q_null.shape[0])),
                            np.zeros(cap, dtype=int))
            k = self._hi - self._lo
            num[:k], den[:k], st[:k] = self._num[keep], self._den[keep], self._starts[keep]
            self._num, self._den, self._starts, self._lo, self._hi = num, den, st, 0, k
        if self.t == 0 and self._den.shape[1] != q_null.shape[0]:
            self._den = np.zeros((len(self._starts), q_null.shape[0]))  # market_probs: the null is one member
        if self._den.shape[1] != q_null.shape[0]:
            raise ValueError("keep to one kind of market input (odds or market_probs)")
        self._num[self._hi], self._den[self._hi], self._starts[self._hi] = 0.0, 0.0, self.t
        self._hi += 1
        if self.window is not None and self._hi - self._lo > self.window:
            self._lo += 1
        live = slice(self._lo, self._hi)
        with np.errstate(divide="ignore"):
            self._num[live] += np.log(self.lambdas * p[y] + (1.0 - self.lambdas) * q_ref[y])[None, :]
        self._den[live] += np.log(np.maximum(q_null[:, y], 1e-300))[None, :]
        per_start = logsumexp(self._logw[None, :] + self._num[live], axis=1) - self._den[live].max(axis=1)
        self._record(float(logsumexp(per_start)), lambda: int(self._starts[self._lo + int(np.argmax(per_start))]))
        return self.log_stat

    def _record(self, log_stat: float, onset) -> None:
        self.log_stat = log_stat
        self.path.append(log_stat)
        if self.alarm_at is None and log_stat >= self.log_threshold:
            self.alarm_at = self.t
            self.onset = onset()
        self.t += 1

    def run(self, p_model, y, odds=None, market_probs=None) -> np.ndarray:
        """Feed a whole sequence in time order. Returns the log M_t path so far."""
        if len(np.atleast_1d(y)) == 0:
            return np.asarray(self.path)
        p, y, q_ref, q_null = self._inputs(p_model, y, odds, market_probs)
        if p.ndim != 2:
            raise ValueError("need (n, K) model probabilities")
        if q_null.shape[0] == 1 and self.window is None and self._mode != "general":
            self._set_mode("fast")
            return self._run_point(p, y, q_ref, q_null[0])
        self._set_mode("general")
        for i in range(len(y)):  # inputs checked and de-vigged once for the whole batch above
            self._step(p[i], int(y[i]), q_ref[i], q_null[:, i])
        return np.asarray(self.path)

    def _run_point(self, p, y, q_ref, q_null) -> np.ndarray:
        """Point null: per lambda, S_t = (S_{t-1} + 1) f_t (the same sum over restarts, O(lambdas) per event) and a
        CUSUM C_t = max(C_{t-1}, 1) f_t whose current run start estimates the onset."""
        if not hasattr(self, "_logS"):
            self._logS = np.full(len(self.lambdas), -np.inf)
            self._logC = np.full(len(self.lambdas), -np.inf)
            self._cstart = np.zeros(len(self.lambdas), dtype=int)
        idx = np.arange(len(y))
        with np.errstate(divide="ignore"):
            logf = (np.log(self.lambdas[:, None] * p[idx, y][None, :] + (1 - self.lambdas)[:, None] * q_ref[idx, y][None, :])
                    - np.log(np.maximum(q_null[idx, y], 1e-300))[None, :])
        for i in range(len(y)):
            self._logS = np.logaddexp(self._logS, 0.0) + logf[:, i]
            self._cstart[self._logC < 0.0] = self.t
            self._logC = np.maximum(self._logC, 0.0) + logf[:, i]
            self._record(float(logsumexp(self._logw + self._logS)), lambda: int(self._cstart[int(np.argmax(self._logC))]))
        return np.asarray(self.path)

    @property
    def alarmed(self) -> bool:
        return self.alarm_at is not None

    def summary(self) -> dict:
        return {
            "events": self.t,
            "threshold": self.threshold,
            "log_stat": self.log_stat,
            "alarmed": self.alarmed,
            "alarm_at": self.alarm_at,
            "onset_estimate": self.onset,
            "guarantee": (f"P(false alarm within {self.horizon} events) <= {self.alpha}" if self.horizon is not None
                          else f"average run length under the null >= {self.threshold:g} events"),
        }


@dataclass
class BatchEdgeOnsetDetector:
    """The late-edge alarm, settled a batch at a time, so results that move together inside a batch cannot raise it.

    Each batch gets the betting factor of BatchMarketEProcess, 1 + u c_max D (mean at most 1 under each null member,
    whatever the dependence inside the batch). The Shiryaev-Roberts statistic restarts at every batch:
    M_k = sum over restarts j of the e-process from batch j to batch k (mixture over the share u, minimum over the
    null members). M_k is at most mean_u S_k(u) for the true member, and S_k(u) - k is a supermartingale over
    batches, so P(alarm within n batches) <= n / threshold (THEORY.md, section 9). `horizon` counts batches.
    """

    alpha: float = 0.05
    horizon: int | None = None
    threshold: float | None = None
    null: NullFamily = field(default_factory=NullFamily.point)
    shares: np.ndarray = field(default_factory=lambda: np.linspace(0.025, 0.975, 39))
    window: int | None = None

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if (self.horizon is None) == (self.threshold is None):
            raise ValueError("give exactly one of horizon or threshold")
        if self.horizon is not None:
            if self.horizon < 1:
                raise ValueError("horizon must be >= 1")
            self.threshold = self.horizon / self.alpha
        if self.threshold <= 1:
            raise ValueError("threshold must be > 1")
        if self.window is not None and self.window < 1:
            raise ValueError("window must be >= 1")
        self.shares = np.asarray(self.shares, dtype=float)
        if self.shares.min() <= 0 or self.shares.max() >= 1:
            raise ValueError("shares must lie strictly between 0 and 1")
        self._logW: np.ndarray | None = None  # (restarts, G, U)
        self._starts: list[int] = []
        self.t = 0
        self.batches = 0
        self.log_stat = -math.inf
        self.path: list[float] = []
        self.alarm_at: int | None = None
        self.onset: int | None = None

    @property
    def log_threshold(self) -> float:
        return math.log(self.threshold)

    def run(self, p_model, y, batches, odds=None, market_probs=None) -> np.ndarray:
        """Whole batches in time order (call again with later batches). Returns the per-event log M path; inside a
        batch the value stays at the previous batch's until the batch is complete."""
        from .eprocess import batch_bounds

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
        ends = np.concatenate((starts[1:], [len(y)]))
        G, U = q.shape[0], len(self.shares)
        if self._logW is None:
            self._logW = np.zeros((0, G, U))
        elif self._logW.shape[1] != G:
            raise ValueError("keep to one kind of market input")
        ratio = p[None] / np.maximum(q, 1e-300)
        idx = np.arange(len(y))
        delta_y = ratio[:, idx, y] - 1.0
        delta_min = ratio.min(axis=2) - 1.0
        logU = math.log(U)
        for a, b in zip(starts, ends):
            D = delta_y[:, a:b].mean(axis=1)
            cmax = np.minimum(1.0 / np.maximum(-delta_min[:, a:b].mean(axis=1), 1e-12), 1e6)
            with np.errstate(divide="ignore"):
                logf = np.log(np.maximum(1.0 + self.shares[None, :] * (cmax * D)[:, None], 0.0))  # (G, U)
            self._logW = np.concatenate((self._logW, np.zeros((1, G, U))))
            self._starts.append(self.t + int(a))
            if self.window is not None and len(self._logW) > self.window:
                self._logW, self._starts = self._logW[1:], self._starts[1:]
            self._logW += logf[None]
            per_start = (logsumexp(self._logW, axis=2) - logU).min(axis=1)  # (restarts,)
            self.log_stat = float(logsumexp(per_start))
            prev = self.path[-1] if self.path else -math.inf
            self.path.extend([prev] * (b - a - 1) + [self.log_stat])
            self.batches += 1
            if self.alarm_at is None and self.log_stat >= self.log_threshold:
                self.alarm_at = self.t + int(b) - 1
                self.onset = self._starts[int(np.argmax(per_start))]
        self.t += len(y)
        return np.asarray(self.path)

    @property
    def alarmed(self) -> bool:
        return self.alarm_at is not None

    def summary(self) -> dict:
        return {
            "events": self.t,
            "batches": self.batches,
            "threshold": self.threshold,
            "log_stat": self.log_stat,
            "alarmed": self.alarmed,
            "alarm_at": self.alarm_at,
            "onset_estimate": self.onset,
            "guarantee": (f"P(false alarm within {self.horizon} batches) <= {self.alpha}" if self.horizon is not None
                          else f"average run length under the null >= {self.threshold:g} batches"),
        }


@dataclass
class HullOnsetDetector:
    """The late-edge alarm against the per-match hull null (see HullEProcess): the bookmaker may pick any de-vig
    member, or mixture of members, on every match, with hindsight of everything before it.

    The factors are numeraire e-variables, whose conditional mean is at most 1 under every distribution in the hull,
    so the Shiryaev-Roberts sum S_t = (S_{t-1} + 1) f_t, one per belief, keeps E[S_t] <= t and the guarantee of
    EdgeOnsetDetector holds unchanged. Event mode mixes beliefs r = lam p + (1 - lam) q_ref over `lambdas`; with
    batches (one factor 1 + u c D per batch, as in HullEProcess) it mixes over `shares` and horizon counts batches.
    """

    alpha: float = 0.05
    horizon: int | None = None
    threshold: float | None = None
    null: NullFamily = field(default_factory=NullFamily.power)
    lambdas: np.ndarray = field(default_factory=lambda: np.linspace(0.1, 1.0, 10))
    shares: np.ndarray = field(default_factory=lambda: np.linspace(0.025, 0.975, 39))

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if (self.horizon is None) == (self.threshold is None):
            raise ValueError("give exactly one of horizon or threshold")
        if self.horizon is not None:
            if self.horizon < 1:
                raise ValueError("horizon must be at least 1")
            self.threshold = self.horizon / self.alpha
        if self.threshold <= 1:
            raise ValueError("threshold must exceed 1")
        self.lambdas = np.asarray(self.lambdas, dtype=float)
        self.shares = np.asarray(self.shares, dtype=float)
        self._mode: str | None = None
        self._logS: np.ndarray | None = None
        self._logC: np.ndarray | None = None
        self._cstart: np.ndarray | None = None
        self.t = 0
        self.batches = 0
        self.log_stat = -math.inf
        self.alarm_at: int | None = None
        self.onset: int | None = None
        self.path: list[float] = []

    @property
    def log_threshold(self) -> float:
        return math.log(self.threshold)

    def _sr(self, logf: np.ndarray, at: int, unit_end: int, unit_start: int) -> None:
        """One Shiryaev-Roberts and CUSUM step for every belief; logf has one entry per belief."""
        if self._logS is None:
            self._logS = np.full(len(logf), -np.inf)
            self._logC = np.full(len(logf), -np.inf)
            self._cstart = np.zeros(len(logf), dtype=int)
        self._logS = np.logaddexp(self._logS, 0.0) + logf
        self._cstart[self._logC < 0.0] = unit_start
        self._logC = np.maximum(self._logC, 0.0) + logf
        self.log_stat = float(logsumexp(self._logS) - math.log(len(logf)))
        if self.alarm_at is None and self.log_stat >= self.log_threshold:
            self.alarm_at = unit_end
            self.onset = int(self._cstart[int(np.argmax(self._logC))])

    def run(self, p_model, y, odds=None, market_probs=None, batches=None) -> np.ndarray:
        """Feed events in time order (call again with later ones). Returns the per-event log statistic path."""
        from .eprocess import batch_bounds
        from .numeraire import numeraire

        if len(np.atleast_1d(y)) == 0:
            return np.asarray(self.path)
        p = _check_probs(p_model)
        y = np.asarray(y, dtype=int)
        if p.ndim != 2 or len(p) != len(y) or y.min() < 0 or y.max() >= p.shape[1]:
            raise ValueError("need (n, K) model probabilities and n outcomes in range")
        if (odds is None) == (market_probs is None):
            raise ValueError("give exactly one of odds or market_probs")
        if odds is not None:
            odds = np.asarray(odds, dtype=float)
            Q, q_ref = np.maximum(self.null.probs(odds), 1e-12), devig(odds, "multiplicative")
        else:
            q_ref = _check_probs(market_probs)
            Q = np.maximum(q_ref, 1e-12)[None]
        if q_ref.shape != p.shape:
            raise ValueError("model and market must have the same shape")
        mode = "event" if batches is None else "batch"
        if self._mode not in (None, mode):
            raise ValueError("keep to one way of feeding events (with batches throughout, or without)")
        self._mode = mode
        idx = np.arange(len(y))
        if mode == "event":
            logf = np.empty((len(self.lambdas), len(y)))
            for j, lam in enumerate(self.lambdas):
                r = np.maximum(lam * p + (1.0 - lam) * q_ref, 1e-12)
                r /= r.sum(axis=1, keepdims=True)
                with np.errstate(divide="ignore"):
                    logf[j] = np.log(numeraire(r, Q)[idx, y])
            for i in range(len(y)):
                self._sr(logf[:, i], self.t + i, self.t + i, self.t + i)
                self.path.append(self.log_stat)
        else:
            if np.shape(batches) != (len(y),):
                raise ValueError("batches must be one label per event")
            r = np.maximum(p, 1e-12)
            r /= r.sum(axis=1, keepdims=True)
            E = numeraire(r, Q)
            delta_y, delta_min = E[idx, y] - 1.0, E.min(axis=1) - 1.0
            starts = batch_bounds(batches)
            for a, b in zip(starts, np.concatenate((starts[1:], [len(y)]))):
                D = delta_y[a:b].mean()
                cmax = min(1.0 / max(-delta_min[a:b].mean(), 1e-12), 1e6)
                with np.errstate(divide="ignore"):
                    logf = np.log(np.maximum(1.0 + self.shares * cmax * D, 0.0))
                prev = self.path[-1] if self.path else -math.inf
                self._sr(logf, self.t + int(a), self.t + int(b) - 1, self.t + int(a))
                self.path.extend([prev] * (b - a - 1) + [self.log_stat])
                self.batches += 1
        self.t += len(y)
        return np.asarray(self.path)

    @property
    def alarmed(self) -> bool:
        return self.alarm_at is not None

    def summary(self) -> dict:
        unit = "batches" if self._mode == "batch" else "events"
        out = {"events": self.t, "threshold": self.threshold, "log_stat": self.log_stat, "alarmed": self.alarmed,
               "alarm_at": self.alarm_at, "onset_estimate": self.onset, "null_scope": "per match",
               "guarantee": (f"P(false alarm within {self.horizon} {unit}) <= {self.alpha}" if self.horizon is not None
                             else f"average run length under the null >= {self.threshold:g} {unit}")}
        if self._mode == "batch":
            out["batches"] = self.batches
        return out


def detect(p_model, y, odds=None, market_probs=None, batches=None, alpha: float = 0.05, horizon: int | None = None,
           null: NullFamily | None = None, window: int | None = None, per_match: bool = False) -> dict:
    """The late-edge detector on a whole record, with every kind of market input the referee takes.

    odds may be a dict {bookmaker: odds}: one detector per bookmaker, and the alarm sounds only when every one of
    them is above the threshold (the minimum of the statistics). Under "some bookmaker is calibrated" the minimum is
    at most that bookmaker's statistic, so the false-alarm bound holds unchanged. batches settles a batch at a time
    (BatchEdgeOnsetDetector), and horizon then counts batches. horizon defaults to the length of the record.
    per_match=True (with odds) uses HullOnsetDetector: the bookmaker may re-shade every match.
    Returns the summary, plus `path` (per event) and, with several bookmakers, `books` and `hardest_book`.
    """
    p = np.asarray(p_model, float)
    y = np.asarray(y, int)
    null = null if null is not None else NullFamily.point()
    if (odds is None) == (market_probs is None):
        raise ValueError("give exactly one of odds or market_probs")
    if batches is not None:
        from .eprocess import batch_bounds
        n_units = len(batch_bounds(batches))
    else:
        n_units = len(y)
    horizon = horizon or n_units

    def one(market: dict):
        if per_match and "odds" in market:
            d = HullOnsetDetector(alpha=alpha, horizon=horizon, null=null)
            d.run(p, y, batches=batches, **market)
            return d
        if batches is not None:
            d = BatchEdgeOnsetDetector(alpha=alpha, horizon=horizon, null=null, window=window)
            d.run(p, y, batches, **market)
        else:
            d = EdgeOnsetDetector(alpha=alpha, horizon=horizon, null=null, window=window)
            d.run(p, y, **market)
        return d

    if not isinstance(odds, dict):
        d = one({"odds": odds} if odds is not None else {"market_probs": market_probs})
        return d.summary() | {"path": np.asarray(d.path)}
    if not odds:
        raise ValueError("odds dict is empty")
    dets = {str(b): one({"odds": np.asarray(o, float)}) for b, o in odds.items()}
    paths = np.vstack([np.asarray(d.path) for d in dets.values()])
    path = paths.min(axis=0)
    first = next(iter(dets.values()))
    out = first.summary()
    hit = np.flatnonzero(path >= first.log_threshold)
    names = list(dets)
    hard = names[int(np.argmin(paths[:, -1]))]
    out.update({"log_stat": float(path[-1]), "alarmed": bool(hit.size), "alarm_at": None, "onset_estimate": None,
                "books": names, "hardest_book": hard, "path": path})
    if hit.size:
        at = int(hit[0])
        lead = names[int(np.argmin(paths[:, at]))]  # the last bookmaker to cross: its onset estimate is used
        out["alarm_at"] = at
        out["onset_estimate"] = dets[lead].onset
    return out
