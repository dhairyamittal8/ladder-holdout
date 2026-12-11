"""A bookmaker that may change its margin removal on every match: the per-match hull null and the numeraire e-value.

The margin-robust null of `MarketEProcess` says "one de-vig member is calibrated for the whole record";
`max_changes=C` lets that member switch C times, and every switch the adversary may place costs power (ten switches
anywhere cost 85 points in experiments/drifting_margin.py). A real bookmaker can reprice its longshots every week.

Here the null is much larger:

    H_hull: at every event t, given the past, the outcome follows some distribution in the convex hull of that
            event's de-vig members {q_{t,g}}, and which one may change from event to event, chosen by anyone who
            has seen everything so far (an adaptive adversary). Mixtures of members are included.

It contains every fixed member, every switching path with any number of switches, and every mixture. The test bets
on each event with the log-optimal e-variable against the hull (the numeraire; Larsson, Ramdas and Ruf, 2024): for
the bettor's belief r_t, it is the payoff E_t >= 0 that maximises sum_k r_t(k) log E_t(k) subject to
sum_k q_{t,g}(k) E_t(k) <= 1 for every member g. A payoff with expectation at most 1 under every member has
expectation at most 1 under every mixture, so E_t is an e-value for the whole hull, and the product over events is
a test supermartingale under H_hull whatever the adversary does. By duality E_t = r_t / q*_t, where q*_t is the
reverse information projection of r_t on the hull (Grunwald, de Heide and Koolen, 2024): the null distribution
closest to the bettor's belief. When r_t is inside the hull, E_t = 1 and nothing is bet.

The optimisation has K unknowns (the outcomes) and one linear constraint per member, so it is solved for all events
at once by a barrier Newton method. The final payoff is divided by max(1, max_g q_g . E) so the constraint holds
exactly whatever the rounding. Proof of validity: THEORY.md, section 3b.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .eprocess import NullFamily, _check_probs, batch_bounds, devig, logsumexp

_BARRIER = (1e-2, 1e-4, 1e-6, 1e-9)


def numeraire(r: np.ndarray, q_members: np.ndarray, steps: int = 6) -> np.ndarray:
    """Log-optimal e-variable for belief r against the convex hull of the members, one per event.

    r          (n, K) the bettor's probabilities, each row positive and summing to 1
    q_members  (G, n, K) the null members for each event
    returns    (n, K) payoffs E >= 0 with sum_k q_g(k) E(k) <= 1 for every member g and event
    """
    r = np.asarray(r, dtype=float)
    A = np.ascontiguousarray(np.asarray(q_members, dtype=float).transpose(1, 0, 2))  # (n, G, K)
    if r.ndim != 2 or A.shape[0] != r.shape[0] or A.shape[2] != r.shape[1]:
        raise ValueError("need r (n, K) and members (G, n, K)")
    if r.min() <= 0:
        raise ValueError("the belief must give every outcome a positive probability")
    n, K = r.shape
    E = np.full((n, K), 0.99)
    eye = np.eye(K)
    for t in _BARRIER:  # maximise sum r log E + t sum_g log(1 - q_g . E), t -> 0
        for _ in range(steps):
            s = 1.0 - np.matmul(A, E[:, :, None])[..., 0]  # slack per member, > 0
            W = A / s[:, :, None]
            grad = r / E - t * W.sum(axis=1)
            H = -(r / E**2)[:, :, None] * eye - t * np.matmul(W.transpose(0, 2, 1), W)
            d = -np.linalg.solve(H, grad[..., None])[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                to_zero = np.where(d < 0, -E / d, np.inf).min(axis=1)
                Ad = np.matmul(A, d[:, :, None])[..., 0]
                to_edge = np.where(Ad > 0, s / Ad, np.inf).min(axis=1)
            step = np.minimum(1.0, 0.95 * np.minimum(to_zero, to_edge))
            E = E + step[:, None] * d
    worst = np.matmul(A, E[:, :, None])[..., 0].max(axis=1)
    return np.maximum(E, 0.0) / np.maximum(worst, 1.0)[:, None]


@dataclass
class HullEProcess:
    """The information test against the per-match hull null (see the module docstring).

    The bettor's belief is r_t = lambda p_t + (1 - lambda) q_ref_t (q_ref: proportional de-vig), and the evidence is
    the average over a grid of lambda of the products of numeraire payoffs, each a test supermartingale under the
    null. With `batches`, a batch of events gets one factor 1 + u c_max D, where D is the batch mean of
    (E_t(y_t) - 1) with E_t the numeraire for the model itself: each term has mean at most 0 under every hull member
    whatever the dependence inside the batch, so the factor is valid as in BatchMarketEProcess (mixture over u).
    """

    alpha: float = 0.05
    null: NullFamily = field(default_factory=NullFamily.power)
    lambdas: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, 11))
    shares: np.ndarray = field(default_factory=lambda: np.linspace(0.025, 0.975, 39))

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.lambdas = np.asarray(self.lambdas, dtype=float)
        self.shares = np.asarray(self.shares, dtype=float)
        if self.lambdas.min() < 0 or self.lambdas.max() > 1:
            raise ValueError("lambdas must lie in [0, 1]")
        self._log_w: np.ndarray | None = None
        self._mode: str | None = None
        self.t = 0
        self.log_e = 0.0
        self.max_log_e = 0.0
        self.batches = 0
        self.path: list[float] = []

    def _inputs(self, p_model, y, odds, market_probs):
        p = _check_probs(p_model)
        y = np.asarray(y, dtype=int)
        if p.ndim != 2 or len(p) != len(y) or (len(y) and (y.min() < 0 or y.max() >= p.shape[1])):
            raise ValueError("need (n, K) model probabilities and n outcomes in range")
        if (odds is None) == (market_probs is None):
            raise ValueError("give exactly one of odds or market_probs")
        if odds is not None:
            odds = np.asarray(odds, dtype=float)
            Q, q_ref = self.null.probs(odds), devig(odds, "multiplicative")
        else:
            q_ref = _check_probs(market_probs)
            Q = q_ref[None]
        if q_ref.shape != p.shape:
            raise ValueError("model and market must have the same shape")
        return p, y, np.maximum(Q, 1e-12), q_ref

    def run(self, p_model, y, odds=None, market_probs=None, batches=None) -> np.ndarray:
        """Feed events in time order (call again with later ones). Returns the log e-value path so far."""
        if len(np.atleast_1d(y)) == 0:
            return np.asarray(self.path)
        p, y, Q, q_ref = self._inputs(p_model, y, odds, market_probs)
        mode = "event" if batches is None else "batch"
        if self._mode not in (None, mode):
            raise ValueError("keep to one way of feeding events (with batches throughout, or without)")
        self._mode = mode
        idx = np.arange(len(y))
        if mode == "batch":
            self.batches += len(batch_bounds(batches))
        if mode == "event":
            if self._log_w is None:
                self._log_w = np.zeros(len(self.lambdas))
            logs = self._event_logs(p, y, Q, q_ref)
            cum = self._log_w[:, None] + np.cumsum(logs, axis=1)
            path = logsumexp(cum, axis=0) - math.log(len(self.lambdas))
            self._log_w = cum[:, -1].copy()
        else:
            if np.shape(batches) != (len(y),):
                raise ValueError("batches must be one label per event")
            if self._log_w is None:
                self._log_w = np.zeros(len(self.shares))
            r = np.maximum(p, 1e-12)
            r /= r.sum(axis=1, keepdims=True)
            E = numeraire(r, Q)
            delta_y = E[idx, y] - 1.0
            delta_min = E.min(axis=1) - 1.0
            starts = batch_bounds(batches)
            ends = np.concatenate((starts[1:], [len(y)]))
            path = np.empty(len(y))
            prev = self.path[-1] if self.path else 0.0
            for a, b in zip(starts, ends):
                D = delta_y[a:b].mean()
                cmax = min(1.0 / max(-delta_min[a:b].mean(), 1e-12), 1e6)
                with np.errstate(divide="ignore"):
                    self._log_w += np.log(np.maximum(1.0 + self.shares * cmax * D, 0.0))
                now = float(logsumexp(self._log_w) - math.log(len(self.shares)))
                path[a:b - 1] = prev
                path[b - 1] = prev = now
        self.t += len(y)
        self.log_e = float(path[-1])
        self.max_log_e = max(self.max_log_e, float(path.max()))
        self.path.extend(path.tolist())
        return np.asarray(self.path)

    def _event_logs(self, p, y, Q, q_ref) -> np.ndarray:
        """log E_t(y_t) for every belief lam p + (1 - lam) q_ref, shape (lambdas, n); all beliefs in one solve."""
        n, L = len(y), len(self.lambdas)
        live = self.lambdas > 0.0  # lam = 0 is the market's own price, inside the hull: nothing to bet
        logs = np.zeros((L, n))
        lam = self.lambdas[live][:, None, None]
        if lam.size:
            r = np.maximum(lam * p[None] + (1.0 - lam) * q_ref[None], 1e-12)
            r = (r / r.sum(axis=2, keepdims=True)).reshape(-1, p.shape[1])
            QQ = np.broadcast_to(Q[:, None], (Q.shape[0], lam.size, n, p.shape[1])).reshape(Q.shape[0], -1, p.shape[1])
            E = numeraire(r, QQ).reshape(lam.size, n, p.shape[1])
            with np.errstate(divide="ignore"):
                logs[live] = np.log(E[:, np.arange(n), y])
        return logs

    def _advance(self, p, y: int, q_null, q_ref, period=None) -> float:
        """One event from already-checked inputs (the Leaderboard's interface): q_null (G, K), q_ref (K,)."""
        if self._mode not in (None, "event"):
            raise ValueError("keep to one way of feeding events (with batches throughout, or without)")
        self._mode = "event"
        if self._log_w is None:
            self._log_w = np.zeros(len(self.lambdas))
        logs = self._event_logs(np.asarray(p, float)[None], np.array([int(y)]),
                                np.maximum(np.asarray(q_null, float), 1e-12)[:, None], np.asarray(q_ref, float)[None])
        self._log_w += logs[:, 0]
        self.t += 1
        self.log_e = float(logsumexp(self._log_w) - math.log(len(self.lambdas)))
        self.max_log_e = max(self.max_log_e, self.log_e)
        self.path.append(self.log_e)
        return self.log_e

    @property
    def e_value(self) -> float:
        return math.exp(min(self.log_e, 700.0))

    @property
    def anytime_p(self) -> float:
        return min(1.0, math.exp(-self.max_log_e))

    @property
    def rejected(self) -> bool:
        return self.max_log_e >= math.log(1.0 / self.alpha)

    def summary(self) -> dict:
        return {
            "events": self.t,
            "log_e": self.log_e,
            "e_value": self.e_value,
            "max_log_e": self.max_log_e,
            "anytime_p": self.anytime_p,
            "rejected_at_alpha": self.rejected,
            "alpha": self.alpha,
            "null_method": self.null.method,
            "null_size": len(self.null.params),
            "null_scope": "per match: any member, or any mixture of members, at every event",
            **({"batches": self.batches} if self._mode == "batch" else {}),
        }
