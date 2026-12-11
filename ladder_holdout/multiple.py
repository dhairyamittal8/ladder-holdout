"""Many models at once: false discovery rate control with e-values, in batch and on an always-open leaderboard.

An agent (or a research team) rarely tests one model. It tests dozens, keeps submitting new ones, and wants to
know which of them really beat the market. Testing each at alpha = 0.05 lets false "wins" pile up in proportion
to the number of tries. This module controls the false discovery rate (FDR, the expected share of certified
models that have no edge) instead, with e-values, so it inherits two properties nothing based on p-values has
together:

* any dependence: all models are scored on the same matches, so their evidence is strongly dependent. e-value
  FDR methods need no independence or positive-dependence assumption (Wang and Ramdas 2022).
* continuous monitoring: each model's e-process can be read at any time; a certification made the moment its
  evidence crosses the current bar stays valid, because an e-process stopped at a stopping time is an e-value.

e_bh(e, alpha)         Batch e-BH (Wang and Ramdas, JRSS-B 2022): certify the k largest, where k is the largest
                       count with e_(k) >= m / (alpha k). FDR <= alpha * (true nulls / m) under any dependence.

OnlineEFDR             e-LOND (Xu and Ramdas, AISTATS 2024) made asynchronous: hypotheses arrive over time (a new
                       model submitted), each gets a share gamma_j of the error budget (sum gamma_j <= 1) and is
                       certified as soon as e_j >= 1 / (alpha * gamma_j * (D + 1)), where D is the number of other
                       certifications so far. The proof needs only E[e_j] <= 1 under the null and D <= (final number
                       of certifications other than j), which holds because certifications are never withdrawn:
                       1{reject j} / R <= e_j alpha gamma_j (D + 1) / R <= e_j alpha gamma_j, so
                       FDR <= alpha * sum over nulls of gamma_j * E[e_j] <= alpha. No waiting for earlier
                       hypotheses to finish, no independence, no fixed horizon, no limit on the number of models.

Leaderboard            OnlineEFDR wired to one MarketEProcess per submitted model. A model is scored only on events
                       after it was submitted, and the board certifies models while the season runs.

Which null, exactly? Model j's null says the outcomes follow the market's fair price given some information set.
  scope="model"  (default) given the past, the market and model j's own forecasts: "model j adds nothing to the
                 market". This is the question people mean. Model j's e-process is a martingale only in its own
                 filtration, so it must not be stopped by a rule that looks at other models (a sharp model's
                 forecasts can predict j's next increments). The board therefore feeds e-LOND an adjusted running
                 maximum F(max_s e_j(s)), with F increasing and E[F(max)] <= 1 for the maximum of any test martingale
                 (an adjuster; Dawid, de Rooij, Shafer, Shen, Vereshchagin and Vovk 2011). The adjusted maximum only
                 grows, so a certification made today still holds for its final value, which is a fixed e-value of
                 model j alone. The adjuster used, lond_adjust, is a step function matched to e-LOND's own bars
                 b_d = 1/(alpha gamma_j (d + 1)): F(y) = sum over d < K of b_d 1{y >= K b_d}. Since P(max >= K b_d)
                 <= 1/(K b_d), E[F] <= K * (1/K) = 1. Model j is then certified, with D others certified, once its
                 maximum reaches K/(alpha gamma_j (D + 1)) or a mix of lower levels adds up to the bar; that is K times
                 the Bonferroni bar with no other certifications and cheaper than Bonferroni once D >= K. (A smooth
                 adjuster, adjust_max, is also provided; on the simulated leaderboard it had less power.)
  scope="board"  given everything on the board (all models' forecasts and all results). Then every e-process is a
                 martingale in the shared filtration and its current value can be used directly, which is much more
                 powerful. Use it when the models trade different markets (say, one league each), so that one
                 market's null is not affected by models on other markets. On a single market this null is the same
                 for every model ("the market is calibrated"), and the board then controls the chance of any
                 certification when the market is efficient, not the share of redundant models among certified ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .eprocess import MarketEProcess, NullFamily, _check_probs, devig


def e_bh(e, alpha: float = 0.05, weights=None) -> np.ndarray:
    """Batch e-BH. e: e-values (one per hypothesis, any dependence). Returns a boolean mask of certified hypotheses.

    weights (optional, non-negative, rescaled to sum to the number of hypotheses) run weighted e-BH on w_j e_j,
    which keeps FDR <= alpha * (sum of null weights) / m <= alpha and lets you put more of the budget where you
    expect signal, decided before looking (Wang and Ramdas 2022)."""
    e = np.asarray(e, dtype=float)
    if e.ndim != 1 or len(e) == 0:
        raise ValueError("need a non-empty 1-d array of e-values")
    if np.any(e < 0) or np.any(np.isnan(e)):
        raise ValueError("e-values must be non-negative")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    m = len(e)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if w.shape != e.shape or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative, one per e-value, not all zero")
        e = e * w * (m / w.sum())
    order = np.argsort(-e, kind="stable")
    k = np.arange(1, m + 1)
    ok = e[order] >= m / (alpha * k)
    out = np.zeros(m, dtype=bool)
    if ok.any():
        out[order[: int(np.nonzero(ok)[0].max()) + 1]] = True
    return out


def adjust_max(max_e, kappa: float = 0.1):
    """Turn the running maximum of a test martingale into an e-value: kappa * max^(1 - kappa) (kappa in (0, 1))."""
    if not 0 < kappa < 1:
        raise ValueError("kappa must be in (0, 1)")
    m = np.maximum(np.asarray(max_e, dtype=float), 1.0)
    return kappa * m ** (1.0 - kappa)


def lond_adjust(max_e, share: float, alpha: float, levels: int = 10) -> np.ndarray:
    """Step adjuster matched to e-LOND's bars (see the module docstring): sum_{d < levels} b_d 1{max_e >= levels b_d},
    b_d = 1 / (alpha share (d + 1)). An e-value for any test martingale's running maximum; never decreases."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if levels < 1:
        raise ValueError("levels must be >= 1")
    m = np.atleast_1d(np.asarray(max_e, dtype=float))
    share = np.broadcast_to(np.asarray(share, dtype=float), m.shape)
    out = np.zeros(m.shape)
    ok = share > 0
    d = np.arange(levels)
    b = 1.0 / (alpha * share[ok, None] * (d[None, :] + 1))
    out[ok] = (b * (m[ok, None] >= levels * b)).sum(axis=1)
    return out


def default_gamma(j: int) -> float:
    """Share of the error budget for the j-th hypothesis (j = 1, 2, ...): the LORD++ default of Ramdas et al. (2017),
    gamma_j proportional to log(max(j, 2)) / (j exp(sqrt(log j))). The series converges very slowly (terms up to
    j = 1e8 add to about 8.10 and the tail adds about 4.54), so the constant is 0.0790, which keeps the infinite sum
    just under 1. Early hypotheses get most of the budget; use uniform_gamma when the number of models is known."""
    if j < 1:
        raise ValueError("hypotheses are numbered from 1")
    return 0.0790 * math.log(max(j, 2)) / (j * math.exp(math.sqrt(math.log(j))))


def uniform_gamma(m: int):
    """Equal shares 1/m for the first m hypotheses and nothing after (use when at most m models will be submitted)."""
    if m < 1:
        raise ValueError("m must be >= 1")
    return lambda j: 1.0 / m if j <= m else 0.0


@dataclass
class OnlineEFDR:
    """Asynchronous e-LOND. add() registers a hypothesis; update(e) passes the current e-values of all hypotheses
    added so far (in the order they were added) and returns the indices certified now. Certifications are final.

    Pass the e-process's *current* value at each look, or an adjusted running maximum (lond_adjust, as Leaderboard
    does with scope="model"), never the raw running maximum: the bar moves as other models are certified, so a past
    peak is not a value at a stopping time for today's bar."""

    alpha: float = 0.05
    gamma: object = None  # callable j -> share; default_gamma if None

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self._gamma = self.gamma or default_gamma
        self.shares: list[float] = []
        self.rejected: list[bool] = []
        self.rejected_at: list[int | None] = []
        self.looks = 0

    def add(self) -> int:
        j = len(self.shares) + 1
        g = float(self._gamma(j))
        if g < 0 or sum(self.shares) + g > 1 + 1e-9:
            raise ValueError("gamma must be non-negative and sum to at most 1")
        self.shares.append(g)
        self.rejected.append(False)
        self.rejected_at.append(None)
        return j - 1

    def bar(self, j: int) -> float:
        """The e-value hypothesis j needs right now."""
        d = sum(self.rejected) - (1 if self.rejected[j] else 0)
        return math.inf if self.shares[j] == 0 else 1.0 / (self.alpha * self.shares[j] * (d + 1))

    def update(self, e) -> list[int]:
        e = np.asarray(e, dtype=float)
        if len(e) != len(self.shares):
            raise ValueError("pass one current e-value per hypothesis added so far")
        new: list[int] = []
        while True:
            d = sum(self.rejected)
            hit = [j for j in range(len(e)) if not self.rejected[j] and self.shares[j] > 0
                   and e[j] * self.alpha * self.shares[j] * (d + 1) >= 1.0]
            if not hit:
                break
            for j in hit:  # every one of them met its bar with D = d <= final count of other certifications
                self.rejected[j] = True
                self.rejected_at[j] = self.looks
            new.extend(hit)
        self.looks += 1
        return sorted(new)


@dataclass
class Leaderboard:
    """An always-open certification board for many models against one market.

    submit(name) registers a model; from the next event on, pass its forecast in event(...). A model that sends no
    forecast for an event simply sits that event out (a choice made before the outcome, so still valid). Every model
    has its own MarketEProcess with the board's null family; the board certifies with OnlineEFDR, so the expected
    share of certified models whose null is true stays below alpha, whatever the number of submissions and however
    they depend on each other. See the module docstring for the two scopes of null.
    """

    alpha: float = 0.05
    null: NullFamily = field(default_factory=NullFamily.robust)
    max_changes: int = 0
    gamma: object = None
    scope: str = "model"
    levels: int = 10

    def __post_init__(self) -> None:
        if self.scope not in ("model", "board"):
            raise ValueError("scope must be 'model' or 'board'")
        self.fdr = OnlineEFDR(self.alpha, self.gamma)
        self.names: list[str] = []
        self.procs: list[MarketEProcess] = []
        self.submitted_at: list[int] = []
        self.certified_at: list[int | None] = []
        self.t = 0

    def submit(self, name: str) -> int:
        if name in self.names:
            raise ValueError(f"model {name!r} already submitted")
        self.fdr.add()
        self.names.append(name)
        self.procs.append(MarketEProcess(alpha=self.alpha, null=self.null, max_changes=self.max_changes))
        self.submitted_at.append(self.t)
        self.certified_at.append(None)
        return len(self.names) - 1

    def event(self, y: int, forecasts: dict, odds=None, market_probs=None, period=None) -> list[str]:
        """One settled event. forecasts: name -> probabilities fixed before the outcome. Give the market as decimal
        odds (the null family applies) or as fair probabilities (point null). Returns the names certified now."""
        unknown = set(forecasts) - set(self.names)
        if unknown:
            raise ValueError(f"forecasts from models that were never submitted: {sorted(unknown)}")
        if (odds is None) == (market_probs is None):
            raise ValueError("give exactly one of odds or market_probs")
        idx = {n: i for i, n in enumerate(self.names)}
        if odds is not None:  # the same null members and market reference for every model: compute them once
            q_null, q_ref = self.null.probs(odds), devig(odds, "multiplicative")
        else:
            q_ref = _check_probs(market_probs)
            q_null = q_ref[None, :]
        y = int(y)
        if not 0 <= y < len(q_ref):
            raise ValueError("outcome index out of range")
        checked = {name: _check_probs(p) for name, p in forecasts.items()}  # check all before scoring any
        for name, p in checked.items():
            if p.shape != q_ref.shape:
                raise ValueError(f"forecast from {name!r} has a different number of outcomes from the market")
        for name, p in checked.items():
            self.procs[idx[name]]._advance(p, y, q_null, q_ref, period)
        self.t += 1
        new = self.fdr.update(self.evidence())
        for j in new:
            self.certified_at[j] = self.t
        return [self.names[j] for j in new]

    def evidence(self) -> np.ndarray:
        """What the board certifies on: the adjusted running maximum (scope "model") or the current e-value."""
        if self.scope == "model":
            mx = [math.exp(min(pr.max_log_e, 700.0)) for pr in self.procs]
            return lond_adjust(mx, np.array(self.fdr.shares), self.alpha, self.levels)
        return np.array([math.exp(min(pr.log_e, 700.0)) for pr in self.procs])

    def table(self) -> list[dict]:
        ev = self.evidence()
        rows = []
        for j, (name, pr) in enumerate(zip(self.names, self.procs)):
            rows.append({
                "model": name,
                "submitted_at": self.submitted_at[j],
                "events_scored": pr.t,
                "e_value": pr.e_value,
                "max_e": math.exp(min(pr.max_log_e, 700.0)),
                "evidence": float(ev[j]),
                "bar_now": self.fdr.bar(j),
                "certified": self.fdr.rejected[j],
                "certified_at": self.certified_at[j],
            })
        return sorted(rows, key=lambda r: (not r["certified"], -r["e_value"]))
