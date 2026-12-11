"""Ladder-gated holdout with a tamper-evident query log.

The holdout labels are committed to (SHA-256 of labels + secret nonce) before
any query. Every query is appended to a hash-chained log. The mechanism
answers with the Ladder algorithm of Blum & Hardt (2015): a new score is
released only if it beats the best released score by more than ``step``;
otherwise the previous best is repeated. That limits how much an adaptive
analyst can learn about the holdout, which is what stops holdout overfitting.

Losses must lie in [0, 1].
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from dataclasses import dataclass, field

import numpy as np


def commit(labels: np.ndarray, nonce: bytes) -> str:
    """Binding commitment to the holdout labels, publishable before any query."""
    h = hashlib.sha256()
    h.update(nonce)
    h.update(np.ascontiguousarray(labels).tobytes())
    return h.hexdigest()


def verify_commitment(labels: np.ndarray, nonce: bytes, digest: str) -> bool:
    return commit(labels, nonce) == digest


def default_step(n: int) -> float:
    """Step size scaling as n^(-1/3), the order used in the Ladder analysis."""
    return float(n) ** (-1.0 / 3.0)


@dataclass
class LadderHoldout:
    """Holds labels privately and answers loss queries through the Ladder."""

    labels: np.ndarray
    step: float
    max_queries: int
    nonce: bytes = field(default_factory=lambda: secrets.token_bytes(16))

    def __post_init__(self) -> None:
        if self.step <= 0:
            raise ValueError("step must be positive")
        if self.max_queries <= 0:
            raise ValueError("max_queries must be positive")
        self._best = 1.0
        self._n_queries = 0
        self._log: list[dict] = []
        self._head = "0" * 64
        self.commitment = commit(self.labels, self.nonce)

    @property
    def n_queries(self) -> int:
        return self._n_queries

    @property
    def best_reported(self) -> float:
        return self._best

    def query(self, losses: np.ndarray) -> float:
        """Submit per-example losses in [0,1] of a candidate on the holdout.

        Returns the released score (the Ladder's current best).
        """
        if self._n_queries >= self.max_queries:
            raise RuntimeError("query budget exhausted")
        losses = np.asarray(losses, dtype=float)
        if losses.shape != (len(self.labels),):
            raise ValueError("losses must have one entry per holdout example")
        if losses.min() < 0.0 or losses.max() > 1.0:
            raise ValueError("losses must lie in [0, 1]")
        empirical = float(losses.mean())
        improved = empirical < self._best - self.step
        if improved:
            # Round to a multiple of step so the released value carries little
            # more than one bit-ish of information about the holdout.
            self._best = round(empirical / self.step) * self.step
        self._n_queries += 1
        self._append_log(improved)
        return self._best

    def _append_log(self, improved: bool) -> None:
        entry = {
            "i": self._n_queries,
            "released": self._best,
            "improved": improved,
            "prev": self._head,
        }
        payload = json.dumps(entry, sort_keys=True).encode()
        self._head = hashlib.sha256(payload).hexdigest()
        entry["hash"] = self._head
        self._log.append(entry)

    @property
    def log(self) -> list[dict]:
        return list(self._log)

    def reveal(self) -> tuple[np.ndarray, bytes]:
        """Reveal labels and nonce so anyone can check the commitment."""
        return self.labels, self.nonce


def verify_log(log: list[dict]) -> bool:
    """Check a published query log's hash chain end to end."""
    head = "0" * 64
    for entry in log:
        body = {k: v for k, v in entry.items() if k != "hash"}
        if body["prev"] != head:
            return False
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if digest != entry["hash"]:
            return False
        head = digest
    return True


def ladder_error_bound(n: int, k: int) -> float:
    """Order of the Ladder leaderboard-error guarantee, (log(k n))^(1/3) / n^(1/3).

    Constants omitted: this is a scale, not a certified bound.
    """
    return (math.log(k * n) ** (1.0 / 3.0)) / (n ** (1.0 / 3.0))


@dataclass
class ThresholdoutHoldout:
    """Thresholdout (Dwork, Feldman, Hardt, Pitassi, Reingold and Roth, Science 2015) with the same commitment and log.

    Each query gives a candidate's per-example losses on a training set and on the holdout. If the two means agree
    to within a noisy threshold, the *training* mean is returned and the holdout leaks nothing; otherwise a noisy
    holdout mean is returned and one unit of the overfitting budget is spent. Defaults follow the paper's
    illustration (threshold 0.04, Laplace noise scale 0.01). Losses must lie in [0, 1].
    """

    labels: np.ndarray
    threshold: float = 0.04
    sigma: float = 0.01
    budget: int = 1000
    seed: int | None = None
    nonce: bytes = field(default_factory=lambda: secrets.token_bytes(16))

    def __post_init__(self) -> None:
        if self.threshold <= 0 or self.sigma <= 0 or self.budget <= 0:
            raise ValueError("threshold, sigma and budget must be positive")
        self._rng = np.random.default_rng(self.seed)
        self._noisy_t = self.threshold + self._rng.laplace(0, 2 * self.sigma)
        self._n_queries = 0
        self._log: list[dict] = []
        self._head = "0" * 64
        self.commitment = commit(self.labels, self.nonce)

    @property
    def budget_left(self) -> int:
        return self.budget

    def query(self, holdout_losses: np.ndarray, train_losses: np.ndarray) -> float:
        if self.budget <= 0:
            raise RuntimeError("overfitting budget exhausted")
        h = np.asarray(holdout_losses, dtype=float)
        t = np.asarray(train_losses, dtype=float)
        if h.shape != (len(self.labels),):
            raise ValueError("holdout losses must have one entry per holdout example")
        if min(h.min(), t.min()) < 0.0 or max(h.max(), t.max()) > 1.0:
            raise ValueError("losses must lie in [0, 1]")
        gap = abs(float(h.mean()) - float(t.mean()))
        over = gap > self._noisy_t + self._rng.laplace(0, 4 * self.sigma)
        if over:
            self.budget -= 1
            self._noisy_t = self.threshold + self._rng.laplace(0, 2 * self.sigma)
            answer = float(h.mean() + self._rng.laplace(0, self.sigma))
        else:
            answer = float(t.mean())
        self._n_queries += 1
        entry = {"i": self._n_queries, "released": answer, "used_holdout": bool(over), "prev": self._head}
        self._head = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        entry["hash"] = self._head
        self._log.append(entry)
        return answer

    @property
    def log(self) -> list[dict]:
        return list(self._log)
