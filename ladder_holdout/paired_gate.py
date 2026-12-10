"""Paired-difference gate for model-search agents.

The owner commits to the holdout (a digest of its match ids and outcomes,
computed outside this class) before any query. The agent submits, for each
candidate, the per-match paired loss differences  candidate - current_best
on the holdout. The gate accepts only if the mean difference is below
-step, and then releases the gain rounded to a multiple of step. A rejection
releases nothing but "no", so rejected candidates leak one bit.

Differences must lie in [-1, 1] (rescale the loss first, e.g. clip
probabilities and divide log loss by its maximum).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    released_gain: float  # 0.0 when rejected
    queries_left: int


@dataclass
class PairedGate:
    holdout_commitment: str
    n: int
    step: float
    max_queries: int
    _n_queries: int = field(default=0, init=False)
    _log: list = field(default_factory=list, init=False)
    _head: str = field(default="0" * 64, init=False)

    def __post_init__(self) -> None:
        if self.step <= 0:
            raise ValueError("step must be positive")
        if self.n <= 0 or self.max_queries <= 0:
            raise ValueError("n and max_queries must be positive")

    def query(self, paired_diffs: np.ndarray) -> GateResult:
        if self._n_queries >= self.max_queries:
            raise RuntimeError("query budget exhausted")
        d = np.asarray(paired_diffs, dtype=float)
        if d.shape != (self.n,):
            raise ValueError("need one paired difference per holdout match")
        if d.min() < -1.0 or d.max() > 1.0:
            raise ValueError("paired differences must lie in [-1, 1]")
        mean = float(d.mean())
        accepted = bool(mean < -self.step)
        released = float(round(-mean / self.step) * self.step) if accepted else 0.0
        self._n_queries += 1
        self._append(accepted, released)
        return GateResult(accepted, released, self.max_queries - self._n_queries)

    def _append(self, accepted: bool, released: float) -> None:
        entry = {
            "i": self._n_queries,
            "commitment": self.holdout_commitment,
            "accepted": accepted,
            "released_gain": released,
            "prev": self._head,
        }
        self._head = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        entry["hash"] = self._head
        self._log.append(entry)

    @property
    def log(self) -> list[dict]:
        return list(self._log)
