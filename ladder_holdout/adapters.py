"""Adapters between football predictions and the gates.

Soccer Quant produces, per test match, 1X2 probabilities and the realised
outcome. The gates need per-match values in [-1, 1], so log loss is clipped
and rescaled by its maximum.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .ladder import commit

DEFAULT_CLIP = 0.01


def max_log_loss(clip_p: float = DEFAULT_CLIP) -> float:
    return -math.log(clip_p)


def outcome_log_loss(probs: np.ndarray, outcomes: np.ndarray, clip_p: float = DEFAULT_CLIP) -> np.ndarray:
    """Per-match log loss of the probability given to the realised outcome.

    probs: (n, 3) rows summing to ~1; outcomes: (n,) ints in {0, 1, 2}.
    Probabilities below clip_p are clipped, so the loss is at most -log(clip_p).
    """
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    if probs.ndim != 2 or probs.shape[1] != 3 or len(outcomes) != len(probs):
        raise ValueError("probs must be (n, 3) with one outcome per row")
    if outcomes.min() < 0 or outcomes.max() > 2:
        raise ValueError("outcomes must be 0, 1 or 2")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6) or probs.min() < 0:
        raise ValueError("each probability row must be non-negative and sum to 1")
    p = np.clip(probs[np.arange(len(outcomes)), outcomes], clip_p, 1.0)
    return -np.log(p)


def scaled_paired_diffs(
    cand_probs: np.ndarray,
    best_probs: np.ndarray,
    outcomes: np.ndarray,
    clip_p: float = DEFAULT_CLIP,
) -> np.ndarray:
    """Paired candidate-minus-best log-loss differences scaled into [-1, 1]."""
    diff = outcome_log_loss(cand_probs, outcomes, clip_p) - outcome_log_loss(best_probs, outcomes, clip_p)
    return diff / max_log_loss(clip_p)


def scaled_step(step_log_loss: float, clip_p: float = DEFAULT_CLIP) -> float:
    """Convert a step in log-loss units into the gate's scaled units."""
    return step_log_loss / max_log_loss(clip_p)


def holdout_commitment(match_ids: list[str], outcomes: np.ndarray, nonce: bytes) -> str:
    """Digest committing to the ordered match ids and outcomes of the holdout."""
    ids = hashlib.sha256("\n".join(match_ids).encode()).digest()
    return commit(np.concatenate([np.frombuffer(ids, dtype=np.uint8), np.asarray(outcomes, dtype=np.int8).view(np.uint8)]), nonce)


def binary_scaled_paired_diffs(cand_p, best_p, outcomes, clip_p: float = DEFAULT_CLIP) -> np.ndarray:
    """Paired candidate-minus-best binary log-loss differences scaled into [-1, 1].

    cand_p, best_p: probability of YES; outcomes: 1 if YES happened else 0. Same clipping and scale as the 1X2 adapter.
    """
    cand_p = np.clip(np.asarray(cand_p, dtype=float), clip_p, 1.0 - clip_p)
    best_p = np.clip(np.asarray(best_p, dtype=float), clip_p, 1.0 - clip_p)
    y = np.asarray(outcomes, dtype=float)
    if len(cand_p) != len(best_p) or len(best_p) != len(y) or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("need equal-length probabilities and 0/1 outcomes")

    def ll(p):
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    return (ll(cand_p) - ll(best_p)) / max_log_loss(clip_p)
