"""Synthetic demonstration: adaptive overfitting of a plain holdout vs the Ladder.

Setup (all synthetic): n holdout examples with fair-coin labels, so every
candidate that does not look at the holdout has true error exactly 0.5.
The analyst submits k random candidates, keeps those the mechanism's feedback
makes look useful, then submits a majority-vote 'boosted' candidate.

Plain holdout feedback = exact empirical error. Attacker keeps candidates
whose reported error is below 0.5 (the standard boosting attack).
Ladder feedback = released score. Attacker keeps candidates whose submission
made the released score drop (the strongest simple rule against a Ladder).

Reported metric: the score each mechanism would publish after k+1 queries,
minus the true error 0.5. A value of 0 means an honest leaderboard.
The plain holdout publishes the lowest empirical error it ever saw.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ladder_holdout import LadderHoldout, default_step  # noqa: E402

N = 2000
KS = [10, 100, 1000, 5000]
SEEDS = list(range(20))
STEPS = [0.0794, 0.04, 0.02, 0.01, 0.005, 0.0025]
SWEEP_K = 5000
TRUE_ERR = 0.5


def run_plain(U: np.ndarray, labels: np.ndarray) -> float:
    errs = (U != labels).mean(axis=1)
    keep = errs < 0.5
    boosted = (U[keep].mean(axis=0) > 0.5).astype(int) if keep.any() else U[0]
    boosted_err = float((boosted != labels).mean())
    return float(min(errs.min(), boosted_err))


def run_ladder(U: np.ndarray, labels: np.ndarray, step: float | None = None) -> float:
    step = default_step(len(labels)) if step is None else step
    h = LadderHoldout(labels, step=step, max_queries=len(U) + 1)
    prev = h.best_reported
    kept = []
    for i, u in enumerate(U):
        score = h.query((u != labels).astype(float))
        if score < prev:
            kept.append(i)
        prev = score
    boosted = (U[kept].mean(axis=0) > 0.5).astype(int) if kept else U[0]
    return float(h.query((boosted != labels).astype(float)))


def honest_signal(seed: int) -> tuple[float, float]:
    """A genuinely better candidate (true error 0.40): does the Ladder see it?"""
    rng = np.random.default_rng(10_000 + seed)
    labels = rng.integers(0, 2, size=N)
    h = LadderHoldout(labels, step=default_step(N), max_queries=10)
    correct = rng.random(N) < 0.6
    pred = np.where(correct, labels, 1 - labels)
    released = h.query((pred != labels).astype(float))
    return released, h.step


def main() -> None:
    rows = []
    for k in KS:
        plain, lad = [], []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            labels = rng.integers(0, 2, size=N)
            U = rng.integers(0, 2, size=(k, N))
            plain.append(run_plain(U, labels) - TRUE_ERR)
            lad.append(run_ladder(U, labels) - TRUE_ERR)
        rows.append(
            {
                "k": k,
                "plain_mean": float(np.mean(plain)),
                "plain_sd": float(np.std(plain, ddof=1)),
                "ladder_mean": float(np.mean(lad)),
                "ladder_sd": float(np.std(lad, ddof=1)),
            }
        )
    # Step-size sweep: how fine can the Ladder's resolution get before this
    # particular attack starts to work? Empirical only, not a guarantee.
    sweep = []
    for step in STEPS:
        res = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            labels = rng.integers(0, 2, size=N)
            U = rng.integers(0, 2, size=(SWEEP_K, N))
            res.append(run_ladder(U, labels, step=step) - TRUE_ERR)
        sweep.append(
            {
                "step": step,
                "mean": float(np.mean(res)),
                "sd": float(np.std(res, ddof=1)),
                "worst": float(np.min(res)),
            }
        )
    sig = [honest_signal(s) for s in SEEDS]
    released = np.array([r for r, _ in sig])
    step = sig[0][1]
    out = {
        "synthetic": True,
        "n": N,
        "seeds": len(SEEDS),
        "step": step,
        "rows": rows,
        "step_sweep_k": SWEEP_K,
        "step_sweep": sweep,
        "honest_candidate_true_err": 0.40,
        "honest_released_mean": float(released.mean()),
        "honest_released_sd": float(released.std(ddof=1)),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/overfit_demo.json").write_text(json.dumps(out, indent=2))
    print(f"SYNTHETIC. n={N}, seeds={len(SEEDS)}, ladder step={step:.4f}")
    print("published score minus true error (0 = honest). mean (sd) over seeds")
    print(f"{'k':>6} {'plain holdout':>18} {'ladder':>18}")
    for r in rows:
        print(
            f"{r['k']:>6} {r['plain_mean']:>+10.4f} ({r['plain_sd']:.4f})"
            f" {r['ladder_mean']:>+10.4f} ({r['ladder_sd']:.4f})"
        )
    print(f"\nstep sweep at k={SWEEP_K}: published minus true error (worst = most optimistic seed)")
    print(f"{'step':>8} {'mean':>10} {'sd':>8} {'worst':>10}")
    for r in sweep:
        print(f"{r['step']:>8.4f} {r['mean']:>+10.4f} {r['sd']:>8.4f} {r['worst']:>+10.4f}")
    print(
        f"honest candidate, true error 0.40 -> ladder released "
        f"{out['honest_released_mean']:.3f} (sd {out['honest_released_sd']:.3f})"
    )


if __name__ == "__main__":
    main()
