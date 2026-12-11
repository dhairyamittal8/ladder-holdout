"""Synthetic: the same boosting attack against a plain holdout, the Ladder and Thresholdout.

Fair-coin labels, so every candidate built without the labels has true error 0.5. The attacker submits k random
candidates, keeps those whose *reported* error is below 0.5 (for the Ladder: those that lowered the released
score), then submits their majority vote. Reported: the score each mechanism gives that boosted candidate, minus
its true error 0.5 (0 = honest), and the score it gives a genuinely better candidate (true error 0.40).
Thresholdout also needs a training set: 2,000 further fair-coin labels the attacker can see.
Writes results/thresholdout.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ladder_holdout import LadderHoldout, default_step  # noqa: E402
from ladder_holdout.ladder import ThresholdoutHoldout  # noqa: E402

N = 2000
KS = [10, 100, 1000, 5000]
SEEDS = range(20)


def attack(k: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    hold = rng.integers(0, 2, N)
    train = rng.integers(0, 2, N)
    U = rng.integers(0, 2, (k, N))  # predictions on the holdout examples
    V = rng.integers(0, 2, (k, N))  # the same candidates' predictions on the training examples

    err_h = (U != hold).mean(1)
    keep = err_h < 0.5
    boost = (U[keep].mean(0) > 0.5).astype(int) if keep.any() else U[0]
    plain = float((boost != hold).mean())

    lad = LadderHoldout(hold, step=default_step(N), max_queries=k + 1)
    prev, kept = lad.best_reported, []
    for i in range(k):
        s = lad.query((U[i] != hold).astype(float))
        if s < prev:
            kept.append(i)
        prev = s
    boost_l = (U[kept].mean(0) > 0.5).astype(int) if kept else U[0]
    ladder = float(lad.query((boost_l != hold).astype(float)))

    th = ThresholdoutHoldout(hold, seed=seed, budget=k + 1)
    rep = np.array([th.query((U[i] != hold).astype(float), (V[i] != train).astype(float)) for i in range(k)])
    keep_t = rep < 0.5
    boost_h = (U[keep_t].mean(0) > 0.5).astype(int) if keep_t.any() else U[0]
    boost_t = (V[keep_t].mean(0) > 0.5).astype(int) if keep_t.any() else V[0]
    thr = th.query((boost_h != hold).astype(float), (boost_t != train).astype(float))
    return {"plain": plain - 0.5, "ladder": ladder - 0.5, "thresholdout": thr - 0.5,
            "thresholdout_holdout_uses": int(k + 1 - th.budget_left)}


def honest(seed: int) -> dict:
    rng = np.random.default_rng(10_000 + seed)
    hold, train = rng.integers(0, 2, N), rng.integers(0, 2, N)
    ph = np.where(rng.random(N) < 0.6, hold, 1 - hold)
    pt = np.where(rng.random(N) < 0.6, train, 1 - train)
    lad = LadderHoldout(hold, step=default_step(N), max_queries=2)
    th = ThresholdoutHoldout(hold, seed=seed)
    return {"plain": float((ph != hold).mean()), "ladder": lad.query((ph != hold).astype(float)),
            "thresholdout": th.query((ph != hold).astype(float), (pt != train).astype(float))}


def main() -> dict:
    rows = []
    for k in KS:
        res = [attack(k, s) for s in SEEDS]
        rows.append({"k": k, **{m: float(np.mean([r[m] for r in res])) for m in res[0]},
                     **{f"{m}_sd": float(np.std([r[m] for r in res], ddof=1)) for m in ("plain", "ladder", "thresholdout")}})
    hon = [honest(s) for s in SEEDS]
    out = {"synthetic": True, "n": N, "seeds": len(SEEDS), "ladder_step": default_step(N), "thresholdout": {"threshold": 0.04, "sigma": 0.01},
           "rows": rows, "honest_candidate_true_err": 0.40, "honest_reported": {m: float(np.mean([h[m] for h in hon])) for m in hon[0]}}
    (Path(__file__).resolve().parents[1] / "results" / "thresholdout.json").write_text(json.dumps(out, indent=1))
    print(f"{'k':>6} {'plain':>9} {'ladder':>9} {'thresholdout':>13} {'holdout uses':>13}")
    for r in rows:
        print(f"{r['k']:>6} {r['plain']:>+9.4f} {r['ladder']:>+9.4f} {r['thresholdout']:>+13.4f} {r['thresholdout_holdout_uses']:>13.1f}")
    print("honest 0.40 candidate reported as", {m: round(v, 3) for m, v in out["honest_reported"].items()})
    return out


if __name__ == "__main__":
    main()
