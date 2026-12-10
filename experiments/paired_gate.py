"""Operating curve of a thresholded paired-loss gate at Soccer Quant's test size.

The gate is the Ladder applied to the paired per-match loss difference between
a candidate and the current best model: a candidate is accepted only if its
mean paired loss is lower by more than `step`. With Gaussian per-match
differences of sd SIGMA_D, the mean over n matches is exactly
Normal(true_diff, SIGMA_D^2 / n), so trials sample that mean directly.

ASSUMPTIONS (not measured): SIGMA_D = 0.15 log-loss units per match. This must
be replaced by the sd of real paired differences from the walk-forward
predictions before any conclusion is drawn about Soccer Quant.

Scope: false accepts of non-adaptive no-skill candidates, plus power for a
single candidate. It does NOT test an adaptive attacker.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

N = 22_956
SIGMA_D = 0.15
SE = SIGMA_D / math.sqrt(N)
KS = [10, 50, 200]
STEP_MULTS = [2, 3, 4, 5]
TRIALS = 20_000
DELTAS = [0.002, 0.004, 0.006]


def phi_upper(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for k in KS:
        for m in STEP_MULTS:
            step = m * SE
            means = rng.normal(0.0, SE, size=(TRIALS, k))  # no-skill candidates
            sim = float((means < -step).any(axis=1).mean())
            closed = 1 - (1 - phi_upper(m)) ** k
            rows.append({"k": k, "step_in_SE": m, "step": step, "false_accept_sim": sim,
                         "false_accept_closed_form": closed})
    power = []
    for m in STEP_MULTS:
        step = m * SE
        for d in DELTAS:
            means = rng.normal(-d, SE, size=TRIALS)  # true improvement of d
            power.append({"step_in_SE": m, "step": step, "true_gain": d,
                          "accept_sim": float((means < -step).mean()),
                          "accept_closed_form": phi_upper(m - d / SE)})
    out = {"synthetic": True, "n": N, "sigma_d_assumed": SIGMA_D, "se": SE,
           "trials": TRIALS, "false_accept": rows, "power": power}
    Path("results").mkdir(exist_ok=True)
    Path("results/paired_gate.json").write_text(json.dumps(out, indent=2))
    print(f"SYNTHETIC, sigma_d ASSUMED {SIGMA_D}. n={N}, SE of mean diff = {SE:.5f}")
    print("\nfamily-wise false accept (no-skill candidates): sim / closed form")
    print(f"{'k':>5} {'step/SE':>8} {'step':>8} {'sim':>9} {'closed':>9}")
    for r in rows:
        print(f"{r['k']:>5} {r['step_in_SE']:>8} {r['step']:>8.4f} "
              f"{r['false_accept_sim']:>9.4f} {r['false_accept_closed_form']:>9.4f}")
    print("\nprobability a single candidate with a true gain is accepted: sim / closed form")
    print(f"{'step/SE':>8} {'step':>8} {'gain':>7} {'sim':>8} {'closed':>8}")
    for r in power:
        print(f"{r['step_in_SE']:>8} {r['step']:>8.4f} {r['true_gain']:>7.3f} "
              f"{r['accept_sim']:>8.3f} {r['accept_closed_form']:>8.3f}")


if __name__ == "__main__":
    main()
