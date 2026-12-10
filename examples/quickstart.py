"""Minimal end-to-end use of the paired gate on SYNTHETIC football-style data.

An agent proposes a better model than the current best; the gate accepts it and
releases the gain rounded to a multiple of the step. A no-change candidate is
rejected and releases nothing. Everything here is synthetic.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run straight from a clone, no install needed
from ladder_holdout import verify_log  # noqa: E402
from ladder_holdout.adapters import holdout_commitment, scaled_paired_diffs, scaled_step
from ladder_holdout.paired_gate import PairedGate

rng = np.random.default_rng(0)
n = 22_956
outcomes = rng.integers(0, 3, size=n)
match_ids = [f"m{i}" for i in range(n)]

# The owner commits to the holdout before any query and publishes this digest.
nonce = b"keep-this-secret!"
digest = holdout_commitment(match_ids, outcomes, nonce)

# A weak current best, and a candidate that puts extra mass on the true outcome.
best = np.full((n, 3), 1 / 3)
better = best.copy()
better[np.arange(n), outcomes] += 0.04
better /= better.sum(axis=1, keepdims=True)

gate = PairedGate(digest, n, step=scaled_step(0.004), max_queries=50)

r1 = gate.query(scaled_paired_diffs(better, best, outcomes))
r2 = gate.query(scaled_paired_diffs(best, best, outcomes))
print(f"better candidate: accepted={r1.accepted}, released gain (scaled)={r1.released_gain:.5f}")
print(f"unchanged model : accepted={r2.accepted}, released gain (scaled)={r2.released_gain:.5f}")
print(f"query log verifies: {verify_log(gate.log)}  (queries left: {r2.queries_left})")
