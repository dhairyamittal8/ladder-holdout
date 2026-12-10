"""Sequential model-search agent: greedy holdout vs the paired gate. SYNTHETIC.

The agent hill-climbs. Each step it proposes a variant of its current best
model and asks the holdout whether the variant is better. A proposal has a
true gain `delta` relative to the current best (negative loss change = better):
  - with probability P_REAL it is a real improvement, delta = -REAL_GAIN
  - otherwise delta ~ Normal(0, JITTER), i.e. mostly harmless or slightly
    harmful variants.
Per-match paired differences are delta + eta_i with eta_i ~ Normal(0, SIGMA_P),
independent across proposals (variants differ on matches in unrelated ways).

Greedy policy: accept if the holdout's mean paired difference is below 0.
Gated policy: accept only through PairedGate (mean below -step).

After K proposals we compare what the holdout CLAIMS the agent gained (sum of
observed gains at accepted steps) with what it TRULY gained (sum of true gains
of accepted variants). Claimed minus true is the optimism.

Assumed, not measured: SIGMA_P, JITTER, P_REAL, REAL_GAIN. n is Soccer Quant's
test size. This does not show anything about real models.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ladder_holdout.paired_gate import PairedGate  # noqa: E402

N = 22_956
SIGMA_P = 0.05
JITTER = 0.0004
P_REAL = 0.03
REAL_GAIN = 0.002
K = 200
TRIALS = 100
SE = SIGMA_P / math.sqrt(N)
POLICIES = {"greedy (step 0)": 0.0, "gate 2 SE": 2 * SE, "gate 3 SE": 3 * SE, "gate 4 SE": 4 * SE}


def run(step: float, rng: np.random.Generator) -> tuple[float, float, int]:
    gate = None if step == 0.0 else PairedGate("c" * 64, N, step, K)
    claimed = true = 0.0
    accepted_n = 0
    for _ in range(K):
        delta = -REAL_GAIN if rng.random() < P_REAL else rng.normal(0.0, JITTER)
        diffs = delta + rng.normal(0.0, SIGMA_P, N)
        if gate is None:
            m = float(diffs.mean())
            if m < 0.0:
                claimed += -m
                true += -delta
                accepted_n += 1
        else:
            r = gate.query(diffs)
            if r.accepted:
                claimed += r.released_gain
                true += -delta
                accepted_n += 1
    return claimed, true, accepted_n


def main() -> None:
    rows = []
    for name, step in POLICIES.items():
        cl, tr, ac = [], [], []
        for t in range(TRIALS):
            rng = np.random.default_rng(1000 + t)
            c, g, a = run(step, rng)
            cl.append(c)
            tr.append(g)
            ac.append(a)
        cl, tr, ac = map(np.array, (cl, tr, ac))
        opt = cl - tr
        rows.append(
            {
                "policy": name,
                "step": step,
                "accepted_mean": float(ac.mean()),
                "claimed_gain_mean": float(cl.mean()),
                "true_gain_mean": float(tr.mean()),
                "optimism_mean": float(opt.mean()),
                "optimism_sd": float(opt.std(ddof=1)),
                "runs_with_negative_true_gain": int((tr < 0).sum()),
            }
        )
    out = {
        "synthetic": True,
        "n": N,
        "assumed": {"sigma_p": SIGMA_P, "jitter": JITTER, "p_real": P_REAL,
                    "real_gain": REAL_GAIN, "k": K, "trials": TRIALS, "se": SE},
        "rows": rows,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/search_agent.json").write_text(json.dumps(out, indent=2))
    print(f"SYNTHETIC. n={N}, K={K} proposals, {TRIALS} trials, SE={SE:.5f}")
    print(f"{'policy':16} {'accepted':>8} {'claimed':>9} {'true':>9} {'optimism':>9} {'sd':>7} {'true<0':>7}")
    for r in rows:
        print(f"{r['policy']:16} {r['accepted_mean']:>8.1f} {r['claimed_gain_mean']:>9.4f} "
              f"{r['true_gain_mean']:>9.4f} {r['optimism_mean']:>+9.4f} {r['optimism_sd']:>7.4f} "
              f"{r['runs_with_negative_true_gain']:>7}")


if __name__ == "__main__":
    main()
