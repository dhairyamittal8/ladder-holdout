"""Back out per-match paired-loss noise from published 95% CIs, then size the gate.

Usage: python experiments/implied_noise.py PATH/TO/soccer_quant/reports/summary.json

Assumes each CI is approximately normal and symmetric: sd = (hi - lo) / (2*1.96)
* sqrt(n). The CI method is not stated in the summary, and a clustered or
block bootstrap would make this overstate the per-match noise. Treat results
as estimates, replaced later by sd computed from real per-match predictions.

For each noise level: step = 4 SE (family-wise false accept 0.0066 at 200
queries, from experiments/paired_gate.py) and the smallest true gain accepted
with 80% probability, (4 + 0.8416) SE.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

Z95 = 1.96
Z80 = 0.8416
STEP_SE = 4


def main(path: str) -> None:
    d = json.loads(Path(path).read_text())
    n = d["n_test_matches"]
    root_n = math.sqrt(n)
    rows = []
    for r in d["scores_all"]:
        lo, hi = r["d_ll_low"], r["d_ll_high"]
        if hi == lo:
            continue
        sd = (hi - lo) / (2 * Z95) * root_n
        se = sd / root_n
        rows.append(
            {
                "comparison": f"{r['model']} vs Pinnacle opening",
                "implied_sd": sd,
                "se": se,
                "step_4se": STEP_SE * se,
                "mde_80": (STEP_SE + Z80) * se,
            }
        )
    out = {"n": n, "method": "sd=(hi-lo)/(2*1.96)*sqrt(n), normality assumed", "rows": rows}
    Path("results").mkdir(exist_ok=True)
    Path("results/implied_noise.json").write_text(json.dumps(out, indent=2))
    print(f"n={n}. step = {STEP_SE} SE; MDE80 = smallest true gain accepted 80% of the time")
    print(f"{'comparison':40} {'sd':>7} {'SE':>9} {'step':>9} {'MDE80':>9}")
    for r in rows:
        print(f"{r['comparison']:40} {r['implied_sd']:>7.4f} {r['se']:>9.5f} "
              f"{r['step_4se']:>9.5f} {r['mde_80']:>9.5f}")


if __name__ == "__main__":
    main(sys.argv[1])
