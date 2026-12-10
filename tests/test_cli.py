import csv

import numpy as np

from ladder_holdout import verify_log
from ladder_holdout.cli import run_gate


def _write(path, better: bool, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    best = rng.dirichlet([4, 3, 3], n)
    y = np.array([rng.choice(3, p=p) for p in best])
    cand = best.copy()
    if better:  # candidate sharpens toward the truth a little: genuinely better
        cand = 0.8 * best + 0.2 * np.eye(3)[y]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "outcome", "cand_h", "cand_d", "cand_a", "best_h", "best_d", "best_a"])
        for i in range(n):
            w.writerow(["dev" if i < n // 2 else "holdout", y[i], *cand[i], *best[i]])


def test_identical_model_rejected_and_log_verifies(tmp_path):
    p = tmp_path / "a.csv"
    _write(p, better=False)
    r = run_gate(str(p), "1x2", None)
    assert r["accepted"] is False and verify_log(r["log"])


def test_clearly_better_model_accepted(tmp_path):
    p = tmp_path / "b.csv"
    _write(p, better=True)  # uses outcome leakage on purpose: a model that is better by construction
    assert run_gate(str(p), "1x2", None)["accepted"] is True
