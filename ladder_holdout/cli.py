"""Command line.

    ladder-holdout gate predictions.csv --kind 1x2 --out gate_log.json   # one-shot paired gate (below)
    ladder-holdout referee forecasts.csv [--null power|robust] [--max-changes 3] [--json out.json] # three-question anytime-valid referee
    ladder-holdout verify certificate.json                                # check a proof-of-edge certificate offline

referee CSV: one row per event, in time order. Columns `outcome` (0..K-1), `model_<k>` for each outcome k, and
either `odds_<k>` (decimal odds, margin included) or `market_<k>` (fair probabilities, e.g. an exchange mid),
using the same suffixes in the same order, e.g. model_h,model_d,model_a,odds_h,odds_d,odds_a.

gate CSV columns, one row per match or market:
  split      "dev" or "holdout" (dev rows set the noise level and step; the holdout is queried once)
  outcome    0/1/2 for kind 1x2 (home/draw/away) or 0/1 for kind binary (1 = YES)
  cand_*     candidate probabilities: cand_h,cand_d,cand_a for 1x2, or cand_p for binary
  best_*     incumbent (the thing to beat, e.g. de-vigged closing odds): best_h,best_d,best_a or best_p
The step defaults to 4 standard errors of the paired difference, estimated on dev rows at the holdout size. The accept/reject answer
and a hash-chained log are written; the log can be passed to `python -m ladder_holdout.market --gate-log`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import numpy as np

from .adapters import binary_scaled_paired_diffs, holdout_commitment, max_log_loss, scaled_paired_diffs, scaled_step
from .paired_gate import PairedGate


def _load(path: str, kind: str):
    rows = list(csv.DictReader(open(path, newline="")))
    cols = ("h", "d", "a") if kind == "1x2" else ("p",)
    need = ["split", "outcome"] + [f"cand_{c}" for c in cols] + [f"best_{c}" for c in cols]
    missing = [c for c in need if c not in rows[0]]
    if missing:
        raise SystemExit(f"missing CSV columns: {missing}")
    split = np.array([r["split"] for r in rows])
    y = np.array([int(r["outcome"]) for r in rows])
    cand = np.array([[float(r[f"cand_{c}"]) for c in cols] for r in rows])
    best = np.array([[float(r[f"best_{c}"]) for c in cols] for r in rows])
    return split, y, cand, best


def run_gate(path: str, kind: str, step_log_loss: float | None, max_queries: int = 10) -> dict:
    split, y, cand, best = _load(path, kind)
    dev, hold = split == "dev", split == "holdout"
    if dev.sum() < 30 or hold.sum() < 30:
        raise SystemExit("need at least 30 dev rows and 30 holdout rows")
    diff = (lambda m: scaled_paired_diffs(cand[m], best[m], y[m])) if kind == "1x2" else (lambda m: binary_scaled_paired_diffs(cand[m, 0], best[m, 0], y[m]))
    dev_d, hold_d = diff(dev), diff(hold)
    n_hold = int(hold.sum())
    step = (scaled_step(step_log_loss) if step_log_loss else 4.0 * float(dev_d.std(ddof=1)) / math.sqrt(n_hold))
    step = max(step, 1e-12)  # identical predictions give zero noise; keep the step positive so the gate cleanly rejects
    ids = [str(i) for i in np.where(hold)[0]]
    commitment = holdout_commitment(ids, y[hold], nonce=b"cli-demo-nonce")
    gate = PairedGate(commitment, n_hold, step, max_queries)
    res = gate.query(hold_d)
    return {"kind": kind, "n_dev": int(dev.sum()), "n_holdout": n_hold, "step_log_loss": step * max_log_loss(), "accepted": bool(res.accepted),
            "released_gain_log_loss": res.released_gain * max_log_loss(), "mean_holdout_diff_log_loss": float(hold_d.mean() * max_log_loss()), "log": gate.log}


def _load_referee(path: str):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise SystemExit("empty CSV")
    cols = list(rows[0].keys())
    sfx = [c[len("model_"):] for c in cols if c.startswith("model_")]
    if len(sfx) < 2 or "outcome" not in cols:
        raise SystemExit("need an `outcome` column and at least two `model_<k>` columns (optional `period`, e.g. the season)")
    if all(f"odds_{k}" in cols for k in sfx):
        mk, kw = "odds_", "odds"
    elif all(f"market_{k}" in cols for k in sfx):
        mk, kw = "market_", "market_probs"
    else:
        raise SystemExit(f"need odds_<k> or market_<k> columns for every model suffix {sfx}")
    p = np.array([[float(r[f"model_{k}"]) for k in sfx] for r in rows])
    m = np.array([[float(r[mk + k]) for k in sfx] for r in rows])
    y = np.array([int(r["outcome"]) for r in rows])
    out = {kw: m}
    if "period" in cols:
        out["periods"] = [r["period"] for r in rows]
    return p, y, out


def run_referee(path: str, null: str = "power", alpha: float = 0.05, max_changes: int = 0) -> dict:
    from .referee import referee
    p, y, market = _load_referee(path)
    return referee(p, y, alpha=alpha, null=null, max_changes=max_changes, **market)


def run_verify(path: str, require_anchors: bool = False) -> tuple[bool, str]:
    from .ledger import verify_certificate
    v = verify_certificate(json.load(open(path)), require_anchors=require_anchors)
    lines = [v.text()]
    if v.recomputed:
        lines.append(f"  anchored commitments: {v.recomputed['anchored_commits']} of {v.recomputed['events']} settled")
        lines += [f"  check anchor: head {a['head'][:16]}... published at {a['where']!r} before {a['at']}" for a in v.recomputed["anchors"]]
    return v.ok, "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ladder-holdout")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="run candidate-vs-incumbent predictions through the paired gate")
    g.add_argument("csv")
    g.add_argument("--kind", choices=["1x2", "binary"], default="1x2")
    g.add_argument("--step", type=float, help="step in log-loss units (default: 4 SE from dev rows)")
    g.add_argument("--out", help="write the hash-chained gate log (JSON) here")
    rf = sub.add_parser("referee", help="anytime-valid test of a forecaster against market odds or prices")
    rf.add_argument("csv")
    rf.add_argument("--null", choices=["point", "power", "shin", "robust"], default="power",
                    help="de-vig family the model has to beat (only used with odds_ columns)")
    rf.add_argument("--max-changes", type=int, default=0,
                    help="let the bookmaker's de-vig member change this many times (drifting bias)")
    rf.add_argument("--alpha", type=float, default=0.05)
    rf.add_argument("--json", help="write the full result here")
    vf = sub.add_parser("verify", help="recompute and check a proof-of-edge certificate")
    vf.add_argument("certificate")
    vf.add_argument("--require-anchors", action="store_true", help="fail unless every commitment was anchored before its event")
    a = ap.parse_args(argv)
    if a.cmd == "referee":
        r = run_referee(a.csv, a.null, a.alpha, a.max_changes)
        print(f"{r['events']} events. Research output only, not advice.")
        print(r["verdict"])
        if a.json:
            json.dump(r, open(a.json, "w"), indent=1, default=float)
            print(f"full result written to {a.json}")
        return 0
    if a.cmd == "verify":
        ok, text = run_verify(a.certificate, a.require_anchors)
        print(text)
        return 0 if ok else 1
    r = run_gate(a.csv, a.kind, a.step)
    verdict = "ACCEPTED" if r["accepted"] else "REJECTED"
    print(f"{verdict}: mean holdout log-loss difference (candidate minus incumbent) {r['mean_holdout_diff_log_loss']:+.5f}; step {r['step_log_loss']:.5f}; n_holdout={r['n_holdout']}")
    if r["accepted"]:
        print(f"released gain (rounded to the step): {r['released_gain_log_loss']:.5f} log-loss units. Research output only, not advice.")
    if a.out:
        json.dump(r["log"], open(a.out, "w"), indent=1)
        print(f"gate log written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
