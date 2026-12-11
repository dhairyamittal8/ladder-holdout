"""Command line.

    ladder-holdout gate predictions.csv --kind 1x2 --out gate_log.json   # one-shot paired gate (below)
    ladder-holdout referee forecasts.csv [--null power|robust] [--max-changes 3 | --per-match] [--json out.json] # three-question anytime-valid referee
    ladder-holdout verify certificate.json                                # check a proof-of-edge certificate offline
    ladder-holdout ledger init book.json --model elo --null robust        # a proof-of-edge ledger kept on disk
    ladder-holdout ledger commit book.json --csv forecasts.csv            # event_id,starts_at,model_<k>... (before kick-off)
    ladder-holdout ledger settle book.json --csv results.csv              # event_id,outcome,odds_<k> or market_<k>
    ladder-holdout ledger anchor book.json [--where "git commit 1a2b3c"]  # print the head / record where you published it
    ladder-holdout ledger status|certify book.json [--out cert.json]
    ladder-holdout leaderboard many_models.csv [--max-models 50]       # many models at once, FDR-controlled
    ladder-holdout edgemap forecasts.csv                               # where is the edge? segments, FDR-controlled
    ladder-holdout detect forecasts.csv [--horizon 5000]               # when did an edge start? change detection
    ladder-holdout report forecasts.csv --out report.html              # all of the above on one self-contained page

leaderboard CSV: like the referee CSV, but with one block of columns per model, named m.<model>.<k> (for example
m.elo.h,m.elo.d,m.elo.a). Leave a model's cells empty for events before it was submitted (or that it sat out).
Certification uses asynchronous e-LOND, so the expected share of certified models with no edge stays below alpha
however many models are tried and however their results depend on each other.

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


def _outcome_labels(path: str) -> list[str]:
    with open(path, newline="") as f:
        cols = next(csv.reader(f), [])
    return [c[len("model_"):] for c in cols if c.startswith("model_")]


def _load_referee(path: str, need_outcome: bool = True):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise SystemExit("empty CSV")
    cols = list(rows[0].keys())
    sfx = [c[len("model_"):] for c in cols if c.startswith("model_")]
    if len(sfx) < 2 or (need_outcome and "outcome" not in cols):
        raise SystemExit("need an `outcome` column and at least two `model_<k>` columns (optional `period`, e.g. the"
                         " season, and `batch`, e.g. the matchday)")
    books = [c[len("odds_"):-len(sfx[0]) - 1] for c in cols
             if c.startswith("odds_") and c.endswith("_" + sfx[0]) and c != f"odds_{sfx[0]}"]
    books = [b for b in books if b and all(f"odds_{b}_{k}" in cols for k in sfx)]
    if all(f"odds_{k}" in cols for k in sfx):
        mk, kw = "odds_", "odds"
    elif all(f"market_{k}" in cols for k in sfx):
        mk, kw = "market_", "market_probs"
    elif books:
        mk, kw = None, "odds"
    else:
        raise SystemExit(f"need odds_<k> or market_<k> columns for every model suffix {sfx}"
                         " (or odds_<bookmaker>_<k> for one or more bookmakers; optional close_<k> for closing odds)")
    p = np.array([[float(r[f"model_{k}"]) for k in sfx] for r in rows])
    if mk is None:
        m = {b: np.array([[float(r[f"odds_{b}_{k}"]) for k in sfx] for r in rows]) for b in books}
    else:
        m = np.array([[float(r[mk + k]) for k in sfx] for r in rows])
    y = np.array([int(r["outcome"]) for r in rows]) if "outcome" in cols else None
    out = {kw: m}
    if "period" in cols:
        out["periods"] = [r["period"] for r in rows]
    if "batch" in cols:
        out["batches"] = [r["batch"] for r in rows]
    if all(f"close_{k}" in cols for k in sfx):
        out["closing"] = np.array([[float(r[f"close_{k}"]) for k in sfx] for r in rows])
    return p, y, out


def run_referee(path: str, null: str = "power", alpha: float = 0.05, max_changes: int = 0,
                per_match: bool = False) -> dict:
    from .referee import referee
    p, y, market = _load_referee(path)
    return referee(p, y, alpha=alpha, null=null, max_changes=max_changes, labels=_outcome_labels(path),
                   per_match=per_match, **market)


def run_leaderboard(path: str, null: str = "robust", alpha: float = 0.05, max_changes: int = 0,
                    max_models: int | None = None, scope: str = "model", per_match: bool = False) -> dict:
    from .eprocess import NullFamily
    from .multiple import Leaderboard, uniform_gamma
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise SystemExit("empty CSV")
    cols = list(rows[0].keys())
    models: dict[str, list[str]] = {}
    for c in cols:
        if c.startswith("m.") and c.count(".") >= 2:
            name, k = c[2:].rsplit(".", 1)
            models.setdefault(name, []).append(k)
    if not models or "outcome" not in cols:
        raise SystemExit("need an `outcome` column and model columns named m.<model>.<k>")
    sfx = next(iter(models.values()))
    if any(v != sfx for v in models.values()):
        raise SystemExit("every model needs the same outcome columns, in the same order")
    books = [c[len("odds_"):-len(sfx[0]) - 1] for c in cols
             if c.startswith("odds_") and c.endswith("_" + sfx[0]) and c != f"odds_{sfx[0]}"]
    books = [b for b in books if b and all(f"odds_{b}_{k}" in cols for k in sfx)]
    if all(f"odds_{k}" in cols for k in sfx):
        mk, kw = "odds_", "odds"
    elif all(f"market_{k}" in cols for k in sfx):
        mk, kw = "market_", "market_probs"
    elif books:
        mk, kw = None, "odds"
    else:
        raise SystemExit(f"need odds_<k> or market_<k> columns for the suffixes {sfx}"
                         " (or odds_<bookmaker>_<k> for one or more bookmakers)")
    fam = {"point": NullFamily.point, "power": NullFamily.power, "shin": NullFamily.shin, "robust": NullFamily.robust}[null]()
    board = Leaderboard(alpha=alpha, null=fam, max_changes=max_changes, scope=scope, per_match=per_match,
                        gamma=uniform_gamma(max_models) if max_models else None)
    log = []
    for i, r in enumerate(rows):
        fc = {}
        for name in models:
            cells = [r[f"m.{name}.{k}"].strip() for k in sfx]
            if all(cells):
                if name not in board.names:
                    board.submit(name)
                fc[name] = [float(x) for x in cells]
            elif any(cells):
                raise SystemExit(f"row {i + 1}: model {name} has some but not all of its cells")
        if not fc:
            continue
        if mk is None:
            mkt = {b: [float(r[f"odds_{b}_{k}"]) for k in sfx] for b in books}
        else:
            mkt = [float(r[mk + k]) for k in sfx]
        new = board.event(int(r["outcome"]), fc, period=r.get("period"), batch=r.get("batch"), **{kw: mkt})
        log += [{"model": m, "event": i + 1} for m in new]
    if "batch" in cols:
        log += [{"model": m, "event": len(rows)} for m in board.flush()]
    return {"events": len(rows), "models": len(board.names), "alpha": alpha, "scope": scope, "certified_log": log,
            **({"books": books} if mk is None else {}),
            **({"batches": len(board._done_labels)} if "batch" in cols else {}),
            "table": board.table(),
            "gamma": f"equal shares 1/{max_models}" if max_models else "default (number of models not fixed)"}


def run_edgemap(path: str, null: str = "robust", alpha: float = 0.05, per_match: bool = False) -> dict:
    from .edgemap import edge_map
    from .eprocess import NullFamily
    p, y, market = _load_referee(path)
    market.pop("closing", None)
    fam = {"point": NullFamily.point, "power": NullFamily.power, "shin": NullFamily.shin, "robust": NullFamily.robust}[null]()
    return edge_map(p, y, alpha=alpha, null=fam, per_match=per_match, **market)


def run_detect(path: str, null: str = "point", alpha: float = 0.05, horizon: int | None = None,
               window: int | None = None, per_match: bool = False) -> dict:
    from .detect import detect
    from .eprocess import NullFamily
    p, y, market = _load_referee(path)
    market.pop("periods", None)
    market.pop("closing", None)
    fam = {"point": NullFamily.point, "power": NullFamily.power, "shin": NullFamily.shin, "robust": NullFamily.robust}[null]()
    if window is None and len(fam.params) > 1 and "batches" not in market and not per_match:
        window = 2000  # bounds time and memory for a composite null; still valid
    r = detect(p, y, alpha=alpha, horizon=horizon, null=fam, window=window, per_match=per_match, **market)
    r.pop("path")
    return r | {"null": null, "window": window}


def run_verify(path: str, require_anchors: bool = False, as_of: str | None = "now",
               require_committed_prices: bool = False, published: str | None = None) -> tuple[bool, str]:
    from datetime import datetime, timezone

    from .ledger import verify_certificate
    if as_of == "now":
        as_of = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        cert = json.load(open(path))
    except json.JSONDecodeError as exc:
        return False, f"INVALID certificate: not valid JSON ({exc})"
    heads = None
    if published:
        heads = [w for w in open(published).read().split() if len(w) == 64]
    v = verify_certificate(cert, require_anchors=require_anchors, as_of=as_of,
                           require_committed_prices=require_committed_prices, published_heads=heads)
    lines = [v.text()]
    if v.recomputed:
        lines.append(f"  checked as of {v.recomputed['checked_as_of']}; anchored commitments: "
                     f"{v.recomputed['anchored_commits']} of {v.recomputed['events']} settled; "
                     f"prices locked in before the event: {v.recomputed['committed_prices']}")
        lines += [f"  check anchor: head {a['head'][:16]}... published at {a['where']!r} before {a['at']}" for a in v.recomputed["anchors"]]
    return v.ok, "\n".join(lines)


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def run_ledger(a) -> int:
    """`ladder-holdout ledger ...`: a proof-of-edge ledger kept on disk across many sessions."""
    from pathlib import Path

    from .eprocess import NullFamily
    from .ledger import PrecommitLedger

    path = Path(a.ledger)
    if a.action == "init":
        if path.exists():
            raise SystemExit(f"{path} already exists; refusing to overwrite a ledger")
        fam = {"point": NullFamily.point(), "power": NullFamily.power(), "shin": NullFamily.shin(),
               "robust": NullFamily.robust()}[a.null]
        led = PrecommitLedger(model_name=a.model, alpha=a.alpha, null=fam, max_changes=a.max_changes)
        led.save(path)
        print(f"new ledger {path} (secrets in {path.with_suffix('.secrets.json')}: keep that file private)")
        print(f"genesis head {led.head}: publish it now, so this ledger cannot later be swapped for a luckier one")
        return 0
    led = PrecommitLedger.load(path)
    if a.action == "commit":
        rows = _csv_rows(a.csv) if a.csv else [{"event_id": a.event, "starts_at": a.starts_at, "probs": _floats(a.probs),
                                                "odds": _floats(a.odds) if a.odds else None,
                                                "market": _floats(a.market) if a.market else None}]
        for r in rows:
            rec = led.commit(r["event_id"], r["probs"], starts_at=r["starts_at"], odds=r.get("odds"), market_probs=r.get("market"))
            locked = " (price locked in)" if r.get("odds") or r.get("market") else ""
            print(f"committed {rec.event_id}: {rec.digest}{locked}")
    elif a.action == "settle":
        rows = _csv_rows(a.csv) if a.csv else [{"event_id": a.event, "outcome": a.outcome,
                                                "odds": _floats(a.odds) if a.odds else None,
                                                "market": _floats(a.market) if a.market else None}]
        for r in rows:
            led.settle(r["event_id"], int(r["outcome"]), odds=r.get("odds"), market_probs=r.get("market"))
            print(f"settled {r['event_id']}")
    elif a.action == "anchor":
        if a.where:
            led.note_anchor(a.where)
            print(f"recorded anchor of head {led.entries[-1]['anchored_head']} at {a.where!r}")
        else:
            print(led.anchor())
            return 0
    elif a.action == "status":
        s = led.summary()
        print(f"{s['events']} settled, {s['pending']} pending; e-value {s['e_value']:.4g}, anytime p {s['anytime_p']:.4g},"
              f" log-loss gain CS [{s['gain_cs_log_loss'][0]:+.4f}, {s['gain_cs_log_loss'][1]:+.4f}]; head {led.head}")
        return 0
    elif a.action == "certify":
        cert = led.certificate()
        json.dump(cert, open(a.out, "w"), indent=1)
        print(f"certificate written to {a.out}; check it with: ladder-holdout verify {a.out}")
        return 0
    led.save(path)
    return 0


def _csv_rows(path: str) -> list[dict]:
    """event_id, starts_at, model_<k>... for commits (add odds_<k> or market_<k> to lock in the price before the event);
    event_id, outcome, and odds_<k> or market_<k> (unless locked in) for settlements."""
    out = []
    for r in csv.DictReader(open(path, newline="")):
        row = {"event_id": r["event_id"]}
        sfx = [c[len("model_"):] for c in r if c.startswith("model_")]
        if sfx:
            row["probs"] = [float(r[f"model_{k}"]) for k in sfx]
            row["starts_at"] = r["starts_at"]
        if "outcome" in r:
            row["outcome"] = int(r["outcome"])
        odds = [c for c in r if c.startswith("odds_") and r[c] not in ("", None)]
        mk = [c for c in r if c.startswith("market_") and r[c] not in ("", None)]
        row["odds"] = [float(r[c]) for c in odds] if odds else None
        row["market"] = [float(r[c]) for c in mk] if mk else None
        out.append(row)
    return out


def main(argv=None) -> int:
    """Command-line entry point; bad input ends with a one-line error and exit code 2, not a traceback."""
    try:
        return _main(argv)
    except (ValueError, FileNotFoundError) as e:
        print(f"ladder-holdout: error: {e}", file=sys.stderr)
        return 2


def _main(argv=None) -> int:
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
    rf.add_argument("--per-match", action="store_true",
                    help="let the bookmaker pick any de-vig member, or mixture, on every match (covers --max-changes)")
    rf.add_argument("--alpha", type=float, default=0.05)
    rf.add_argument("--json", help="write the full result here")
    vf = sub.add_parser("verify", help="recompute and check a proof-of-edge certificate")
    vf.add_argument("certificate")
    vf.add_argument("--require-anchors", action="store_true", help="fail unless every commitment was anchored before its event")
    vf.add_argument("--require-committed-prices", action="store_true",
                    help="fail unless every settled event's odds were locked in at commit time")
    vf.add_argument("--published", help="text file of heads you found at the anchors' places (any 64-hex words)")
    vf.add_argument("--as-of", default="now",
                    help="clock for the 'finished but never settled' check (ISO time, or 'now'; default now)")
    lg = sub.add_parser("ledger", help="keep a proof-of-edge ledger on disk: init, commit, settle, anchor, status, certify")
    lg.add_argument("action", choices=["init", "commit", "settle", "anchor", "status", "certify"])
    lg.add_argument("ledger", help="ledger JSON file (its secrets live next to it in <name>.secrets.json)")
    lg.add_argument("--model", default="model")
    lg.add_argument("--null", choices=["point", "power", "shin", "robust"], default="power")
    lg.add_argument("--max-changes", type=int, default=0)
    lg.add_argument("--alpha", type=float, default=0.05)
    lg.add_argument("--csv", help="commit or settle many events from a CSV")
    lg.add_argument("--event")
    lg.add_argument("--probs", help="comma-separated forecast, e.g. 0.5,0.3,0.2")
    lg.add_argument("--starts-at", help="ISO time the event starts, e.g. 2027-01-05T20:00:00+00:00")
    lg.add_argument("--outcome", type=int)
    lg.add_argument("--odds", help="comma-separated decimal odds, margin included")
    lg.add_argument("--market", help="comma-separated fair prices")
    lg.add_argument("--where", help="for anchor: where the current head was published (records it in the chain)")
    lg.add_argument("--out", default="certificate.json")
    lb = sub.add_parser("leaderboard", help="many models against one market, certified with false discovery rate control")
    lb.add_argument("csv")
    lb.add_argument("--null", choices=["point", "power", "shin", "robust"], default="robust")
    lb.add_argument("--max-changes", type=int, default=0)
    lb.add_argument("--per-match", action="store_true", help="the bookmaker may re-shade every match")
    lb.add_argument("--alpha", type=float, default=0.05)
    lb.add_argument("--max-models", type=int, help="the most models that will ever be submitted (equal error shares)")
    lb.add_argument("--scope", choices=["model", "board"], default="model",
                    help="model: each model's own null, 'adds nothing to the market' (default); board: the market is "
                         "calibrated given everything on the board (more power; meant for models on different markets)")
    lb.add_argument("--json", help="write the full result here")
    em = sub.add_parser("edgemap", help="where is the edge? the information test per segment, with FDR control")
    em.add_argument("csv", help="same format as for referee")
    em.add_argument("--null", choices=["point", "power", "shin", "robust"], default="robust")
    em.add_argument("--per-match", action="store_true", help="the bookmaker may re-shade every match")
    em.add_argument("--alpha", type=float, default=0.05)
    em.add_argument("--json", help="write the full result here")
    dt = sub.add_parser("detect", help="when did an edge start? a change detector with a false-alarm bound")
    dt.add_argument("csv", help="same format as for referee")
    dt.add_argument("--horizon", type=int, help="events to cover with the false-alarm bound (default: the rows)")
    dt.add_argument("--null", choices=["point", "power", "shin", "robust"], default="point")
    dt.add_argument("--per-match", action="store_true", help="the bookmaker may re-shade every match")
    dt.add_argument("--alpha", type=float, default=0.05)
    dt.add_argument("--window", type=int, help="keep only the last N restarts")
    rp = sub.add_parser("report", help="one self-contained HTML page: referee, edge map and late-edge detector")
    rp.add_argument("csv", help="same format as for referee")
    rp.add_argument("--out", default="report.html")
    rp.add_argument("--title", default=None)
    rp.add_argument("--null", choices=["point", "power", "shin", "robust"], default="robust")
    rp.add_argument("--max-changes", type=int, default=0)
    rp.add_argument("--per-match", action="store_true")
    rp.add_argument("--alpha", type=float, default=0.05)
    pl = sub.add_parser("plan", help="how many events until a yes, if the model is right, half right, or has no edge")
    pl.add_argument("csv", help="model_<k> and odds_<k> (or market_<k>) for representative events; outcome not needed")
    pl.add_argument("--horizon", type=int, help="events to plan for (default: the rows, cycled if larger)")
    pl.add_argument("--null", choices=["point", "power", "shin", "robust"], default="robust")
    pl.add_argument("--max-changes", type=int, default=0)
    pl.add_argument("--per-match", action="store_true", help="plan for the per-match hull null")
    pl.add_argument("--alpha", type=float, default=0.05)
    pl.add_argument("--strengths", default="1,0.5,0", help="how right the model is assumed to be, comma separated")
    pl.add_argument("--sims", type=int, default=200)
    pl.add_argument("--json", help="write the full result here")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        from .plan import plan
        p, _, market = _load_referee(a.csv, need_outcome=False)
        market.pop("periods", None)
        market.pop("batches", None)
        market.pop("closing", None)
        if isinstance(market.get("odds"), dict):
            market["odds"] = next(iter(market["odds"].values()))  # plan against the first bookmaker
        r = plan(p, alpha=a.alpha, null=a.null, max_changes=a.max_changes, horizon=a.horizon, sims=a.sims,
                 per_match=a.per_match,
                 strengths=[float(x) for x in a.strengths.split(",")], **market)
        print(f"plan for {r['horizon']} events ({r['events_given']} given), bar e = {1 / a.alpha:g}, null {r['null']}"
              + (" (free to change on every match)" if r["per_match"] else "") + ","
              f" {r['sims']} simulated records per row. Planning only: it assumes the stated truth.")

        def when(d):
            if d["median_events"] is None:
                return f"chance of a yes {100 * d['chance_of_yes']:.0f}%"
            p80 = d["p80_events"]
            return (f"chance of a yes {100 * d['chance_of_yes']:.0f}%, half the time by event {d['median_events']},"
                    f" 80% by {p80 if p80 is not None else 'beyond the horizon'}")
        for row in r["rows"]:
            label = {1.0: "model exactly right", 0.0: "no edge (false alarm check)"}.get(
                row["strength"], f"{100 * row['strength']:.0f}% of its disagreement with the market real")
            print(f"  {label}:")
            print(f"    information: {when(row['information'])}")
            if "profit" in row:
                print(f"    profit:      {when(row['profit'])}")
        if a.json:
            json.dump(r, open(a.json, "w"), indent=1, default=float)
            print(f"full result written to {a.json}")
        return 0
    if a.cmd == "report":
        from pathlib import Path

        from .report import html_report
        p, y, market = _load_referee(a.csv)
        page = html_report(p, y, title=a.title or f"{Path(a.csv).name}: model vs market", alpha=a.alpha, null=a.null,
                           max_changes=a.max_changes, per_match=a.per_match, source_bytes=Path(a.csv).read_bytes(),
                           labels=_outcome_labels(a.csv), **market)
        Path(a.out).write_text(page, encoding="utf-8")
        print(f"report written to {a.out} ({len(y)} events). Open it in any browser; it needs no internet.")
        return 0
    if a.cmd == "detect":
        r = run_detect(a.csv, a.null, a.alpha, a.horizon, a.window, a.per_match)
        print(f"{r['events']} events" + (f" in {r['batches']} batches (settled a batch at a time)" if "batches" in r
                                         else "")
              + (f", against each of {len(r['books'])} bookmakers (hardest {r['hardest_book']})" if "books" in r else "")
              + (", the bookmaker free to change its margin removal on every match" if r.get("null_scope") == "per match"
                 else "")
              + f", {r['guarantee']}. Research output only, not advice.")
        if r["alarmed"]:
            print(f"  ALARM at event {r['alarm_at']}: the model started beating the market, "
                  f"most likely from about event {r['onset_estimate']} (an estimate)")
        else:
            print(f"  no alarm: log statistic {r['log_stat']:.2f}, alarm at {math.log(r['threshold']):.2f}")
        return 0
    if a.cmd == "edgemap":
        r = run_edgemap(a.csv, a.null, a.alpha, a.per_match)
        print(f"{r['segments']} segments, FDR level {a.alpha}, null {r['null_method']} ({r['null_size']} members"
              + (", free to change on every match" if r["per_match"] else "") + "). "
              "Segments are fixed in advance from pre-match information. Research output only, not advice.")
        for row in r["rows"]:
            mark = "CERTIFIED" if row["certified"] else ("" if row["tested"] else "too few events")
            gain = row.get("log_loss_gain")
            print(f"  {row['segment']:<28} {row['events']:>6} events  e {row['e_value']:>10.3g}  "
                  f"gain {gain if gain is not None else float('nan'):+.4f}  {mark}")
        if a.json:
            json.dump(r, open(a.json, "w"), indent=1, default=float)
            print(f"full result written to {a.json}")
        return 0
    if a.cmd == "leaderboard":
        r = run_leaderboard(a.csv, a.null, a.alpha, a.max_changes, a.max_models, a.scope, a.per_match)
        print(f"{r['events']} events, {r['models']} models, FDR level {a.alpha}, null scope {a.scope} ({r['gamma']})"
              + (f"; each model has to beat all {len(r['books'])} bookmakers ({', '.join(r['books'])})"
                 if "books" in r else "")
              + (f"; settled by matchday ({r['batches']} batches in the `batch` column), so results that move"
                 " together on a matchday cannot fake an edge" if "batches" in r else "")
              + ". Research output only, not advice.")
        what = "adjusted max e" if a.scope == "model" else "e"
        for row in r["table"]:
            mark = f"CERTIFIED at event {row['certified_at']}" if row["certified"] else f"needs {row['bar_now']:.3g}"
            hard = f"  hardest book {row['hardest_book']}" if "hardest_book" in row else ""
            print(f"  {row['model']:<20} scored {row['events_scored']:>6}  max e {row['max_e']:>10.3g}  "
                  f"{what} {row['evidence']:>9.3g}  {mark}{hard}")
        if a.json:
            json.dump(r, open(a.json, "w"), indent=1, default=float)
            print(f"full result written to {a.json}")
        return 0
    if a.cmd == "ledger":
        return run_ledger(a)
    if a.cmd == "referee":
        r = run_referee(a.csv, a.null, a.alpha, a.max_changes, a.per_match)
        print(f"{r['events']} events" + (f" in {r['batches']} batches (the `batch` column): every test is valid however"
                                         " results inside a batch depend on each other" if "batches" in r else "")
              + ". Research output only, not advice.")
        print(r["verdict"])
        if a.json:
            json.dump(r, open(a.json, "w"), indent=1, default=float)
            print(f"full result written to {a.json}")
        return 0
    if a.cmd == "verify":
        ok, text = run_verify(a.certificate, a.require_anchors, a.as_of, a.require_committed_prices, a.published)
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
