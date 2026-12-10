"""Second market, free data: are Kalshi daily-high-temperature prices miscalibrated, and does a recalibrated price pass the gate?

Data: settled KXHIGH* markets and hourly candlesticks from Kalshi's public read-only API (no key). The market price is the bid/ask
midpoint of the last hourly candle at least 24 hours before close. The candidate is that price passed through a logistic
recalibration fitted on EARLIER events only. The unit of analysis is the event (one city-day), because the markets inside an event
are mutually exclusive and not independent. Everything is cached under data_cache/kalshi/. Not betting advice.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from ladder_holdout.adapters import binary_scaled_paired_diffs, holdout_commitment, scaled_step  # noqa: E402
from ladder_holdout.paired_gate import PairedGate  # noqa: E402

API = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = ["KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHLAX", "KXHIGHDEN"]
CACHE = root / "data_cache" / "kalshi"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ladder-holdout/0.2 (read-only research)"}), timeout=30) as r:
                return json.load(r)
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def settled(series):
    f = CACHE / f"{series}_settled.json"
    if f.exists():
        return json.loads(f.read_text())
    out, cur = [], ""
    while True:
        d = get(f"{API}/markets?status=settled&series_ticker={series}&limit=1000" + (f"&cursor={cur}" if cur else ""))
        if not d:
            break
        out += d["markets"]
        cur = d.get("cursor") or ""
        if not cur:
            break
    f.write_text(json.dumps(out))
    return out


def price_24h_before(series, m):
    f = CACHE / "px" / f"{m['ticker']}.json"
    if f.exists():
        return json.loads(f.read_text())
    close = dt.datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")).timestamp()
    end = int(close - 86400)
    d = get(f"{API}/series/{series}/markets/{m['ticker']}/candlesticks?start_ts={end - 86400}&end_ts={end}&period_interval=60")
    px = None
    for c in reversed((d or {}).get("candlesticks", [])):
        try:
            bid, ask = float(c["yes_bid"]["close_dollars"]), float(c["yes_ask"]["close_dollars"])
        except (KeyError, TypeError, ValueError):
            continue
        if ask > 0 and ask >= bid:
            px = (bid + ask) / 2
            break
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(px))
    return px


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def fit_recal(p, y, iters=4000, lr=0.3):
    X = np.stack([np.ones_like(p), logit(p)], axis=1)
    w = np.array([0.0, 1.0])
    for _ in range(iters):
        q = 1 / (1 + np.exp(-X @ w))
        w -= lr * X.T @ (q - y) / len(y)
    return w


def apply_recal(w, p):
    return 1 / (1 + np.exp(-(w[0] + w[1] * logit(p))))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SERIES:
        for m in settled(s):
            if m.get("result") not in ("yes", "no"):
                continue
            px = price_24h_before(s, m)
            if px is None:
                continue
            rows.append((m["close_time"], m["event_ticker"], px, 1.0 if m["result"] == "yes" else 0.0))
    rows.sort()
    t = np.array([r[0] for r in rows]); ev = np.array([r[1] for r in rows]); p = np.array([r[2] for r in rows]); y = np.array([r[3] for r in rows])
    cut = np.sort(np.unique(t))[int(0.6 * len(np.unique(t)))]
    dev, hold = t < cut, t >= cut
    # calibration table on all data
    bins = [0, 0.05, 0.15, 0.35, 0.65, 0.85, 0.95, 1.0001]
    cal = []
    rng = np.random.default_rng(0)
    ev_ids, ev_idx = np.unique(ev, return_inverse=True)
    ev_members = [np.where(ev_idx == j)[0] for j in range(len(ev_ids))]
    boot_draws = [np.concatenate([ev_members[j] for j in rng.integers(0, len(ev_ids), len(ev_ids))]) for _ in range(2000)]  # resample whole events
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (p >= lo) & (p < hi)
        if k.sum():
            gaps = []  # yes_rate - mean_price in this bin, per event-clustered bootstrap draw
            for idx in boot_draws:
                kk = k[idx]
                if kk.sum():
                    gaps.append(y[idx][kk].mean() - p[idx][kk].mean())
            cal.append({"price_bin": [lo, min(hi, 1.0)], "n": int(k.sum()), "mean_price": float(p[k].mean()), "yes_rate": float(y[k].mean()),
                        "gap_yes_rate_minus_price": float(y[k].mean() - p[k].mean()),
                        "gap_ci95_event_bootstrap": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]})
    w = fit_recal(p[dev], y[dev])
    q = apply_recal(w, p)
    # event-level paired differences (mean over the event's markets)
    def event_diffs(mask):
        d = binary_scaled_paired_diffs(q[mask], p[mask], y[mask])
        e = ev[mask]
        keys = np.unique(e)
        return keys, np.array([d[e == k].mean() for k in keys])
    dkeys, ddiff = event_diffs(dev)
    hkeys, hdiff = event_diffs(hold)
    step_scaled = 4.0 * ddiff.std(ddof=1) / np.sqrt(len(hkeys))
    nonce = b"demo-nonce-not-secret"
    commitment = holdout_commitment([str(k) for k in hkeys], np.zeros(len(hkeys), dtype=np.int8), nonce)
    gate = PairedGate(commitment, len(hkeys), step_scaled, max_queries=5)
    r = gate.query(hdiff)
    hb = [hdiff[rng.integers(0, len(hdiff), len(hdiff))].mean() for _ in range(5000)]
    res = {"holdout_mean_scaled_diff_ci95_event_bootstrap": [float(np.percentile(hb, 2.5)), float(np.percentile(hb, 97.5))], "series": SERIES, "n_markets": int(len(y)), "n_events_dev": int(len(dkeys)), "n_events_holdout": int(len(hkeys)), "split_close_time": str(cut),
           "calibration_all": cal, "recalibration_weights_intercept_slope": [float(w[0]), float(w[1])],
           "holdout_mean_scaled_diff_event_level": float(hdiff.mean()), "gate_step_scaled": float(step_scaled),
           "gate_accepted": bool(r.accepted), "released_gain_scaled": float(r.released_gain)}
    (root / "results" / "kalshi_calibration.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
