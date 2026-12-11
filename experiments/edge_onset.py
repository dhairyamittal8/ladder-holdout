"""An edge that starts late: how fast does each rule notice, and how often does it cry wolf?

Known-truth leagues, 12 seasons (4,560 matches), fair market prices (an exchange mid price, so the point null).
"No change" world: the market is the truth for the whole run and the model is a noisier forecaster (noise 0.2).
"Late edge" world: the same until the middle of the run; from then on the market sees the truth through noise of
sd 0.12 and the model gets a sharp new source (noise 0.03), so a real edge exists only in the second half.

Rules, all checked after every match:
  day_one      the e-process from the first match, alarm at e >= 20 (Ville: P(any false alarm) <= 5%)
  rolling      the same e-process on the last 760 matches (two seasons), alarm at e >= 20: a common habit with no
               guarantee, because 4,000 overlapping windows are each given 5%
  detector     EdgeOnsetDetector(horizon=4560): P(any false alarm within the run) <= 5%
Writes results/edge_onset.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ladder_holdout._special import logsumexp  # noqa: E402
from ladder_holdout.detect import EdgeOnsetDetector  # noqa: E402
from ladder_holdout.eprocess import MarketEProcess  # noqa: E402
from ladder_holdout.simulate import draw_outcomes, noisy_forecast, simulate_league  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEASONS, WINDOW, PRE_NOISE = 12, 760, 0.2
LAMS = np.linspace(0, 1, 41)


def world(seed: int, late_edge: bool):
    lg = simulate_league(20, SEASONS, seed=seed)
    t = lg.true_probs
    n = len(t)
    nu = n // 2 if late_edge else n
    mkt = t.copy()
    mkt[nu:] = noisy_forecast(t, 0.12, seed=seed + 1)[nu:]
    model = noisy_forecast(t, PRE_NOISE, seed=seed + 2)
    model[nu:] = noisy_forecast(t, 0.03, seed=seed + 3)[nu:]
    return model, draw_outcomes(t, seed=seed + 4), mkt, nu


def rolling_log_e(model, y, mkt, w: int) -> np.ndarray:
    idx = np.arange(len(y))
    logf = np.log(LAMS[:, None] * model[idx, y][None] + (1 - LAMS)[:, None] * mkt[idx, y][None]) - np.log(mkt[idx, y])[None]
    c = np.concatenate([np.zeros((len(LAMS), 1)), np.cumsum(logf, axis=1)], axis=1)
    start = np.maximum(idx + 1 - w, 0)
    win = c[:, idx + 1] - c[:, start]
    return logsumexp(win - math.log(len(LAMS)), axis=0)


def first(path, level):
    hit = np.nonzero(path >= level)[0]
    return int(hit[0]) if len(hit) else None


def one(seed: int, late_edge: bool) -> dict:
    model, y, mkt, nu = world(seed, late_edge)
    n = len(y)
    day_one = MarketEProcess().run(model, y, market_probs=mkt)
    rolling = rolling_log_e(model, y, mkt, WINDOW)
    det = EdgeOnsetDetector(horizon=n)
    det.run(model, y, market_probs=mkt)
    out = {"nu": nu, "n": n}
    for name, t_alarm in (("day_one", first(day_one, math.log(20))), ("rolling", first(rolling, math.log(20))),
                          ("detector", det.alarm_at)):
        out[name] = t_alarm
    out["onset"] = det.onset
    return out


def summarise(rows, late_edge: bool) -> dict:
    res = {}
    for m in ("day_one", "rolling", "detector"):
        if not late_edge:
            res[m] = {"false_alarm": float(np.mean([r[m] is not None for r in rows]))}
            continue
        early = [r[m] is not None and r[m] < r["nu"] for r in rows]
        found = [r[m] - r["nu"] for r in rows if r[m] is not None and r[m] >= r["nu"]]
        res[m] = {"false_alarm_before_change": float(np.mean(early)),
                  "detected_after_change": len(found) / len(rows),
                  "median_delay": float(np.median(found)) if found else None}
    if late_edge:
        err = [abs(r["onset"] - r["nu"]) for r in rows if r["detector"] is not None and r["detector"] >= r["nu"]]
        res["detector"]["median_onset_error"] = float(np.median(err)) if err else None
    return res


def main() -> None:
    t0 = time.time()
    res = {"synthetic": True, "reps": REPS, "seasons": SEASONS, "window": WINDOW, "pre_change_model_noise": PRE_NOISE,
           "worlds": {}}
    for late in (False, True):
        rows = [one(5000 * late + s, late) for s in range(REPS)]
        key = "late_edge" if late else "no_change"
        res["worlds"][key] = summarise(rows, late)
        print(key, json.dumps(res["worlds"][key]))
    res["seconds"] = round(time.time() - t0, 1)
    (Path(__file__).resolve().parents[1] / "results" / "edge_onset.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
