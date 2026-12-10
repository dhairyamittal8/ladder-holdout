"""Free data loader: football-data.co.uk historical results and closing odds.

No API key, no cost. Files are cached on disk so reruns do not hit the site.
Be polite to the host: this downloads at most leagues x seasons small CSVs once.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://football-data.co.uk/mmz4281/{season}/{league}.csv"
DEFAULT_LEAGUES = ("E0", "E1", "D1", "SP1", "I1", "F1")
DEFAULT_SEASONS = ("1920", "2021", "2122", "2223", "2324", "2425")
ODDS_NEEDED = ("PSH", "PSD", "PSA", "AvgH", "AvgD", "AvgA")


def download(season: str, league: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{league}_{season}.csv"
    if not path.exists():
        req = urllib.request.Request(BASE.format(season=season, league=league), headers={"User-Agent": "ladder-holdout/0.2 (research)"})
        with urllib.request.urlopen(req, timeout=30) as r:
            path.write_bytes(r.read())
    return path


def load(cache_dir: str | Path = "data_cache", leagues=DEFAULT_LEAGUES, seasons=DEFAULT_SEASONS):
    """Return a pandas DataFrame sorted by date with 1X2 result and closing odds."""
    import pandas as pd

    cache_dir = Path(cache_dir)
    frames = []
    for s in seasons:
        for lg in leagues:
            raw = download(s, lg, cache_dir).read_bytes().decode("utf-8-sig", errors="replace")
            df = pd.read_csv(io.StringIO(raw), on_bad_lines="skip")
            frames.append(df.assign(season=s))
    d = pd.concat(frames, ignore_index=True).copy()
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce")
    d = d.dropna(subset=["date", "FTR", "HomeTeam", "AwayTeam", *ODDS_NEEDED])
    d = d[d["FTR"].isin(["H", "D", "A"])].sort_values("date").reset_index(drop=True)
    d["y"] = d["FTR"].map({"H": 0, "D": 1, "A": 2}).astype(int)
    return d


def devig(odds: np.ndarray) -> np.ndarray:
    """Decimal odds (n, 3) to probabilities with the margin removed proportionally."""
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)
