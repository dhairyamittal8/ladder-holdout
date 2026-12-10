"""Read-only comparison of a model probability with a public prediction-market price.

This module only READS public quotes (Kalshi market data, Polymarket Gamma API; no key needed). It contains no code that places,
signs or cancels orders, and it never will. Its default answer is ABSTAIN: it reports a signal only when the model has first
passed a paired gate whose hash-chained log verifies, and only when the gap beats the spread, the fee and a margin you set.
This is research tooling, not financial advice; prediction-market rules, fees and availability vary by place and change.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .ladder import verify_log

KALSHI = "https://api.elections.kalshi.com/trade-api/v2/markets/{ticker}"
POLYMARKET = "https://gamma-api.polymarket.com/markets?slug={slug}"
_UA = {"User-Agent": "ladder-holdout/0.2 (read-only research)"}


@dataclass(frozen=True)
class Quote:
    venue: str
    market_id: str
    title: str
    yes_bid: float  # dollars per $1 contract, 0 to 1
    yes_ask: float

    @property
    def mid(self) -> float:
        return (self.yes_bid + self.yes_ask) / 2.0

    @property
    def spread(self) -> float:
        return self.yes_ask - self.yes_bid


def _get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=30) as r:
        return json.load(r)


def fetch_kalshi(ticker: str) -> Quote:
    m = _get_json(KALSHI.format(ticker=urllib.parse.quote(ticker)))["market"]
    return Quote("kalshi", m["ticker"], m.get("title", ""), float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"]))


def fetch_polymarket(slug: str) -> Quote:
    rows = _get_json(POLYMARKET.format(slug=urllib.parse.quote(slug)))
    if not rows:
        raise ValueError(f"no Polymarket market with slug {slug!r}")
    m = rows[0]
    return Quote("polymarket", m["slug"], m.get("question", ""), float(m["bestBid"]), float(m["bestAsk"]))


def kalshi_taker_fee(price: float, contracts: int = 1, coef: float = 0.07) -> float:
    """Dollars. Kalshi's published taker formula is ceil-to-cent of coef * C * P * (1 - P); check the current schedule, it changes."""
    return math.ceil(round(coef * contracts * price * (1.0 - price) * 100, 9)) / 100.0


def gate_validated(log: list[dict]) -> tuple[bool, str]:
    """True only if the log's hash chain verifies and its last query was accepted. Returns (ok, reason)."""
    if not log:
        return False, "empty gate log"
    if not verify_log(log):
        return False, "gate log failed hash-chain verification"
    if not log[-1]["accepted"]:
        return False, "the model was not accepted by the gate (it has not been shown to beat the market on a committed holdout)"
    return True, "gate accepted the model on a committed holdout"


@dataclass(frozen=True)
class Assessment:
    verdict: str  # "ABSTAIN" or "SIGNAL"
    reason: str
    model_p: float
    market_mid: float
    spread: float
    fee_per_contract: float
    gap_vs_ask: float  # model_p - (ask + fee), positive means the model is above the all-in cost of YES
    gap_vs_bid: float  # (bid - fee) - model_p, positive means the model is below the proceeds of selling YES / buying NO

    def text(self) -> str:
        return (f"{self.verdict}: {self.reason}\n  model p(YES)={self.model_p:.3f}  market mid={self.market_mid:.3f}  spread={self.spread:.3f}"
                f"  fee/contract={self.fee_per_contract:.3f}\n  model minus all-in YES cost={self.gap_vs_ask:+.3f}  all-in NO edge={self.gap_vs_bid:+.3f}\n"
                "  Research output only. Not financial advice. No order is placed by this tool.")


def assess(model_p: float, quote: Quote, gate_log: list[dict] | None, margin: float = 0.03, fee_coef: float = 0.07) -> Assessment:
    """Compare model_p with a quote. Abstains unless the gate log validates the model and the gap clears costs plus `margin`."""
    if not 0.0 <= model_p <= 1.0:
        raise ValueError("model_p must be in [0, 1]")
    fee = kalshi_taker_fee(quote.yes_ask, 1, fee_coef) if quote.venue == "kalshi" else 0.0
    gap_ask = model_p - (quote.yes_ask + fee)
    gap_bid = (quote.yes_bid - fee) - model_p
    base = dict(model_p=model_p, market_mid=quote.mid, spread=quote.spread, fee_per_contract=fee, gap_vs_ask=gap_ask, gap_vs_bid=gap_bid)
    ok, why = gate_validated(gate_log or [])
    if not ok:
        return Assessment("ABSTAIN", why, **base)
    if max(gap_ask, gap_bid) <= margin:
        return Assessment("ABSTAIN", f"model is validated but the gap does not clear spread, fee and the {margin:.2f} margin", **base)
    side = "above the all-in cost of YES" if gap_ask >= gap_bid else "below the all-in proceeds of selling YES"
    return Assessment("SIGNAL", f"validated model is {side} by more than the margin. Treat as a hypothesis to test, not an instruction", **base)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m ladder_holdout.market", description="Read-only model-vs-market comparison. Never places orders.")
    ap.add_argument("venue", choices=["kalshi", "polymarket"])
    ap.add_argument("market", help="Kalshi ticker or Polymarket slug")
    ap.add_argument("--p", type=float, required=True, help="your model's probability of YES")
    ap.add_argument("--gate-log", help="JSON file with PairedGate.log; without it the answer is always ABSTAIN")
    ap.add_argument("--margin", type=float, default=0.03)
    a = ap.parse_args(argv)
    q = fetch_kalshi(a.market) if a.venue == "kalshi" else fetch_polymarket(a.market)
    log = json.load(open(a.gate_log)) if a.gate_log else None
    print(f"{q.venue}: {q.title}\n  bid={q.yes_bid:.3f} ask={q.yes_ask:.3f}")
    print(assess(a.p, q, log, margin=a.margin).text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
