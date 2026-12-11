"""Proof-of-edge ledger: forecasts are locked in before each event, then scored by an anytime-valid test.

Why this exists. The usual way to fool yourself (or an investor) is not one bad test, it is the garden of forking
paths: rerun the backtest, tweak a feature, drop the bad month, try another way of removing the bookmaker's margin,
report the best. The ledger makes those moves either impossible or visible:

1. commit(): before an event starts, the forecaster publishes only a SHA-256 digest of (event id, probabilities,
   random nonce). Nothing about the forecast leaks, but it can no longer be changed.
2. settle(): after the event, the probabilities and nonce are revealed together with the market odds and the
   outcome. The ledger checks the digest and the timing and feeds the event to MarketEProcess and BettingCS.
3. Every entry is hash-chained. certificate() exports the whole chain; verify_certificate() recomputes everything
   from scratch (digests, timing, canonical ordering, missing settlements, the e-value and the interval) with no
   trust in the producer's numbers.

Because each forecast is fixed before its outcome exists, the forecaster may switch models, retrain or tune as
often as they like: the product of per-event likelihood ratios is still a test martingale, so the evidence
cannot be p-hacked by adaptivity. The forecaster cannot drop losing events either: a commitment without a
settlement fails verification once its event is over.

What the ledger cannot prove on its own: that a commitment really existed at its claimed time. Publish
`anchor()` heads somewhere with an independent clock (a pushed git commit, a timestamping service) and record
where with `note_anchor()`. Research tooling, not betting advice.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from .eprocess import BettingCS, MarketEProcess, NullFamily, devig

CERT_VERSION = "proof-of-edge/1"
GENESIS = "0" * 64


def _ts(s: str) -> datetime:
    s = str(s)
    if s.endswith(("Z", "z")):  # Python 3.10's fromisoformat does not accept the "Z" suffix
        s = s[:-1] + "+00:00"
    d = datetime.fromisoformat(s)
    if d.tzinfo is None:
        raise ValueError(f"timestamp {s!r} needs a timezone, e.g. 2026-12-11T15:00:00+00:00")
    return d


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def forecast_digest(event_id: str, probs, nonce_hex: str) -> str:
    """SHA-256 of the canonical JSON of (event id, probabilities, nonce). Floats round-trip exactly through JSON."""
    return hashlib.sha256(_canon({"event_id": str(event_id), "probs": [float(x) for x in probs], "nonce": nonce_hex})).hexdigest()


def _entry_hash(body: dict) -> str:
    return hashlib.sha256(_canon(body)).hexdigest()


def scaled_gain(p, q, y: int, clip_p: float = 0.01) -> float:
    """Per-event log-loss gain of the model over the market, scaled into [-1, 1] (positive = model better)."""
    lp = -math.log(max(float(p[y]), clip_p))
    lq = -math.log(max(float(q[y]), clip_p))
    return (lq - lp) / -math.log(clip_p)


@dataclass(frozen=True)
class Receipt:
    event_id: str
    digest: str
    nonce_hex: str


@dataclass
class PrecommitLedger:
    model_name: str = "model"
    alpha: float = 0.05
    null: NullFamily = field(default_factory=NullFamily.point)
    clip_p: float = 0.01
    max_changes: int = 0

    def __post_init__(self) -> None:
        self.entries: list[dict] = []
        self.head = GENESIS
        self._secret: dict[str, tuple[list, str]] = {}
        self._commits: dict[str, dict] = {}
        self._settled: set[str] = set()
        self.ep = MarketEProcess(alpha=self.alpha, null=self.null, max_changes=self.max_changes)
        self.cs = BettingCS(alpha=self.alpha)
        self._append({"kind": "genesis", "model": self.model_name, "alpha": self.alpha, "clip_p": self.clip_p,
                      "null": self.null.to_json(), "max_changes": self.max_changes, "version": CERT_VERSION})

    def _append(self, body: dict) -> dict:
        body = dict(body, i=len(self.entries), prev=self.head)
        self.head = _entry_hash(body)
        entry = dict(body, hash=self.head)
        self.entries.append(entry)
        return entry

    def commit(self, event_id: str, probs, *, starts_at: str, committed_at: str | None = None, nonce: bytes | None = None,
               odds=None, market_probs=None) -> Receipt:
        """Lock in a forecast before the event starts. Publish the returned digest; keep the nonce private.

        Optionally lock in the market price too (`odds` or `market_probs`, taken before the event). The price is then
        part of the hashed chain from the start, so it cannot be chosen after the result is known; settle() must use
        it. Prices given only at settle time are a claim about the past that a verifier has to check elsewhere."""
        event_id = str(event_id)
        if event_id in self._commits:
            raise ValueError(f"event {event_id!r} already has a commitment; one forecast per event")
        p = np.asarray(probs, dtype=float)
        if p.ndim != 1 or len(p) < 2 or p.min() < 0 or not math.isclose(p.sum(), 1.0, abs_tol=1e-6):
            raise ValueError("probs must be a probability vector over at least two outcomes")
        if odds is not None and market_probs is not None:
            raise ValueError("give at most one of odds or market_probs")
        price = _check_price(len(p), odds, market_probs)
        committed_at = committed_at or _now()
        if _ts(committed_at) >= _ts(starts_at):
            raise ValueError("a forecast must be committed before the event starts")
        nonce_hex = (nonce or secrets.token_bytes(16)).hex()
        d = forecast_digest(event_id, p, nonce_hex)
        self._secret[event_id] = ([float(x) for x in p], nonce_hex)
        body = {"kind": "commit", "event_id": event_id, "digest": d, "committed_at": committed_at, "starts_at": starts_at}
        body.update(price)
        self._commits[event_id] = self._append(body)
        return Receipt(event_id, d, nonce_hex)

    def settle(self, event_id: str, outcome: int, *, odds=None, market_probs=None, probs=None, nonce_hex: str | None = None) -> dict:
        """Reveal a committed forecast, attach the market and the result, and score it.

        If the commitment locked in a price, leave odds/market_probs out (or repeat the same values)."""
        event_id = str(event_id)
        if event_id not in self._commits:
            raise ValueError(f"no commitment for event {event_id!r}")
        if event_id in self._settled:
            raise ValueError(f"event {event_id!r} is already settled")
        if (probs is None) != (nonce_hex is None):
            raise ValueError("give both probs and nonce_hex (to reveal a forecast made elsewhere) or neither")
        if probs is None:
            if event_id not in self._secret:
                raise ValueError(f"the forecast and nonce for {event_id!r} are not in this ledger; pass probs= and nonce_hex=")
            probs, nonce_hex = self._secret[event_id]
        probs = [float(x) for x in probs]
        if forecast_digest(event_id, probs, nonce_hex) != self._commits[event_id]["digest"]:
            raise ValueError("revealed forecast does not match its commitment")
        k = len(probs)
        if not 0 <= int(outcome) < k:
            raise ValueError(f"outcome must be an index in 0..{k - 1}")
        c = self._commits[event_id]
        committed = {key: c[key] for key in ("odds", "market_probs") if key in c}
        body = {"kind": "settle", "event_id": event_id, "probs": probs, "nonce": nonce_hex, "outcome": int(outcome)}
        if committed:
            given = _check_price(k, odds, market_probs) if (odds is not None or market_probs is not None) else None
            if given is not None and given != committed:
                raise ValueError("this event's price was locked in at commit time; settle with the same price or none")
            price = committed
        else:
            if (odds is None) == (market_probs is None):
                raise ValueError("give exactly one of odds or market_probs")
            price = _check_price(k, odds, market_probs)
            body.update(price)
        if "odds" in price:
            q = devig(np.asarray(price["odds"]), self.ep.reference)
            self.ep.update(probs, outcome, odds=np.asarray(price["odds"]))
        else:
            q = np.asarray(price["market_probs"])
            self.ep.update(probs, outcome, market_probs=q)
        self.cs.update(scaled_gain(probs, q, int(outcome), self.clip_p))
        self._settled.add(event_id)
        return self._append(body)

    def anchor(self) -> str:
        """Current head hash: publish it somewhere with an independent timestamp."""
        return self.head

    def note_anchor(self, where: str, at: str | None = None) -> dict:
        return self._append({"kind": "anchor", "anchored_head": self.head, "where": str(where), "at": at or _now()})

    def summary(self) -> dict:
        s = self.ep.summary()
        lo, hi = self.cs.interval
        m = -math.log(self.clip_p)
        s.update({"gain_cs_log_loss": [lo * m, hi * m], "pending": len(self._commits) - len(self._settled)})
        if self.cs.empty:
            s["gain_cs_no_constant_mean"] = True
        return s

    def certificate(self, issued_at: str | None = None) -> dict:
        """The public chain plus the producer's own summary under "claimed".

        "claimed" is scored in the order events were settled; verify_certificate() rescores in canonical order (start
        time, then id). The final e-value is the same either way, but the running maximum and the interval can differ,
        so quote the verifier's numbers, not the claim. `issued_at` is informational and not hashed."""
        return {"version": CERT_VERSION, "model": self.model_name, "issued_at": issued_at or _now(), "head": self.head,
                "entries": [dict(e) for e in self.entries], "claimed": self.summary()}

    # ---------------------------------------------------------------- persistence (a ledger that lives for months)

    def save(self, path, secrets_path=None) -> None:
        """Write the public chain to `path` and the unrevealed forecasts and nonces to `secrets_path`
        (default: path with suffix .secrets.json). Publish the first file whenever you like; keep the second private
        until every event in it has been settled."""
        from pathlib import Path

        path = Path(path)
        secrets_path = Path(secrets_path) if secrets_path else path.with_suffix(".secrets.json")
        pending = {eid: {"probs": v[0], "nonce": v[1]} for eid, v in self._secret.items() if eid not in self._settled}
        _atomic_write(path, {"version": CERT_VERSION, "model": self.model_name, "head": self.head, "entries": self.entries})
        _atomic_write(secrets_path, {"head_at_save": self.head, "pending": pending})

    @classmethod
    def load(cls, path, secrets_path=None) -> "PrecommitLedger":
        """Rebuild a ledger from save(): every hash is re-checked and every settlement re-scored on the way in."""
        from pathlib import Path

        path = Path(path)
        secrets_path = Path(secrets_path) if secrets_path else path.with_suffix(".secrets.json")
        d = json.loads(path.read_text())
        entries = d["entries"]
        if not entries or entries[0].get("kind") != "genesis":
            raise ValueError("ledger file has no genesis entry")
        g = entries[0]
        led = cls(model_name=g["model"], alpha=g["alpha"], null=NullFamily.from_json(g["null"]), clip_p=g["clip_p"],
                  max_changes=int(g.get("max_changes", 0)))
        if led.entries[0]["hash"] != g["hash"]:
            raise ValueError("genesis entry does not match its settings")
        sec = json.loads(secrets_path.read_text())["pending"] if secrets_path.exists() else {}
        for e in entries[1:]:
            body = {k: v for k, v in e.items() if k not in ("i", "prev", "hash")}
            kind = body.get("kind")
            if kind == "commit":
                eid = body["event_id"]
                if eid in sec:
                    led._secret[eid] = (sec[eid]["probs"], sec[eid]["nonce"])
                led._commits[eid] = led._append(body)
            elif kind == "settle":
                if body["event_id"] not in led._commits:
                    raise ValueError(f"settlement without commitment: {body['event_id']}")
                led.settle(body["event_id"], body["outcome"], odds=body.get("odds"), market_probs=body.get("market_probs"),
                           probs=body["probs"], nonce_hex=body["nonce"])
            else:
                led._append(body)
            if led.entries[-1]["hash"] != e["hash"]:
                raise ValueError(f"hash mismatch at entry {e.get('i')}: the file was edited")
        if led.head != d["head"]:
            raise ValueError("ledger head does not match the chain")
        return led


def _check_price(k: int, odds, market_probs) -> dict:
    """Validate a market price for a k-outcome event and return it as a ledger field ({} when none is given)."""
    if odds is not None:
        o = [float(x) for x in odds]
        if len(o) != k or not all(math.isfinite(x) and x > 1.0 for x in o):
            raise ValueError(f"odds must be {k} finite decimal odds above 1")
        return {"odds": o}
    if market_probs is not None:
        q = [float(x) for x in market_probs]
        if len(q) != k or min(q) < 0 or not math.isclose(sum(q), 1.0, abs_tol=1e-6):
            raise ValueError(f"market_probs must be a probability vector over {k} outcomes")
        return {"market_probs": q}
    return {}


def _atomic_write(path, obj) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


@dataclass
class Verification:
    ok: bool
    problems: list[str]
    recomputed: dict

    def text(self) -> str:
        r = self.recomputed
        head = "VALID" if self.ok else "INVALID"
        cs = r.get("gain_cs_log_loss")
        cs_txt = f"[{cs[0]:+.4f}, {cs[1]:+.4f}]" if cs else "n/a"
        lines = [f"{head} certificate: {r.get('events', 0)} settled events, e-value {r.get('e_value', float('nan')):.4g}, "
                 f"anytime p {r.get('anytime_p', float('nan')):.3g}, log-loss gain anytime CS {cs_txt}"]
        lines += [f"  problem: {p}" for p in self.problems]
        return "\n".join(lines)


def verify_certificate(cert: dict, grace: timedelta = timedelta(days=3), require_anchors: bool = False,
                       as_of: str | None = None, require_committed_prices: bool = False,
                       published_heads=None) -> Verification:
    """Recompute a proof-of-edge certificate from its entries alone.

    Checks: hash chain; a single genesis; one commit per event, made before the event starts; every settlement
    matches its commitment's digest; a price locked in at commit time is the one used at settlement; every event that
    started more than `grace` before the reference time is settled (no silently dropped losers). The e-value and
    interval are recomputed with settlements in canonical order (event start time, then event id), so the producer
    cannot reorder events to inflate the running maximum. A malformed or tampered certificate is reported INVALID with
    the reason; it never raises.

    The reference time for "finished but never settled" is the latest of: the certificate's `issued_at`, the latest
    start time among settled events (the producer was clearly active then), and `as_of` if the verifier gives one.
    `issued_at` is not part of the hashed chain, so a producer could backdate it to hide a loser; pass
    as_of=<your own clock> (the command line does this by default) to rule that out.

    Timestamps written by the producer are claims. A commitment counts as *anchored* when a later anchor entry
    names a head published (at its stated place and time) before the event started; whoever checks the anchors at
    their stated places can then trust the commitment's timing without trusting the producer.
    `recomputed["anchors"]` lists what to check and `recomputed["anchored_commits"]` counts the anchored commitments.
    With require_anchors=True every settled commitment must be anchored. `recomputed["committed_prices"]` counts the
    settled events whose market price was locked in at commit time; with require_committed_prices=True every settled
    event must have one (otherwise the odds were written after the result and must be checked against an outside source).

    `published_heads`: the heads you found at the anchors' stated places (git commits, posts, timestamping receipts).
    When given, every anchor entry must name one of them, and only those anchors count. This closes the gap a careful
    forger leaves after rebuilding every hash: the rebuilt anchors name heads that were never published.
    """
    try:
        return _verify(cert, grace, require_anchors, as_of, require_committed_prices, published_heads)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
        return Verification(False, [f"malformed certificate: {type(exc).__name__}: {exc}"], {})


def _verify(cert, grace, require_anchors, as_of, require_committed_prices, published_heads=None) -> Verification:
    if not isinstance(cert, dict):
        raise TypeError("certificate must be a JSON object")
    problems: list[str] = []
    entries = cert.get("entries", [])
    if not isinstance(entries, list):
        raise TypeError("entries must be a list")
    head = GENESIS
    for k, e in enumerate(entries):
        body = {key: v for key, v in e.items() if key != "hash"}
        if body.get("prev") != head or body.get("i") != k or _entry_hash(body) != e.get("hash"):
            problems.append(f"hash chain broken at entry {k}")
            break
        head = e["hash"]
    if head != cert.get("head"):
        problems.append("certificate head does not match the chain")
    if not entries or entries[0].get("kind") != "genesis":
        return Verification(False, problems + ["missing genesis entry"], {})
    g = entries[0]
    null = NullFamily.from_json(g["null"])
    published = None if published_heads is None else {str(h).strip().lower() for h in published_heads}
    commits: dict[str, dict] = {}
    settles: dict[str, dict] = {}
    anchors: list[dict] = []
    for e in entries[1:]:
        kind, eid = e.get("kind"), e.get("event_id")
        if kind == "commit":
            if eid in commits:
                problems.append(f"event {eid}: more than one commitment")
                continue
            if _ts(e["committed_at"]) >= _ts(e["starts_at"]):
                problems.append(f"event {eid}: committed after the start")
            commits[eid] = e
        elif kind == "settle":
            if eid not in commits:
                problems.append(f"event {eid}: settled without a commitment")
                continue
            if eid in settles:
                problems.append(f"event {eid}: settled twice")
                continue
            if forecast_digest(eid, e["probs"], e["nonce"]) != commits[eid]["digest"]:
                problems.append(f"event {eid}: revealed forecast does not match commitment")
                continue
            k = len(e["probs"])
            if not isinstance(e.get("outcome"), int) or not 0 <= e["outcome"] < k:
                problems.append(f"event {eid}: outcome {e.get('outcome')!r} is not an index in 0..{k - 1}")
                continue
            c = commits[eid]
            locked = {key: c[key] for key in ("odds", "market_probs") if key in c}
            stated = {key: e[key] for key in ("odds", "market_probs") if key in e}
            if locked and stated and stated != locked:
                problems.append(f"event {eid}: settled at a different price from the one locked in at commit time")
                continue
            price = locked or stated
            if len(price) != 1:
                problems.append(f"event {eid}: settlement needs exactly one of odds or market_probs")
                continue
            try:
                _check_price(k, price.get("odds"), price.get("market_probs"))
            except ValueError as exc:
                problems.append(f"event {eid}: {exc}")
                continue
            settles[eid] = dict(e, _price=price, _locked=bool(locked))
        elif kind == "anchor":
            if e.get("anchored_head") != e.get("prev"):
                problems.append(f"anchor at entry {e.get('i')}: anchored head is not the chain head at that point")
            elif published is not None and e["anchored_head"] not in published:
                problems.append(f"anchor at entry {e.get('i')}: head {str(e['anchored_head'])[:16]}... was not published")
            else:
                anchors.append(e)
        else:
            problems.append(f"unknown entry kind {kind!r}")
    refs = [_ts(cert["issued_at"])] if cert.get("issued_at") else []
    refs += [_ts(commits[eid]["starts_at"]) for eid in settles]
    if as_of is not None:
        refs.append(_ts(as_of))
    if not refs:
        refs.append(_ts(_now()))
    ref = max(refs)
    missing = [eid for eid, c in commits.items() if eid not in settles and _ts(c["starts_at"]) + grace < ref]
    if missing:
        problems.append(f"{len(missing)} committed event(s) finished but never settled, e.g. {missing[:3]}")
    ep = MarketEProcess(alpha=g["alpha"], null=null, max_changes=int(g.get("max_changes", 0)))
    cs = BettingCS(alpha=g["alpha"])
    order = sorted(settles, key=lambda eid: (_ts(commits[eid]["starts_at"]), eid))
    for eid in order:
        e = settles[eid]
        price = e["_price"]
        if "odds" in price:
            ep.update(e["probs"], e["outcome"], odds=np.asarray(price["odds"]))
            q = devig(np.asarray(price["odds"]), ep.reference)
        else:
            q = np.asarray(price["market_probs"])
            ep.update(e["probs"], e["outcome"], market_probs=q)
        cs.update(scaled_gain(e["probs"], q, int(e["outcome"]), g["clip_p"]))
    rec = ep.summary()
    m = -math.log(g["clip_p"])
    lo, hi = cs.interval
    rec["gain_cs_log_loss"] = [lo * m, hi * m]
    if cs.empty:
        rec["gain_cs_no_constant_mean"] = True
    rec["pending"] = len(commits) - len(settles)
    rec["checked_as_of"] = ref.isoformat()
    rec["committed_prices"] = sum(1 for e in settles.values() if e["_locked"])

    def anchored(c: dict) -> bool:
        return any(a["i"] > c["i"] and _ts(a["at"]) <= _ts(c["starts_at"]) for a in anchors)

    unanchored = [eid for eid in settles if not anchored(commits[eid])]
    rec["anchored_commits"] = len(settles) - len(unanchored)
    rec["anchors"] = [{"head": a["anchored_head"], "where": a["where"], "at": a["at"]} for a in anchors]
    rec["anchors_checked_against_published"] = published is not None
    if require_anchors and unanchored:
        problems.append(f"{len(unanchored)} settled commitment(s) not anchored before their event started, e.g. {unanchored[:3]}")
    if require_committed_prices and rec["committed_prices"] < len(settles):
        problems.append(f"{len(settles) - rec['committed_prices']} settled event(s) have odds written only at settlement")
    return Verification(not problems, problems, rec)
