"""A football world with known ground truth, for checking every test in this package before trusting it on data.

simulate_league   teams with drifting attack/defence strengths play double round-robin seasons; goals are Poisson,
                  so each match has an exact true home/draw/away probability.
market_odds       a bookmaker that sees the truth through noise, then quotes odds with a margin and a
                  favourite-longshot bias (longshots shortened), like real 1X2 markets.
noisy_forecast    a forecaster that also sees the truth through noise. Less noise than the market = a real edge.

Because the truth is known, the true expected log-loss gain of any forecast over the market can be computed
exactly (true_gain), so power and size claims are checked against the real answer, not against another estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_GOALS = 12


def _poisson_pmf(lam: np.ndarray) -> np.ndarray:
    k = np.arange(MAX_GOALS + 1)
    logf = np.cumsum(np.log(np.maximum(k, 1)))
    return np.exp(k[None, :] * np.log(lam[:, None]) - lam[:, None] - logf[None, :])


def outcome_probs(lam_h: np.ndarray, lam_a: np.ndarray) -> np.ndarray:
    """Exact home/draw/away probabilities for independent Poisson goals (truncated at MAX_GOALS, renormalised)."""
    ph, pa = _poisson_pmf(np.asarray(lam_h, float)), _poisson_pmf(np.asarray(lam_a, float))
    joint = ph[:, :, None] * pa[:, None, :]
    i, j = np.indices((MAX_GOALS + 1, MAX_GOALS + 1))
    out = np.stack([joint[:, i > j].sum(1), joint[:, i == j].sum(1), joint[:, i < j].sum(1)], axis=1)
    return out / out.sum(1, keepdims=True)


def _round_robin(n: int) -> list[list[tuple[int, int]]]:
    teams = list(range(n))
    rounds = []
    for r in range(n - 1):
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        rounds.append([(a, b) if r % 2 == 0 else (b, a) for a, b in pairs])
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds + [[(b, a) for a, b in rd] for rd in rounds]


@dataclass
class League:
    true_probs: np.ndarray  # (n, 3)
    y: np.ndarray  # (n,) 0 home, 1 draw, 2 away
    home: np.ndarray
    away: np.ndarray
    round_index: np.ndarray
    goals: np.ndarray  # (n, 2)


def simulate_league(n_teams: int = 20, n_seasons: int = 3, seed: int = 0, base: float = 0.15, home_adv: float = 0.27,
                    strength_sd: float = 0.3, drift_sd: float = 0.015) -> League:
    if n_teams % 2:
        raise ValueError("n_teams must be even")
    rng = np.random.default_rng(seed)
    rho = float(np.sqrt(max(1.0 - (drift_sd / strength_sd) ** 2, 0.0)))
    att = rng.normal(0, strength_sd, n_teams)
    dfn = rng.normal(0, strength_sd, n_teams)
    probs, ys, hs, as_, rs, gs = [], [], [], [], [], []
    r_global = 0
    for _ in range(n_seasons):
        for rd in _round_robin(n_teams):
            h = np.array([m[0] for m in rd])
            a = np.array([m[1] for m in rd])
            lam_h = np.exp(base + home_adv + att[h] - dfn[a])
            lam_a = np.exp(base + att[a] - dfn[h])
            p = outcome_probs(lam_h, lam_a)
            gh, ga = rng.poisson(lam_h), rng.poisson(lam_a)
            probs.append(p)
            ys.append(np.where(gh > ga, 0, np.where(gh == ga, 1, 2)))
            hs.append(h)
            as_.append(a)
            rs.append(np.full(len(h), r_global))
            gs.append(np.stack([gh, ga], 1))
            # mean-reverting drift: stationary sd stays strength_sd, per-round innovation is drift_sd
            att = rho * att + drift_sd * rng.normal(0, 1, n_teams)
            dfn = rho * dfn + drift_sd * rng.normal(0, 1, n_teams)
            r_global += 1
    return League(np.concatenate(probs), np.concatenate(ys), np.concatenate(hs), np.concatenate(as_), np.concatenate(rs), np.concatenate(gs))


def _softmax_log(logp: np.ndarray) -> np.ndarray:
    e = np.exp(logp - logp.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def noisy_forecast(true_probs, noise_sd: float, seed: int = 0) -> np.ndarray:
    """Truth seen through independent log-probability noise of standard deviation noise_sd."""
    rng = np.random.default_rng(seed)
    t = np.asarray(true_probs, float)
    return _softmax_log(np.log(t) + rng.normal(0, noise_sd, t.shape))


def market_odds(true_probs, noise_sd: float = 0.12, margin: float = 0.05, longshot_theta: float = 1.1, seed: int = 1):
    """Bookmaker decimal odds. Returns (odds, fair) where fair is the bookmaker's own belief before the margin.

    Quoted implied probabilities are proportional to fair**(1/theta) scaled to sum to 1 + margin, so the power
    de-vig with parameter theta recovers `fair` exactly; theta > 1 shortens longshots (favourite-longshot bias).
    """
    fair = noisy_forecast(true_probs, noise_sd, seed)
    pi = fair ** (1.0 / longshot_theta)
    pi = pi / pi.sum(1, keepdims=True) * (1.0 + margin)
    pi = np.minimum(pi, 0.995)  # a real book never quotes odds at or below 1.0; affects only extreme mismatches
    return 1.0 / pi, fair


def true_gain(model_probs, market_probs, true_probs) -> np.ndarray:
    """Exact expected per-match log-loss gain of the model over the market under the true probabilities."""
    t = np.asarray(true_probs, float)
    return (t * (np.log(np.asarray(model_probs, float)) - np.log(np.asarray(market_probs, float)))).sum(1)


def draw_outcomes(probs, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.asarray(probs, float)
    return np.minimum((rng.random(len(p))[:, None] > np.cumsum(p, 1)).sum(1), p.shape[1] - 1)
