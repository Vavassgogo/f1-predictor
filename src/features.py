"""
Feature engineering.

Transforms a historical results table into the race-specific inputs the rating
and simulator layers consume:

    - recent_form   : exponentially weighted mean finishing position (recency-
                      weighted; lower position -> stronger). Returned z-scored.
    - track_affinity: standardised historical performance at the target circuit
                      (or, with too little data, neutral 0). Returned z-scored.
    - dnf_rate      : empirical mechanical-retirement rate over a rolling window,
                      smoothed toward a grid prior (Beta-Binomial shrinkage).

All windows are configurable in config.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(d: dict[str, float]) -> dict[str, float]:
    if not d:
        return {}
    vals = np.array(list(d.values()), dtype=float)
    mu, sd = vals.mean(), vals.std()
    if sd < 1e-9:
        return {k: 0.0 for k in d}
    return {k: (v - mu) / sd for k, v in d.items()}


def recent_form(
    results: pd.DataFrame,
    drivers: list[str],
    half_life: float = 4.0,
    window: int = 8,
) -> dict[str, float]:
    """
    Exponentially weighted recent finishing position, z-scored and sign-flipped
    so that higher = better. half_life is in races.

    weight_i = 0.5 ** (age_i / half_life), age 0 = most recent race.
    """
    decay = np.log(2) / half_life
    df = results.sort_values(["season", "round"])
    raw: dict[str, float] = {}
    for d in drivers:
        sub = df[df["driver"] == d].tail(window)
        if sub.empty:
            continue
        pos = sub["position"].to_numpy(dtype=float)
        age = np.arange(len(pos))[::-1]            # most recent -> age 0
        w = np.exp(-decay * age)
        raw[d] = float(np.sum(w * pos) / np.sum(w))
    # Lower position is better -> negate before z-scoring so high = strong.
    neg = {k: -v for k, v in raw.items()}
    return _zscore(neg)


def qualifying_strength(
    results: pd.DataFrame,
    drivers: list[str],
    target_grid: dict[str, int] | None = None,
    window: int = 6,
) -> tuple[dict[str, float], str]:
    """
    Qualifying / grid signal, z-scored and sign-flipped (lower grid = stronger).

    Grid position is one of the single best predictors of where a car finishes.
    If the actual grid for the race being predicted is known (`target_grid`, taken
    from a completed race or from a qualifying session that has already run), that
    is used directly. Otherwise it falls back to each driver's recent qualifying
    pace -- the mean grid slot over the last `window` races -- which is available
    for any race from history.

    Returns (z-scores, source-label).
    """
    if target_grid:
        raw = {d: -float(g) for d, g in target_grid.items()
               if d in drivers and g and g > 0}
        if raw:
            z = _zscore(raw)
            return {d: z.get(d, 0.0) for d in drivers}, "actual grid"

    if "grid" not in results.columns:
        return {d: 0.0 for d in drivers}, "unavailable"
    df = results.sort_values(["season", "round"])
    raw = {}
    for d in drivers:
        sub = df[(df["driver"] == d) & (df["grid"] > 0)].tail(window)
        if not sub.empty:
            raw[d] = -float(sub["grid"].mean())
    if not raw:
        return {d: 0.0 for d in drivers}, "unavailable"
    z = _zscore(raw)
    return {d: z.get(d, 0.0) for d in drivers}, "recent qualifying pace"


def track_affinity(
    results: pd.DataFrame,
    drivers: list[str],
    circuit_id: str | None,
    min_samples: int = 2,
) -> dict[str, float]:
    """
    Standardised mean finishing position at the target circuit, z-scored and
    sign-flipped. Drivers with fewer than `min_samples` appearances at the
    circuit receive a neutral 0 (no information).
    """
    if circuit_id is None or "circuit_id" not in results.columns:
        return {d: 0.0 for d in drivers}
    df = results[results["circuit_id"] == circuit_id]
    raw: dict[str, float] = {}
    for d in drivers:
        sub = df[df["driver"] == d]
        if len(sub) >= min_samples:
            raw[d] = -float(sub["position"].mean())
    z = _zscore(raw)
    return {d: z.get(d, 0.0) for d in drivers}


def dnf_rate(
    results: pd.DataFrame,
    drivers: list[str],
    window: int = 16,
    prior_rate: float = 0.10,
    prior_strength: float = 10.0,
) -> dict[str, float]:
    """
    Retirement probability per driver, Beta-Binomial shrunk toward a grid prior to
    stabilise small samples.

        p_hat = (dnf + prior_rate * prior_strength) / (starts + prior_strength)

    Counts all retirements (mechanical failures, accidents, and collisions) via a
    `dnf` column when present, falling back to `mechanical_dnf` for older data. If
    neither exists, every driver receives the prior rate.
    """
    col = ("dnf" if "dnf" in results.columns
           else "mechanical_dnf" if "mechanical_dnf" in results.columns else None)
    if col is None:
        return {d: prior_rate for d in drivers}
    df = results.sort_values(["season", "round"])
    out: dict[str, float] = {}
    for d in drivers:
        sub = df[df["driver"] == d].tail(window)
        starts = len(sub)
        rets = float(sub[col].sum()) if starts else 0.0
        p = (rets + prior_rate * prior_strength) / (starts + prior_strength)
        out[d] = float(min(max(p, 0.0), 0.6))   # clamp for numerical safety
    return out


def constructor_development(
    results: pd.DataFrame,
    drivers: list[str],
    team_of: dict[str, str],
    min_rounds: int = 6,
) -> dict[str, float]:
    """
    Team development / upgrade-adaptation signal.

    For each constructor and each completed season in the history, compare the
    mean finishing position of its cars in the first third of the calendar with
    the last third. A team that *improves* across a season (positions falling)
    is one that develops and adapts its package well; a team that regresses does
    not. The per-season improvements are averaged, z-scored across constructors,
    and each driver inherits their current team's score.

        dev_season = mean_pos(first third) - mean_pos(last third)   (>0 = improved)

    Drivers whose team has too little history receive a neutral 0.
    """
    if "constructor" not in results.columns:
        return {d: 0.0 for d in drivers}
    dev: dict[str, float] = {}
    for cons, cdf in results.groupby("constructor"):
        if not str(cons):
            continue
        season_scores = []
        for _, sdf in cdf.groupby("season"):
            rounds = sorted(sdf["round"].unique())
            if len(rounds) < min_rounds:
                continue
            k = max(1, len(rounds) // 3)
            first = sdf[sdf["round"].isin(rounds[:k])]["position"].mean()
            last = sdf[sdf["round"].isin(rounds[-k:])]["position"].mean()
            if pd.notna(first) and pd.notna(last):
                season_scores.append(float(first - last))
        if season_scores:
            dev[str(cons)] = float(np.mean(season_scores))
    z = _zscore(dev)
    return {d: z.get(team_of.get(d, ""), 0.0) for d in drivers}


def last_n_results(
    results: pd.DataFrame,
    drivers: list[str],
    n: int = 5,
) -> dict[str, list[int]]:
    """
    The most recent `n` classified finishing positions per driver, ordered
    most-recent-first. Surfaced verbatim in the UI so recent form is explicit
    and auditable rather than only entering the model as a weighted scalar.
    """
    df = results.sort_values(["season", "round"])
    out: dict[str, list[int]] = {}
    for d in drivers:
        sub = df[df["driver"] == d].tail(n)
        out[d] = [int(round(p)) for p in sub["position"].tolist()][::-1]
    return out
