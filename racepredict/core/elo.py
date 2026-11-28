"""Multiplayer Elo for drivers and teams, with crews.

Each race is a round-robin of pairwise results inside each class: the better
classified entry "wins", retirements rank behind every finisher. An entry's
rating is the mean of its drivers' ratings (one driver in single-seaters, a crew
of two to four in endurance racing), and every driver in the crew receives the
entry's update. One race counts as one update (deltas are divided by n-1).

Elo converts to the simulator's logit scale with theta = E * ln(10)/400, so a
two-entry Plackett-Luce draw reproduces the Elo expectation exactly.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

ELO_TO_LOGIT = math.log(10) / 400.0
BASE = 1500.0


def run(df: pd.DataFrame, key: str = "drivers", k: float = 24.0, season_regression: float = 0.3,
        reset_seasons: set[int] | None = None, reset_extra: float = 0.0,
        weight_col: str | None = None) -> dict[str, float]:
    """Ratings after every race in `df` (chronological).

    key: "drivers" (tuple column, ratings per driver) or a scalar column such as
    "team" / "constructor". Between seasons ratings are pulled toward the mean by
    `season_regression`, plus `reset_extra` in a regulation-reset season.
    weight_col: optional per-race multiplier column on k (e.g. sprints count less).
    """
    ratings: dict[str, float] = defaultdict(lambda: BASE)
    prev_season = None
    for race_key, race in df.groupby("race_key", sort=True):
        season = race_key[0]
        if prev_season is not None and season != prev_season:
            pull = season_regression + (reset_extra if reset_seasons and season in reset_seasons else 0.0)
            pull = min(pull, 0.95)
            for name in list(ratings):
                ratings[name] = BASE + (1 - pull) * (ratings[name] - BASE)
        prev_season = season
        kk = k * (float(race[weight_col].iloc[0]) if weight_col else 1.0)
        for _, cls in race.groupby("car_class", sort=False):
            _update_class(cls, ratings, key, kk)
    return dict(ratings)


def _members(row, key: str) -> tuple:
    v = row[key]
    return tuple(v) if isinstance(v, (tuple, list)) else (v,)


def _update_class(cls: pd.DataFrame, ratings: dict, key: str, k: float) -> None:
    rows = cls.to_dict("records")
    n = len(rows)
    if n < 2:
        return
    members = [_members(r, key) for r in rows]
    members = [m for m in members]
    strength = [np.mean([ratings[m] for m in ms]) if ms else BASE for ms in members]
    # rank: classified position, retirements tied at the back
    rank = [r["position"] if r["position"] == r["position"] else n + 1 for r in rows]
    delta = [0.0] * n
    for i in range(n):
        for j in range(i + 1, n):
            s = 0.5 if rank[i] == rank[j] else (1.0 if rank[i] < rank[j] else 0.0)
            e = 1.0 / (1.0 + 10 ** (-(strength[i] - strength[j]) / 400.0))
            delta[i] += k * (s - e)
            delta[j] -= k * (s - e)
    # The same member can appear twice in a class (e.g. a team with two cars):
    # average its deltas rather than stacking them.
    acc: dict[str, list[float]] = defaultdict(list)
    for i, ms in enumerate(members):
        for m in ms:
            acc[m].append(delta[i] / (n - 1))
    for m, ds in acc.items():
        ratings[m] = ratings[m] + float(np.mean(ds))


def entry_logit(ratings: dict[str, float], members: tuple) -> float:
    vals = [ratings.get(m, BASE) for m in members] or [BASE]
    return (float(np.mean(vals)) - BASE) * ELO_TO_LOGIT


def snapshots(df: pd.DataFrame, key: str = "drivers", k: float = 24.0, season_regression: float = 0.3,
              reset_seasons: set[int] | None = None, reset_extra: float = 0.0,
              weight_col: str | None = None) -> dict[tuple, dict[str, float]]:
    """Ratings as they stood *before* each race (no leakage), keyed by race_key,
    plus the final ratings under the key ("final",). Computed in one pass."""
    ratings: dict[str, float] = defaultdict(lambda: BASE)
    out: dict[tuple, dict[str, float]] = {}
    prev_season = None
    for race_key, race in df.groupby("race_key", sort=True):
        season = race_key[0]
        if prev_season is not None and season != prev_season:
            pull = season_regression + (reset_extra if reset_seasons and season in reset_seasons else 0.0)
            pull = min(pull, 0.95)
            for name in list(ratings):
                ratings[name] = BASE + (1 - pull) * (ratings[name] - BASE)
        out[race_key] = dict(ratings)
        prev_season = season
        kk = k * (float(race[weight_col].iloc[0]) if weight_col else 1.0)
        for _, cls in race.groupby("car_class", sort=False):
            _update_class(cls, ratings, key, kk)
    out[("final",)] = dict(ratings)
    return out
