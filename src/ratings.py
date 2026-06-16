"""
Driver/car rating model.

Two layers feed the simulator's latent strength theta_d:

1. A multiplayer Elo backbone (E_d), updated race-by-race from historical
   finishing order. Elo captures the *combined* driver+car strength that
   persists across a season and adapts as the season evolves.

2. Short-horizon, race-specific adjustments (recent form, circuit affinity,
   optional AI/news term) layered on top in logit units.

Elo is converted to logit units so that pairwise win probabilities are
consistent between the Elo model and the Plackett-Luce simulator:

    theta_elo_d = E_d * ln(10) / 400

With this scaling, P(A finishes ahead of B) under a two-driver PL draw equals
the standard Elo expectation 1 / (1 + 10^-((E_A - E_B)/400)).
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

ELO_TO_LOGIT = math.log(10) / 400.0
DEFAULT_ELO = 1500.0


def _expected_score(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(r_a - r_b) / 400.0))


def compute_elo(
    results: pd.DataFrame,
    k_factor: float = 24.0,
    base: float = DEFAULT_ELO,
    regression_to_mean: float = 0.0,
) -> dict[str, float]:
    """
    Compute Elo ratings from a chronologically ordered results table.

    Each race is scored as a round-robin of pairwise comparisons: every driver
    is compared against every other driver who started the same race, with the
    better classified position counting as a "win". Ratings update once per race
    using the mean pairwise delta (so a single race cannot over-swing a rating).

    Parameters
    ----------
    results : DataFrame with columns ['season','round','driver','position'].
              'position' is the classified finishing position (lower = better);
              DNFs should already be encoded as high position numbers.
    k_factor : Elo update magnitude.
    base : starting rating for an unseen driver.
    regression_to_mean : fraction (0..1) pulled back toward `base` between
              seasons, to reflect car turnover. 0 disables it.

    Returns
    -------
    dict mapping driver -> Elo rating after the final race.
    """
    required = {"season", "round", "driver", "position"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"results missing columns: {missing}")

    ratings: dict[str, float] = {}
    df = results.sort_values(["season", "round"]).copy()

    prev_season = None
    for (season, _round), race in df.groupby(["season", "round"], sort=False):
        if regression_to_mean > 0 and prev_season is not None and season != prev_season:
            for d in ratings:
                ratings[d] = base + (1 - regression_to_mean) * (ratings[d] - base)
        prev_season = season

        race = race.dropna(subset=["position"])
        names = race["driver"].tolist()
        pos = dict(zip(race["driver"], race["position"]))
        for d in names:
            ratings.setdefault(d, base)

        # Accumulate pairwise updates, apply once per race.
        deltas = {d: 0.0 for d in names}
        n = len(names)
        if n < 2:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                a, b = names[i], names[j]
                if pos[a] == pos[b]:
                    s_a = 0.5
                elif pos[a] < pos[b]:
                    s_a = 1.0
                else:
                    s_a = 0.0
                e_a = _expected_score(ratings[a], ratings[b])
                deltas[a] += k_factor * (s_a - e_a)
                deltas[b] += k_factor * ((1 - s_a) - (1 - e_a))
        # Normalise by (n-1) so a race is one update, not n-1 stacked updates.
        for d in names:
            ratings[d] += deltas[d] / (n - 1)

    return ratings


def elo_to_logit(elo: float, field_mean: float) -> float:
    """Convert an Elo rating to a mean-centred logit-scale strength."""
    return (elo - field_mean) * ELO_TO_LOGIT


def assemble_theta(
    drivers: list[str],
    elo: dict[str, float],
    form_z: dict[str, float] | None = None,
    track_z: dict[str, float] | None = None,
    dev_z: dict[str, float] | None = None,
    quali_z: dict[str, float] | None = None,
    wet_z: dict[str, float] | None = None,
    ai_adj: dict[str, float] | None = None,
    w_form: float = 0.35,
    w_track: float = 0.25,
    w_dev: float = 0.20,
    w_quali: float = 0.45,
    w_wet: float = 0.40,
) -> np.ndarray:
    """
    Combine the rating layers into the latent strength vector theta.

    form_z / track_z / dev_z / quali_z / wet_z are expected to be z-scored (mean 0,
    unit variance across the field) so the weights w_* are interpretable as logit-
    per-standard-deviation. wet_z is normally pre-scaled by the forecast wet
    probability before it reaches here, so it fades out in dry conditions. ai_adj is
    already in logit units and bounded by the AI layer.
    """
    field_mean = float(np.mean([elo.get(d, DEFAULT_ELO) for d in drivers]))
    theta = np.zeros(len(drivers))
    for i, d in enumerate(drivers):
        t = elo_to_logit(elo.get(d, DEFAULT_ELO), field_mean)
        if form_z:
            t += w_form * form_z.get(d, 0.0)
        if track_z:
            t += w_track * track_z.get(d, 0.0)
        if dev_z:
            t += w_dev * dev_z.get(d, 0.0)
        if quali_z:
            t += w_quali * quali_z.get(d, 0.0)
        if wet_z:
            t += w_wet * wet_z.get(d, 0.0)
        if ai_adj:
            t += ai_adj.get(d, 0.0)
        theta[i] = t
    return theta
