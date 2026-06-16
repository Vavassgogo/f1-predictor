"""
Championship projection.

Takes the current points (computed from race results so far this season) and
simulates the remaining races many times with the model's strengths, scoring each
simulated season to estimate every driver's and every constructor's probability of
finishing the year as champion. Runs in the background; the result is cached.

Notes / simplifications:
- Points use the 2026 race scale (25-18-15-12-10-8-6-4-2-1, top ten). Sprint points
  are not included, so the current standings are a race-points approximation.
- Remaining races are projected with a single season-strength vector (Elo + form +
  development + qualifying pace), i.e. without track- or weather-specific tweaks,
  which roughly average out across a season.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features, ratings

POINTS = np.array([25, 18, 15, 12, 10, 8, 6, 4, 2, 1], dtype=float)  # P1..P10


def current_points(results: pd.DataFrame, season: int) -> dict:
    """Race points accumulated by each driver this season (sprint points excluded)."""
    df = results[results["season"] == season]
    pts: dict = {}
    for d, pos in zip(df["driver"].astype(str), df["position"]):
        try:
            p = int(pos)
        except (TypeError, ValueError):
            continue
        pts[d] = pts.get(d, 0.0) + (POINTS[p - 1] if 1 <= p <= 10 else 0.0)
    return pts


def season_strength(results: pd.DataFrame, drivers: list[str], team_of: dict,
                    cfg: config.ModelConfig) -> np.ndarray:
    """A season-long strength per driver: Elo + form + development + qualifying
    pace, with no track or weather terms (those vary race to race)."""
    if not drivers:
        return np.zeros(0)
    elo = ratings.compute_elo(
        results, k_factor=cfg.elo_k, base=cfg.elo_base,
        regression_to_mean=cfg.elo_season_regression)
    form_z = features.recent_form(
        results, drivers, half_life=cfg.form_half_life, window=cfg.form_window)
    dev_z = features.constructor_development(results, drivers, team_of)
    quali_z, _ = features.qualifying_strength(
        results, drivers, target_grid=None, window=cfg.quali_window)
    theta = ratings.assemble_theta(
        drivers, elo, form_z=form_z, dev_z=dev_z, quali_z=quali_z,
        w_form=cfg.w_form, w_dev=cfg.w_dev, w_quali=cfg.w_quali)
    return np.asarray(theta, dtype=float)


def simulate(theta, p_dnf, drivers, team_of, current_pts, remaining,
             tau, n_sims=4000, seed=7):
    """Return (driver_probs, team_probs, projected_points) from a season Monte Carlo.

    `driver_probs` maps driver id -> P(driver champion); `team_probs` maps team name
    -> P(constructor champion); `projected_points` maps driver id -> mean final
    points. With no races left, the current leader simply wins."""
    D = len(drivers)
    if D == 0:
        return {}, {}, {}
    rng = np.random.default_rng(seed)
    theta = np.asarray(theta, dtype=float)
    p_dnf = np.asarray(p_dnf, dtype=float)
    base = np.array([current_pts.get(d, 0.0) for d in drivers], dtype=float)
    totals = np.tile(base, (n_sims, 1))
    tau = max(float(tau), 1e-6)
    rows = np.arange(n_sims)[:, None]

    for _ in range(max(int(remaining), 0)):
        util = theta[None, :] / tau + rng.gumbel(size=(n_sims, D))
        dnf = rng.random((n_sims, D)) < p_dnf[None, :]
        util = np.where(dnf, -1e18, util)
        order = np.argsort(-util, axis=1)
        race_pts = np.zeros((n_sims, D))
        race_pts[rows, order[:, :10]] = POINTS[None, :]
        race_pts[dnf] = 0.0                  # a retirement never scores
        totals += race_pts

    champ = np.argmax(totals, axis=1)
    dprob = np.bincount(champ, minlength=D) / n_sims
    driver_probs = {drivers[i]: float(dprob[i]) for i in range(D)}
    projected = {drivers[i]: float(totals[:, i].mean()) for i in range(D)}

    teams: list[str] = []
    tindex: dict = {}
    for d in drivers:
        t = team_of.get(d, "")
        if t and t not in tindex:
            tindex[t] = len(teams)
            teams.append(t)
    team_probs: dict = {}
    if teams:
        team_totals = np.zeros((n_sims, len(teams)))
        for j, d in enumerate(drivers):
            t = team_of.get(d, "")
            if t in tindex:
                team_totals[:, tindex[t]] += totals[:, j]
        tchamp = np.argmax(team_totals, axis=1)
        tprob = np.bincount(tchamp, minlength=len(teams)) / n_sims
        team_probs = {teams[i]: float(tprob[i]) for i in range(len(teams))}

    return driver_probs, team_probs, projected
