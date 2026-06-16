"""
Self-calibration of the simulator temperature.

The temperature tau controls how spread the simulated finishing order is, and so
how confident the win / podium / points probabilities are. Rather than fixing it
by hand, the model fits it to the data: for the most recent completed races it
reconstructs the same strength vector it would have used at the time (leakage-free,
from prior results only) and chooses the base tau that maximises the Plackett-Luce
likelihood of the actual finishing order of the classified runners.

That likelihood is the simulator's own ranking model, so the fit is exact and needs
no Monte Carlo. It runs once per data load (the result is cached upstream), so it
adds no per-interaction cost and needs no input from the user.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data_loader, features, ratings, regulations, tracks


def _strength(results: pd.DataFrame, target, cfg):
    """Return (drivers, theta, tau_multiplier) for one race, with no simulation and
    no AI / weather terms (neither is available point-in-time across history). This
    mirrors the deterministic core of `predict.build_prediction`."""
    drivers = target.drivers
    if not drivers:
        return [], np.zeros(0), 1.0
    team_of = target.constructors or {}
    regime = regulations.regime_for(target.season, target.races_completed_this_season)
    elo = ratings.compute_elo(
        results, k_factor=cfg.elo_k, base=cfg.elo_base,
        regression_to_mean=cfg.elo_season_regression)
    form_z = features.recent_form(
        results, drivers, half_life=cfg.form_half_life, window=cfg.form_window)
    track_z = features.track_affinity(
        results, drivers, target.circuit_id, min_samples=cfg.track_min_samples)
    dev_z = features.constructor_development(results, drivers, team_of)
    quali_z, _ = features.qualifying_strength(
        results, drivers, target_grid=target.grid, window=cfg.quali_window)
    theta = ratings.assemble_theta(
        drivers, elo, form_z=form_z, track_z=track_z, dev_z=dev_z, quali_z=quali_z,
        w_form=cfg.w_form, w_track=cfg.w_track, w_dev=cfg.w_dev, w_quali=cfg.w_quali)
    trk = tracks.overtaking_factor(results, target.circuit_id, cfg)
    return drivers, np.asarray(theta, dtype=float), regime.tau_multiplier * trk.tau_multiplier


def _pl_nll(util_orders: list[np.ndarray], tau: float) -> float:
    """Negative Plackett-Luce log-likelihood of the observed finishing orders at
    temperature `tau`. Each array in `util_orders` holds the per-race strengths in
    finishing order, best first, already divided by that race's tau-multiplier so a
    single base tau is comparable across races."""
    if tau <= 0:
        return np.inf
    total = 0.0
    for u in util_orders:
        x = u / tau
        m = x.shape[0]
        if m < 2:
            continue
        running = x[-1]                      # logsumexp of the suffix x[k:]
        ll = 0.0
        for k in range(m - 2, -1, -1):
            running = np.logaddexp(running, x[k])
            ll += x[k] - running
        total += ll
    return -total


def calibrate_tau(results: pd.DataFrame, cfg: config.ModelConfig = config.DEFAULT,
                  n_races: int = 12, lo: float = 0.6, hi: float = 2.5) -> float:
    """Fit the base temperature to recent finishing orders.

    Returns the tau in [lo, hi] that maximises the Plackett-Luce likelihood of the
    classified finishing orders of up to `n_races` recent races. Falls back to
    `cfg.tau` if there is too little history or anything goes wrong, so the caller
    can use the return value unconditionally.
    """
    try:
        races = (results[["season", "round"]].drop_duplicates()
                 .sort_values(["season", "round"]).itertuples(index=False, name=None))
        races = list(races)
        if len(races) < 6:
            return cfg.tau

        util_orders: list[np.ndarray] = []
        for season, rnd in races[-n_races:]:
            season, rnd = int(season), int(rnd)
            hist = data_loader.filter_history(results, season, rnd)
            if hist.empty:
                continue
            target = data_loader.target_for_round(results, season, rnd)
            drivers, theta, mult = _strength(hist, target, cfg)
            if len(drivers) < 3 or mult <= 0:
                continue
            idx = {d: i for i, d in enumerate(drivers)}
            same = results[(results["season"] == season) & (results["round"] == rnd)]
            finishers = same[same["dnf"] == 0] if "dnf" in same.columns else same
            finishers = finishers.sort_values("position")
            order = [idx[str(d)] for d in finishers["driver"].astype(str) if str(d) in idx]
            if len(order) < 3:
                continue
            util_orders.append(theta[order] / mult)

        if len(util_orders) < 3:
            return cfg.tau

        grid = np.arange(lo, hi + 1e-9, 0.05)
        nlls = [_pl_nll(util_orders, float(t)) for t in grid]
        best = float(grid[int(np.argmin(nlls))])
        return float(min(max(best, lo), hi))
    except Exception:
        return cfg.tau
