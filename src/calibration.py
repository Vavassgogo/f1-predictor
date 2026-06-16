"""
Self-calibration of the model's free parameters.

Two things are fitted to the data rather than hand-set:

  * the simulator temperature tau, which controls how spread the simulated
    finishing order is (and so how confident the probabilities are);
  * the feature weights w_form / w_track / w_dev / w_quali, which trade off the
    rating layers against one another.

Both are fitted by maximising the Plackett-Luce likelihood of the actual finishing
orders of recent races, reconstructed leakage-free (each race is scored using only
results from before it). That likelihood is the simulator's own ranking model, so
the fit is exact and needs no Monte Carlo.

To avoid overfitting the weights on a short history, the fit is guarded by a
held-out split: the fitted weights are accepted only if they improve the likelihood
on races that were not used to fit them. Otherwise the defaults are kept. The whole
routine runs once per data load (cached upstream), so it adds no per-interaction
cost and needs no input from the user.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data_loader, features, ratings, regulations, tracks

# Feature weights that get fitted, with the bounds the search is allowed to roam in.
WEIGHT_KEYS = ("w_form", "w_track", "w_dev", "w_quali")
WEIGHT_BOUNDS = {
    "w_form": (0.0, 0.9),
    "w_track": (0.0, 0.7),
    "w_dev": (0.0, 0.7),
    "w_quali": (0.0, 1.0),
}
TAU_LO, TAU_HI = 0.6, 2.5


# --------------------------------------------------------------------------- #
# Per-race reconstruction
# --------------------------------------------------------------------------- #
def _components(results: pd.DataFrame, target, cfg: config.ModelConfig):
    """Return (drivers, base_logit, z, tau_multiplier) for one race.

    `base_logit` is the Elo-derived strength (the unweighted part of theta); `z` is
    a dict of the z-scored feature vectors aligned to `drivers`. theta at any weight
    vector w is then base_logit + sum_f w[f] * z[f] -- identical to the assembly used
    in prediction, minus the AI / weather terms (neither is available across history).
    """
    drivers = target.drivers
    if not drivers:
        return [], np.zeros(0), {k: np.zeros(0) for k in WEIGHT_KEYS}, 1.0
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

    field_mean = float(np.mean([elo.get(d, ratings.DEFAULT_ELO) for d in drivers]))
    base = np.array([ratings.elo_to_logit(elo.get(d, ratings.DEFAULT_ELO), field_mean)
                     for d in drivers], dtype=float)
    z = {
        "w_form": np.array([form_z.get(d, 0.0) for d in drivers], dtype=float),
        "w_track": np.array([track_z.get(d, 0.0) for d in drivers], dtype=float),
        "w_dev": np.array([dev_z.get(d, 0.0) for d in drivers], dtype=float),
        "w_quali": np.array([quali_z.get(d, 0.0) for d in drivers], dtype=float),
    }
    trk = tracks.overtaking_factor(results, target.circuit_id, cfg)
    return drivers, base, z, regime.tau_multiplier * trk.tau_multiplier


def _strength(results: pd.DataFrame, target, cfg: config.ModelConfig):
    """Return (drivers, theta, tau_multiplier) at the weights in `cfg`. Kept for the
    validation harness and backwards compatibility."""
    drivers, base, z, mult = _components(results, target, cfg)
    if not drivers:
        return [], np.zeros(0), 1.0
    weights = {k: getattr(cfg, k) for k in WEIGHT_KEYS}
    theta = base + sum(weights[k] * z[k] for k in WEIGHT_KEYS)
    return drivers, np.asarray(theta, dtype=float), mult


# --------------------------------------------------------------------------- #
# Plackett-Luce likelihood
# --------------------------------------------------------------------------- #
def _pl_nll(util_orders: list[np.ndarray], tau: float) -> float:
    """Negative Plackett-Luce log-likelihood of the observed finishing orders at
    temperature `tau`. Each array holds a race's strengths in finishing order (best
    first), already divided by that race's tau-multiplier."""
    if tau <= 0:
        return np.inf
    total = 0.0
    for u in util_orders:
        x = u / tau
        m = x.shape[0]
        if m < 2:
            continue
        running = x[-1]
        ll = 0.0
        for k in range(m - 2, -1, -1):
            running = np.logaddexp(running, x[k])
            ll += x[k] - running
        total += ll
    return -total


def _theta(sample: dict, weights: dict) -> np.ndarray:
    t = sample["base"].copy()
    for k in WEIGHT_KEYS:
        t = t + weights[k] * sample["z"][k]
    return t


def _orders(samples: list[dict], weights: dict) -> list[np.ndarray]:
    return [_theta(s, weights)[s["order"]] / s["mult"] for s in samples]


def _fit_tau(samples: list[dict], weights: dict,
             lo: float = TAU_LO, hi: float = TAU_HI) -> float:
    orders = _orders(samples, weights)
    if len(orders) < 3:
        return float(config.DEFAULT.tau)
    grid = np.arange(lo, hi + 1e-9, 0.05)
    nlls = [_pl_nll(orders, float(t)) for t in grid]
    return float(grid[int(np.argmin(nlls))])


def _collect_samples(results: pd.DataFrame, cfg: config.ModelConfig,
                     n_races: int) -> list[dict]:
    races = list(results[["season", "round"]].drop_duplicates()
                 .sort_values(["season", "round"]).itertuples(index=False, name=None))
    samples: list[dict] = []
    for season, rnd in races[-n_races:]:
        season, rnd = int(season), int(rnd)
        hist = data_loader.filter_history(results, season, rnd)
        if hist.empty:
            continue
        target = data_loader.target_for_round(results, season, rnd)
        drivers, base, z, mult = _components(hist, target, cfg)
        if len(drivers) < 3 or mult <= 0:
            continue
        idx = {d: i for i, d in enumerate(drivers)}
        same = results[(results["season"] == season) & (results["round"] == rnd)]
        finishers = same[same["dnf"] == 0] if "dnf" in same.columns else same
        finishers = finishers.sort_values("position")
        order = [idx[str(d)] for d in finishers["driver"].astype(str) if str(d) in idx]
        if len(order) < 3:
            continue
        samples.append({"base": base, "z": z,
                        "order": np.array(order, dtype=int), "mult": float(mult)})
    return samples


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #
def calibrate_tau(results: pd.DataFrame, cfg: config.ModelConfig = config.DEFAULT,
                  n_races: int = 12, lo: float = TAU_LO, hi: float = TAU_HI) -> float:
    """Fit only the temperature, at the weights in `cfg`. Falls back to `cfg.tau`."""
    try:
        samples = _collect_samples(results, cfg, n_races)
        if len(samples) < 3:
            return cfg.tau
        weights = {k: getattr(cfg, k) for k in WEIGHT_KEYS}
        return float(min(max(_fit_tau(samples, weights, lo, hi), lo), hi))
    except Exception:
        return cfg.tau


def calibrate_params(results: pd.DataFrame, cfg: config.ModelConfig = config.DEFAULT,
                     n_races: int = 18, reg: float = 0.4) -> tuple[dict, float]:
    """Fit the feature weights and the temperature jointly, with a held-out guard.

    Returns (weights, tau). `weights` is a dict over WEIGHT_KEYS. The fitted weights
    are only returned if they beat the defaults on a validation split that was not
    used to fit them; otherwise the defaults are returned. Always safe to use.
    """
    defaults = {k: getattr(cfg, k) for k in WEIGHT_KEYS}
    try:
        samples = _collect_samples(results, cfg, n_races)
        if len(samples) < 8:
            return dict(defaults), calibrate_tau(results, cfg)

        val = samples[::3]
        train = [s for i, s in enumerate(samples) if i % 3 != 0]
        if len(train) < 5 or len(val) < 2:
            return dict(defaults), calibrate_tau(results, cfg)

        ref_tau = _fit_tau(train, defaults)
        n_train = len(train)
        grid = {k: np.round(np.arange(b[0], b[1] + 1e-9, 0.05), 3)
                for k, b in WEIGHT_BOUNDS.items()}

        def objective(weights: dict) -> float:
            penalty = reg * n_train * sum((weights[k] - defaults[k]) ** 2 for k in WEIGHT_KEYS)
            return _pl_nll(_orders(train, weights), ref_tau) + penalty

        w = dict(defaults)
        for _ in range(3):                         # coordinate descent
            for k in ("w_quali", "w_form", "w_track", "w_dev"):
                best_v, best_obj = w[k], objective(w)
                for v in grid[k]:
                    trial = dict(w)
                    trial[k] = float(v)
                    obj = objective(trial)
                    if obj < best_obj:
                        best_obj, best_v = obj, float(v)
                w[k] = best_v

        # Accept only if the fitted weights generalise to the held-out races.
        tau_fit = _fit_tau(train, w)
        tau_def = _fit_tau(train, defaults)
        if _pl_nll(_orders(val, w), tau_fit) < _pl_nll(_orders(val, defaults), tau_def):
            chosen = {k: float(min(max(w[k], WEIGHT_BOUNDS[k][0]), WEIGHT_BOUNDS[k][1]))
                      for k in WEIGHT_KEYS}
        else:
            chosen = dict(defaults)

        final_tau = float(min(max(_fit_tau(samples, chosen), TAU_LO), TAU_HI))
        return chosen, final_tau
    except Exception:
        return dict(defaults), cfg.tau
