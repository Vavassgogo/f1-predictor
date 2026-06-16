"""
Prediction pipeline orchestrator.

Single entry point used by the UI and the tests. Wires together:

    data_loader -> features -> ratings -> regulations -> (optional) ai_layer
                -> simulator -> PredictionReport
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, data_loader, features, ratings, regulations, simulator, tracks, weather
from .ai_layer import AIResult, augment


@dataclass
class PredictionReport:
    target: data_loader.RaceTarget
    table: list[dict]
    sim: simulator.SimulationResult
    regime: regulations.RegimeContext
    tau_used: float
    ai: AIResult
    offline: bool
    components: dict = field(default_factory=dict)
    quali_source: str = "unavailable"
    track: tracks.TrackEffect | None = None
    weather: weather.WeatherForecast | None = None
    wet_prob: float = 0.0
    grid_table: list[dict] = field(default_factory=list)
    sprint_table: list[dict] = field(default_factory=list)


def _project_table(sim, drivers, target, recent, cols, sort_key, with_dnf=False):
    """
    Build a per-driver probability table from a simulation's position matrix.

    `cols` is a list of (name, top_n): the probability a driver finishes in the
    top `top_n` positions (e.g. pole = top 1, podium = top 3). Rows carry readable
    identity, expected position, and recent results.
    """
    mat = sim.position_matrix          # (D, D): P(driver i at position j+1)
    rows = []
    for i, d in enumerate(drivers):
        row = {
            "rank": 0, "driver": d,
            "driver_name": target.name_of(d), "team": target.team_of(d),
            "recent": recent.get(d, []),
            "exp_position": float(sim.expected_position[i]),
        }
        for name, n in cols:
            row[name] = float(mat[i, :n].sum())
        if with_dnf:
            row["p_dnf"] = float(sim.p_dnf[i])
        rows.append(row)
    rows.sort(key=lambda r: -r[sort_key])
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def build_prediction(
    current_season: int,
    cfg: config.ModelConfig = config.DEFAULT,
    use_ai: bool = False,
    results: pd.DataFrame | None = None,
    target: data_loader.RaceTarget | None = None,
    offline: bool | None = None,
    forecast: weather.WeatherForecast | None = None,
    seed: int | None = 42,
) -> PredictionReport:
    """
    Produce a full prediction for the next race of `current_season`.

    If `results`/`target` are supplied they are used directly (used by tests and
    by the UI to avoid re-fetching); otherwise data is loaded via data_loader.
    """
    if results is None or target is None:
        results, target, offline = data_loader.load_all(current_season, cfg.seasons_back)
    offline = bool(offline)

    regime = regulations.regime_for(target.season, target.races_completed_this_season)

    drivers = target.drivers
    team_of = target.constructors or {}

    elo = ratings.compute_elo(
        results, k_factor=cfg.elo_k, base=cfg.elo_base,
        regression_to_mean=cfg.elo_season_regression,
    )

    form_z = features.recent_form(
        results, drivers, half_life=cfg.form_half_life, window=cfg.form_window)
    track_z = features.track_affinity(
        results, drivers, target.circuit_id, min_samples=cfg.track_min_samples)
    dev_z = features.constructor_development(results, drivers, team_of)
    quali_z, quali_source = features.qualifying_strength(
        results, drivers, target_grid=target.grid, window=cfg.quali_window)
    recent = features.last_n_results(results, drivers, n=5)
    dnf = features.dnf_rate(
        results, drivers, window=cfg.dnf_window,
        prior_rate=cfg.dnf_prior_rate, prior_strength=cfg.dnf_prior_strength)

    # Track overtaking difficulty -> simulation-temperature multiplier.
    track = tracks.overtaking_factor(results, target.circuit_id, cfg)

    # Weather: a wet forecast widens the field and rewards wet-weather skill, both
    # faded in by the wet probability. forecast is None -> dry/neutral.
    wx = forecast if (forecast is not None and forecast.available) else None
    wet_prob = wx.wet_prob if wx else 0.0
    wet_skill = weather.wet_skill(results, drivers, cfg)
    wet_z = {d: wet_prob * wet_skill.get(d, 0.0) for d in drivers}
    weather_note = wx.summary if wx else "no weather information"

    # Optional AI augmentation (open-source model + retrieved news)
    ai = AIResult(enabled=False, status="AI layer not requested.")
    if use_ai:
        regime_note = (
            f"{target.season} is a technical regulation reset year "
            f"(new power unit + active aerodynamics); pecking order uncertain."
            if regime.is_reset_year else
            f"Stable regulation regime (since {regime.regime_start})."
        )
        ai = augment(
            drivers, target.driver_names or {}, team_of, recent, dev_z,
            target.name, target.season, target.round, target.circuit_id,
            regime_note, weather_note, cfg,
        )

    theta = ratings.assemble_theta(
        drivers, elo, form_z=form_z, track_z=track_z, dev_z=dev_z, quali_z=quali_z,
        wet_z=wet_z, ai_adj=ai.adjustments if ai.enabled else None,
        w_form=cfg.w_form, w_track=cfg.w_track, w_dev=cfg.w_dev, w_quali=cfg.w_quali,
        w_wet=cfg.w_wet,
    )
    p_dnf = np.array([dnf.get(d, cfg.dnf_prior_rate) for d in drivers])

    tau = (cfg.tau * regime.tau_multiplier * track.tau_multiplier
           * weather.wet_tau_multiplier(wet_prob, cfg))

    sim = simulator.simulate_race(
        drivers, theta, p_dnf, tau=tau, n_sims=cfg.n_sims, seed=seed)

    # Attach human-readable identity + explicit recent results to every row.
    table = sim.as_table()
    for row in table:
        d = row["driver"]
        row["driver_name"] = target.name_of(d)
        row["team"] = target.team_of(d)
        row["recent"] = recent.get(d, [])

    # ---- Starting-grid (qualifying) projection ----------------------------
    # Predict the grid from one-lap pace, NOT the actual grid (that would be
    # circular). Heavy weight on recent qualifying pace, plus Elo, form, track.
    quali_pace_z, _ = features.qualifying_strength(
        results, drivers, target_grid=None, window=cfg.quali_window)
    theta_grid = ratings.assemble_theta(
        drivers, elo, form_z=form_z, track_z=track_z, quali_z=quali_pace_z,
        w_form=cfg.w_form, w_track=cfg.w_track, w_quali=cfg.grid_w_quali)
    sim_grid = simulator.simulate_race(
        drivers, theta_grid, np.full(len(drivers), cfg.grid_dnf),
        tau=cfg.grid_tau, n_sims=cfg.n_sims, seed=seed)
    grid_table = _project_table(
        sim_grid, drivers, target, recent,
        cols=[("pole", 1), ("front_row", 2), ("top10", 10)], sort_key="pole")

    # ---- Sprint projection -----------------------------------------------
    # Same strengths as the race, but a third of the distance: the grid sticks
    # more (lower temperature) and fewer cars retire.
    sim_sprint = simulator.simulate_race(
        drivers, theta, p_dnf * cfg.sprint_dnf_factor,
        tau=tau * cfg.sprint_tau_factor, n_sims=cfg.n_sims, seed=seed)
    sprint_table = _project_table(
        sim_sprint, drivers, target, recent,
        cols=[("win", 1), ("podium", 3), ("points", 8)], sort_key="win",
        with_dnf=True)

    components = {
        "elo": {d: round(elo.get(d, cfg.elo_base), 1) for d in drivers},
        "form_z": {d: round(form_z.get(d, 0.0), 3) for d in drivers},
        "track_z": {d: round(track_z.get(d, 0.0), 3) for d in drivers},
        "dev_z": {d: round(dev_z.get(d, 0.0), 3) for d in drivers},
        "quali_z": {d: round(quali_z.get(d, 0.0), 3) for d in drivers},
        "wet_z": {d: round(wet_skill.get(d, 0.0), 3) for d in drivers},
        "theta": {d: round(float(theta[i]), 3) for i, d in enumerate(drivers)},
        "p_dnf": {d: round(float(p_dnf[i]), 3) for i, d in enumerate(drivers)},
        "recent": recent,
    }

    return PredictionReport(
        target=target, table=table, sim=sim, regime=regime,
        tau_used=tau, ai=ai, offline=offline, components=components,
        quali_source=quali_source, track=track, weather=wx, wet_prob=wet_prob,
        grid_table=grid_table, sprint_table=sprint_table,
    )
