"""
Tests and backtest harness.

Run as tests:        python -m pytest tests/test_model.py
Run as backtest:     python -m tests.test_model

The backtest performs walk-forward validation on the bundled sample data: for
each race from a warm-up point onward, ratings and features are built using only
prior races, the race is predicted, and the prediction is scored against the
actual result. Metrics:

    * Top-1 hit rate   : fraction of races where the highest-win-probability
                         driver actually won.
    * Brier (win)      : mean squared error of win probabilities vs the 0/1
                         outcome, summed over drivers (multiclass Brier).
    * Log-loss (win)   : negative log-likelihood assigned to the actual winner.

Each metric is compared against an Elo-only baseline (no form/track/Monte-Carlo
spread) and a uniform baseline, to show the contribution of the full model.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import config, features, ratings, simulator, tracks, weather


# --------------------------------------------------------------------------- #
# Unit tests
# --------------------------------------------------------------------------- #

def _toy():
    drivers = ["A", "B", "C", "D", "E"]
    theta = np.array([2.0, 1.0, 0.0, -1.0, -2.0])
    p_dnf = np.array([0.05, 0.05, 0.10, 0.10, 0.15])
    return drivers, theta, p_dnf


def test_win_probabilities_normalise():
    drivers, theta, p_dnf = _toy()
    res = simulator.simulate_race(drivers, theta, p_dnf, n_sims=20000, seed=0)
    assert abs(res.p_win.sum() - 1.0) < 1e-9


def test_strength_monotonicity():
    drivers, theta, p_dnf = _toy()
    res = simulator.simulate_race(drivers, theta, p_dnf, n_sims=40000, seed=0)
    assert all(np.diff(res.p_win) < 0)  # win prob strictly decreasing in theta order


def test_temperature_flattens_field():
    drivers, theta, p_dnf = _toy()
    lo = simulator.simulate_race(drivers, theta, p_dnf, tau=1.0, n_sims=40000, seed=0)
    hi = simulator.simulate_race(drivers, theta, p_dnf, tau=3.0, n_sims=40000, seed=0)
    assert hi.p_win[0] < lo.p_win[0]


def test_elo_pl_consistency():
    # 100-Elo gap should reproduce the Elo logistic expectation pairwise.
    t = np.array([ratings.ELO_TO_LOGIT * 1600, ratings.ELO_TO_LOGIT * 1500])
    res = simulator.simulate_race(["X", "Y"], t, np.array([0.0, 0.0]),
                                  n_sims=200000, seed=0)
    expected = 1 / (1 + 10 ** (-(1600 - 1500) / 400))
    assert abs(res.p_win[0] - expected) < 0.01


def test_position_matrix_is_doubly_stochastic():
    drivers, theta, p_dnf = _toy()
    res = simulator.simulate_race(drivers, theta, p_dnf, n_sims=40000, seed=0)
    assert np.allclose(res.position_matrix.sum(axis=1), 1.0, atol=1e-9)
    assert np.allclose(res.position_matrix.sum(axis=0), 1.0, atol=1e-9)


def test_dnf_rate_shrinkage_bounds():
    df = pd.DataFrame({
        "season": [2025] * 4, "round": [1, 2, 3, 4],
        "driver": ["A"] * 4, "position": [1, 2, 3, 4],
        "mechanical_dnf": [1, 1, 1, 1],
    })
    r = features.dnf_rate(df, ["A"], window=16, prior_rate=0.08, prior_strength=10)
    # 4/4 DNFs but shrunk toward prior => well below 1.0
    assert 0.08 < r["A"] < 0.45


def test_dnf_rate_counts_all_retirements():
    # A retires only mechanically; B only via incidents. Counting all retirements,
    # they should come out equal -- the broadened term does not privilege failures.
    df = pd.DataFrame({
        "season": [2025] * 6, "round": [1, 2, 3, 1, 2, 3],
        "driver": ["A", "A", "A", "B", "B", "B"],
        "position": [20, 1, 2, 20, 1, 2],
        "mechanical_dnf": [1, 0, 0, 0, 0, 0],
        "dnf": [1, 0, 0, 1, 0, 0],
    })
    r = features.dnf_rate(df, ["A", "B"], window=16, prior_rate=0.10, prior_strength=10)
    assert abs(r["A"] - r["B"]) < 1e-9     # incident DNF counts the same as mechanical
    # Falls back to mechanical_dnf when no `dnf` column exists.
    r2 = features.dnf_rate(df.drop(columns=["dnf"]), ["A", "B"],
                           window=16, prior_rate=0.10, prior_strength=10)
    assert r2["A"] > r2["B"]               # only A has a mechanical DNF


def test_dnf_classifier():
    from src import data_loader as dl
    assert dl._is_dnf("Finished") is False
    assert dl._is_dnf("+1 Lap") is False
    assert dl._is_dnf("Engine") is True
    assert dl._is_dnf("Collision") is True
    assert dl._is_dnf("Accident") is True
    assert dl._is_dnf(None) is False
    assert dl._is_dnf(float("nan")) is False
    # mechanical is a strict subset of dnf
    assert dl._is_mechanical("Engine") and dl._is_dnf("Engine")
    assert not dl._is_mechanical("Collision") and dl._is_dnf("Collision")


def test_qualifying_strength_sources():
    df = pd.DataFrame({
        "season": [2025] * 6, "round": [1, 1, 1, 2, 2, 2],
        "driver": ["A", "B", "C", "A", "B", "C"],
        "position": [1, 2, 3, 1, 2, 3],
        "grid": [1, 2, 3, 2, 1, 3],
    })
    # Actual grid supplied: pole (grid 1) must be strongest, sign-flipped + z-scored.
    z, src = features.qualifying_strength(df, ["A", "B", "C"],
                                          target_grid={"A": 1, "B": 2, "C": 3})
    assert src == "actual grid"
    assert z["A"] > z["B"] > z["C"]
    # No target grid: falls back to recent qualifying pace from history.
    z2, src2 = features.qualifying_strength(df, ["A", "B", "C"], target_grid=None)
    assert src2 == "recent qualifying pace"
    assert abs(sum(z2.values())) < 1e-9   # z-scored => ~zero mean
    # No grid column at all: neutral and flagged unavailable.
    z3, src3 = features.qualifying_strength(
        df.drop(columns=["grid"]), ["A", "B", "C"], target_grid=None)
    assert src3 == "unavailable" and set(z3.values()) == {0.0}


def test_overtaking_factor_orders_tracks():
    cfg = config.DEFAULT
    df = pd.read_csv(config.SAMPLE_DATA)
    hard = tracks.overtaking_factor(df, "monaco", cfg)
    easy = tracks.overtaking_factor(df, "bahrain", cfg)
    # Monaco is measured as harder to overtake -> lower tau multiplier than Bahrain.
    assert hard.tau_multiplier < easy.tau_multiplier
    assert hard.ease < easy.ease
    # Multipliers stay within the configured clamp.
    for eff in (hard, easy):
        assert cfg.overtaking_tau_lo <= eff.tau_multiplier <= cfg.overtaking_tau_hi
    # Unknown circuit with no history falls back to the neutral prior.
    unknown = tracks.overtaking_factor(df, "no_such_circuit", cfg)
    assert unknown.source == "curated prior"


def test_wet_skill_orders_drivers():
    cfg = config.DEFAULT
    rows = []
    # rounds 1-4 wet, 5-8 dry. A is better in the wet, B worse, C neutral.
    wet_pos = {"A": [1, 2, 1, 2], "B": [6, 5, 6, 5], "C": [3, 4, 3, 4]}
    dry_pos = {"A": [5, 6, 5, 6], "B": [2, 1, 2, 1], "C": [3, 4, 3, 4]}
    for i in range(4):
        for d in ("A", "B", "C"):
            rows.append((2025, i + 1, d, wet_pos[d][i], 1))
            rows.append((2025, i + 5, d, dry_pos[d][i], 0))
    df = pd.DataFrame(rows, columns=["season", "round", "driver", "position", "wet"])
    z = weather.wet_skill(df, ["A", "B", "C"], cfg)
    assert z["A"] > z["C"] > z["B"]
    assert z["A"] > 0 > z["B"]
    # No wet column -> neutral.
    z2 = weather.wet_skill(df.drop(columns=["wet"]), ["A", "B", "C"], cfg)
    assert set(z2.values()) == {0.0}


def test_wet_tau_multiplier_monotonic():
    cfg = config.DEFAULT
    dry = weather.wet_tau_multiplier(0.0, cfg)
    wet = weather.wet_tau_multiplier(1.0, cfg)
    assert dry == 1.0
    assert wet == 1.0 + cfg.weather_tau_max_boost
    assert dry < weather.wet_tau_multiplier(0.5, cfg) < wet


def test_forecast_unavailable_without_network():
    # Unknown circuit and missing date resolve before any network call.
    assert weather.race_weather_forecast("no_such_circuit", "2026-05-24").available is False
    assert weather.race_weather_forecast("monaco", None).available is False
    assert weather.race_weather_forecast("monaco", "not-a-date").available is False


def test_championship_probabilities_are_valid():
    import numpy as np
    from src import data_loader, championship, config, features
    res, _ = data_loader.load_sample()
    season = int(res["season"].max())
    rnd = int(res[res["season"] == season]["round"].max())
    tgt = data_loader.target_for_round(res, season, rnd)
    field = tgt.drivers
    team_of = {d: tgt.team_of(d) for d in field}
    cur = championship.current_points(res, season)
    theta = championship.season_strength(res, field, team_of, config.ModelConfig())
    pdnf = [0.1] * len(field)
    dp, tp, proj = championship.simulate(theta, pdnf, field, team_of, cur,
                                         remaining=8, tau=1.0, n_sims=2000)
    assert abs(sum(dp.values()) - 1.0) < 1e-6      # exactly one champion per sim
    assert abs(sum(tp.values()) - 1.0) < 1e-6
    assert all(0.0 <= p <= 1.0 for p in dp.values())
    # With no races left the current leader is champion with certainty.
    dp0, _, _ = championship.simulate(theta, pdnf, field, team_of, cur,
                                      remaining=0, tau=1.0, n_sims=500)
    assert max(dp0.values()) == 1.0


def test_season_accuracy_returns_percentages():
    from src import data_loader, accuracy, config
    res, _ = data_loader.load_sample()
    acc = accuracy.season_accuracy(res, config.ModelConfig())
    assert acc is not None and acc["races"] >= 1
    for key in ("winner", "podium", "within3", "exact"):
        assert 0.0 <= acc[key] <= 1.0


def test_driver_number_lookup():
    from src import data_loader
    res, _ = data_loader.load_sample()
    rnd = int(res["round"].max())
    tgt = data_loader.target_for_round(res, int(res["season"].max()), rnd)
    assert tgt.number_of("hamilton") == 44          # from the fallback map
    assert tgt.number_of("verstappen") == 1
    assert tgt.number_of("not_a_real_driver") == "—"


def test_not_classified_runner_is_dnf():
    # A car many laps down that the feed marks 'N' (not classified) must be a DNF
    # even though its status string carries a lap count -- the Albon/Barcelona case.
    from src.data_loader import _did_not_finish
    assert _did_not_finish("+11 Laps", "N") is True
    assert _did_not_finish("+8 Laps", "N") is True
    # Classified lapped finishers (numeric positionText) stay finishers.
    assert _did_not_finish("+1 Lap", "18") is False
    assert _did_not_finish("2 Laps", "15") is False
    # Classified retirement that kept a numeric position is still a DNF.
    assert _did_not_finish("Power Unit", "15") is True
    # No status but not classified -> DNF.
    assert _did_not_finish(None, "N") is True


def test_ninety_percent_distance_rule():
    # Even if the source lists a many-laps-down car with a numeric position, the
    # 90%-distance rule classifies it as a DNF.
    import pandas as pd
    from src.data_loader import _normalise_results
    df = pd.DataFrame([
        dict(driverId="w", givenName="W", familyName="W", constructorName="A",
             position=1, positionText="1", status="Finished", grid=1, number=1, laps=66),
        dict(driverId="nc", givenName="N", familyName="C", constructorName="B",
             position=18, positionText="18", status="+11 Laps", grid=18, number=23, laps=55),
        dict(driverId="lap", givenName="L", familyName="P", constructorName="B",
             position=12, positionText="12", status="+2 Laps", grid=16, number=55, laps=64),
    ])
    out = _normalise_results(df, 2026, 7, "c")
    assert int(out[out.driver == "nc"]["dnf"].iloc[0]) == 1
    assert int(out[out.driver == "lap"]["dnf"].iloc[0]) == 0


def test_calibrate_params_valid_and_safe():
    from src import data_loader, calibration, config
    res, _ = data_loader.load_sample()
    weights, tau = calibration.calibrate_params(res, config.ModelConfig())
    assert set(weights) == set(calibration.WEIGHT_KEYS)
    for k, v in weights.items():
        lo, hi = calibration.WEIGHT_BOUNDS[k]
        assert lo <= v <= hi, (k, v)
    assert 0.6 <= tau <= 2.5
    # Thin data -> defaults, never an exception.
    import pandas as pd
    tiny = pd.DataFrame([dict(season=2026, round=1, circuit_id="c", driver="a",
                              driver_name="A", constructor="T", position=1,
                              mechanical_dnf=0, dnf=0, grid=1, wet=0)])
    w, t = calibration.calibrate_params(tiny, config.ModelConfig())
    assert w == {k: getattr(config.DEFAULT, k) for k in calibration.WEIGHT_KEYS}


def test_validation_metrics_are_well_formed():
    from src import data_loader, validation, config
    res, _ = data_loader.load_sample()
    out = validation.reliability_and_metrics(res, config.ModelConfig())
    assert out is not None
    m = out["metrics"]
    assert 0.0 <= m["brier"] <= 2.0
    assert 0.0 <= m["brier_uniform"] <= 2.0
    assert m["logloss"] > 0.0
    assert 0.0 <= m["top1"] <= 1.0
    assert m["skill"] <= 1.0
    for row in out["reliability"]:
        assert 0.0 <= row["obs_freq"] <= 1.0
        assert 0.0 <= row["mean_pred"] <= 1.0
        assert row["count"] >= 1


def test_calibration_recovers_known_temperature():
    # Orders sampled from Plackett-Luce at a known temperature must be best-fit by
    # a tau near that temperature -- the core of the auto-calibration.
    import numpy as np
    from src import calibration
    rng = np.random.default_rng(0)
    D, R, tau_true = 12, 80, 1.0
    strengths = np.linspace(2.0, -2.0, D)
    orders = []
    for _ in range(R):
        util = strengths / tau_true + rng.gumbel(size=D)
        orders.append(strengths[np.argsort(-util)])   # strengths in finishing order
    grid = np.arange(0.6, 2.5 + 1e-9, 0.05)
    best = float(grid[int(np.argmin([calibration._pl_nll(orders, float(t)) for t in grid]))])
    assert abs(best - tau_true) < 0.25


def test_calibrate_tau_in_range_and_safe():
    from src import data_loader, calibration, config
    res, _ = data_loader.load_sample()
    tau = calibration.calibrate_tau(res, config.ModelConfig())
    assert isinstance(tau, float) and 0.6 <= tau <= 2.5
    # Thin data -> falls back to the configured default rather than failing.
    import pandas as pd
    tiny = pd.DataFrame([dict(season=2026, round=1, circuit_id="c", driver="a",
                              driver_name="A", constructor="T", position=1,
                              mechanical_dnf=0, dnf=0, grid=1, wet=0)])
    assert calibration.calibrate_tau(tiny, config.ModelConfig()) == config.ModelConfig().tau


def test_lapped_runners_are_not_dnf():
    import pandas as pd
    from src import data_loader as dl
    df = pd.DataFrame([
        dict(driverId="win", position=1,  positionText="1",  status="Finished"),
        dict(driverId="lap", position=8,  positionText="8",  status="+1 Lap"),
        dict(driverId="lap2", position=11, positionText="11", status="2 Laps"),   # no '+'
        dict(driverId="cret", position=15, positionText="15", status="Power Unit"),# classified retirement
        dict(driverId="ret", position=18, positionText="R",  status="Accident"),
        dict(driverId="eng", position=19, positionText="R",  status="Engine"),
    ])
    out = dl._normalise_results(df, 2026, 1, "c").set_index("driver")
    assert out.loc["win", "dnf"] == 0
    assert out.loc["lap", "dnf"] == 0          # lapped finisher is NOT a DNF
    assert out.loc["lap2", "dnf"] == 0         # lap format without '+' still a finish
    assert out.loc["cret", "dnf"] == 1         # classified retirement IS a DNF
    assert out.loc["cret", "mechanical_dnf"] == 1
    assert out.loc["ret", "dnf"] == 1
    assert out.loc["eng", "dnf"] == 1
    assert out.loc["eng", "mechanical_dnf"] == 1   # engine = mechanical
    assert out.loc["ret", "mechanical_dnf"] == 0   # accident = not mechanical


def test_sprint_rounds_returns_int_set():
    from src import data_loader as dl
    s = dl.sprint_rounds(2026)
    assert isinstance(s, set)
    assert all(isinstance(x, int) for x in s)


def test_grid_and_sprint_projections():
    from src import data_loader, predict
    res, tgt = data_loader.load_sample()
    rep = predict.build_prediction(2026, results=res, target=tgt, offline=True, seed=1)
    assert len(rep.grid_table) == len(tgt.drivers)
    assert len(rep.sprint_table) == len(tgt.drivers)
    # Exactly one pole-sitter / one winner per simulation, so probabilities sum ~1.
    assert abs(sum(r["pole"] for r in rep.grid_table) - 1.0) < 0.02
    assert abs(sum(r["win"] for r in rep.sprint_table) - 1.0) < 0.02
    # Nested top-N probabilities are monotonic and bounded.
    for r in rep.grid_table:
        assert 0.0 <= r["pole"] <= r["front_row"] <= r["top10"] <= 1.0
    for r in rep.sprint_table:
        assert 0.0 <= r["win"] <= r["podium"] <= r["points"] <= 1.0
    from src import data_loader as dl
    base = pd.DataFrame({
        "driverId": ["leclerc", "norris", "verstappen"],
        "givenName": ["Charles", "Lando", "Max"],
        "familyName": ["Leclerc", "Norris", "Verstappen"],
        "constructorName": ["Ferrari", "McLaren", "Red Bull"],
        "position": [1, 2, 3], "grid": [1, 3, 2], "status": ["Finished"] * 3,
    })
    # Lowercase 'grid' (FastF1 Ergast) and a 'GridPosition' variant both populate.
    for col in ("grid", "GridPosition"):
        df = base.rename(columns={"grid": col})
        out = dl._normalise_results(df, 2026, 6, "monaco")
        assert out["grid"].tolist() == [1, 3, 2], f"grid lost with column {col!r}"


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #

def _predict_one(history: pd.DataFrame, field: list[str], circuit: str,
                 cfg: config.ModelConfig, elo_only: bool, seed: int):
    elo = ratings.compute_elo(history, k_factor=cfg.elo_k, base=cfg.elo_base,
                              regression_to_mean=cfg.elo_season_regression)
    if elo_only:
        theta = ratings.assemble_theta(field, elo)
        tau = 1.0
        p_dnf = np.full(len(field), cfg.dnf_prior_rate)
    else:
        form_z = features.recent_form(history, field, cfg.form_half_life, cfg.form_window)
        track_z = features.track_affinity(history, field, circuit, cfg.track_min_samples)
        dnf = features.dnf_rate(history, field, cfg.dnf_window,
                                cfg.dnf_prior_rate, cfg.dnf_prior_strength)
        team_of = {}
        if "constructor" in history.columns:
            h = history.sort_values(["season", "round"])
            for d in field:
                sub = h[h["driver"] == d]
                if len(sub):
                    team_of[d] = str(sub.iloc[-1]["constructor"])
        dev_z = features.constructor_development(history, field, team_of)
        # Qualifying pace from history only (no peek at the target's actual grid),
        # so the backtest stays a genuine pre-qualifying test.
        quali_z, _ = features.qualifying_strength(
            history, field, target_grid=None, window=cfg.quali_window)
        theta = ratings.assemble_theta(field, elo, form_z, track_z, dev_z=dev_z,
                                        quali_z=quali_z,
                                        w_form=cfg.w_form, w_track=cfg.w_track,
                                        w_dev=cfg.w_dev, w_quali=cfg.w_quali)
        track = tracks.overtaking_factor(history, circuit, cfg)
        tau = cfg.tau * track.tau_multiplier
        p_dnf = np.array([dnf[d] for d in field])
    sim = simulator.simulate_race(field, theta, p_dnf, tau=tau,
                                  n_sims=cfg.n_sims, seed=seed)
    return dict(zip(field, sim.p_win))


def backtest(path: str | None = None, warmup_races: int = 20):
    cfg = config.DEFAULT
    df = pd.read_csv(path or config.SAMPLE_DATA).sort_values(["season", "round"])
    race_keys = df[["season", "round"]].drop_duplicates().values.tolist()

    metrics = {m: {"top1": 0, "brier": [], "logloss": []}
               for m in ("full", "elo_only", "uniform")}
    n_scored = 0

    for idx, (season, rnd) in enumerate(race_keys):
        if idx < warmup_races:
            continue
        history = df[(df["season"] < season) |
                     ((df["season"] == season) & (df["round"] < rnd))]
        race = df[(df["season"] == season) & (df["round"] == rnd)]
        field = race["driver"].tolist()
        circuit = race["circuit_id"].iloc[0]
        winner = race.loc[race["position"].idxmin(), "driver"]
        n_scored += 1

        preds = {
            "full": _predict_one(history, field, circuit, cfg, False, seed=idx),
            "elo_only": _predict_one(history, field, circuit, cfg, True, seed=idx),
            "uniform": {d: 1 / len(field) for d in field},
        }
        for m, p in preds.items():
            # Argmax with random tie-breaking (so the uniform baseline, where all
            # probabilities are equal, does not always pick the same first key).
            mx = max(p.values())
            tied = [d for d in field if p[d] >= mx - 1e-12]
            pred_winner = tied[np.random.default_rng(idx).integers(len(tied))]
            metrics[m]["top1"] += int(pred_winner == winner)
            # multiclass Brier and log-loss over the win outcome
            brier = sum((p[d] - (1.0 if d == winner else 0.0)) ** 2 for d in field)
            metrics[m]["brier"].append(brier)
            pw = max(p[winner], 1e-6)
            metrics[m]["logloss"].append(-math.log(pw))

    print(f"Backtest over {n_scored} races (warm-up {warmup_races}); "
          f"sample data, {len(field)}-car field.\n")
    print(f"{'model':10}{'top-1 acc':>12}{'brier':>10}{'log-loss':>10}")
    for m in ("full", "elo_only", "uniform"):
        top1 = metrics[m]["top1"] / n_scored
        brier = float(np.mean(metrics[m]["brier"]))
        ll = float(np.mean(metrics[m]["logloss"]))
        print(f"{m:10}{top1:11.3f}{brier:10.3f}{ll:10.3f}")
    return metrics


if __name__ == "__main__":
    backtest()
