"""Offline tests for the multi-series predictor (synthetic data, no network)."""
import numpy as np
import pandas as pd
import pytest

from racepredict import data as D
from racepredict import model as M
from racepredict.core import elo
from racepredict.core.simulate import pl_neg_loglik, simulate, win_probabilities
from racepredict.registry import MODELS


def _old_pl(u, tau):
    x = u / tau
    running, ll = x[-1], 0.0
    for k in range(len(x) - 2, -1, -1):
        running = np.logaddexp(running, x[k])
        ll += x[k] - running
    return -ll


def test_pl_full_order_matches_reference():
    x = np.random.default_rng(0).normal(size=15)
    assert pl_neg_loglik([x], 1.4) == pytest.approx(_old_pl(x, 1.4))


def test_pl_top1_is_softmax_of_winner():
    x = np.array([1.0, 0.2, -0.5, 0.1])
    assert pl_neg_loglik([x], 1.0, top=1) == pytest.approx(-np.log(win_probabilities(x, 1.0)[0]))


def test_simulator_matches_exact_win_probability():
    theta = np.array([1.0, 0.5, 0.0, -0.5])
    sim = simulate(["a", "b", "c", "d"], theta, np.zeros(4), tau=1.0, n_sims=60_000, seed=1)
    assert np.allclose(sim.p_win, win_probabilities(theta, 1.0), atol=0.01)


def test_dnf_never_classified():
    sim = simulate(["a", "b"], np.array([5.0, 0.0]), np.array([0.5, 0.0]), tau=1.0, n_sims=20_000, seed=2)
    assert sim.p_win[0] == pytest.approx(0.5, abs=0.02)      # wins whenever it finishes
    assert sim.p_win.sum() == pytest.approx(1.0, abs=1e-9)


def _synthetic(n_seasons=3, n_rounds=10, n_drivers=12, classes=("A",), crew=1, seed=0):
    """Drivers with a fixed true strength; finishing orders drawn from PL."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in classes:
        true = {f"{c}{i}": 1.5 - 3 * i / n_drivers for i in range(n_drivers)}
        for season in range(2023, 2023 + n_seasons):
            for rnd in range(1, n_rounds + 1):
                keys = list(true)
                g = -np.log(-np.log(rng.random(len(keys))))
                order = np.argsort(-(np.array([true[k] for k in keys]) + g))
                for pos, i in enumerate(order, start=1):
                    k = keys[i]
                    idx = int(i)
                    rows.append({
                        "season": season, "round": rnd, "date": "", "event_id": f"{rnd:02d}", "circuit_id": f"c{rnd}",
                        "session": "race", "session_type": "race", "car_class": c, "entry": f"{season}:{c}:{k}",
                        "number": k, "drivers": tuple(f"{k}-{j}" for j in range(crew)), "driver_names": (k,),
                        "team": f"{c}T{idx // 2}", "constructor": f"{c}T{idx // 2}",
                        "position": pos, "status": "finished", "dnf": 0, "dnf_mech": 0, "dnf_acc": 0,
                        "grid": pos, "laps": 10,
                    })
    return D.frame(rows)


def test_elo_recovers_true_order():
    df = _synthetic(n_seasons=2, n_rounds=15)
    r = elo.run(df, "drivers", k=24)
    strongest = max(r, key=r.get)
    weakest = min(r, key=r.get)
    assert strongest.startswith("A0") or strongest.startswith("A1")
    assert weakest.startswith("A11") or weakest.startswith("A10")


def test_elo_snapshots_have_no_leakage():
    df = _synthetic(n_seasons=1, n_rounds=3)
    snaps = elo.snapshots(df, "drivers")
    first = sorted(df["race_key"].unique().tolist())[0]
    assert snaps[first] == {}                         # nothing known before the first race


def test_crews_share_updates():
    df = _synthetic(n_seasons=1, n_rounds=5, crew=3)
    r = elo.run(df, "drivers")
    assert r["A0-0"] == pytest.approx(r["A0-1"]) == pytest.approx(r["A0-2"])


def test_multiclass_samples_are_per_class():
    df = _synthetic(n_seasons=1, n_rounds=8, classes=("GTP", "GTD"))
    m = MODELS["imsa"]
    samples = M.build_samples(m, df, n_races=5)
    assert {s["class"] for s in samples} == {"GTP", "GTD"}
    assert all(s["n"] == 12 for s in samples)


def test_run_series_end_to_end_beats_uniform():
    df = _synthetic(n_seasons=3, n_rounds=12)
    out = M.run_series(MODELS["f2"], df, n_races=30)
    acc = out["accuracy"]
    assert acc["skill"] > 0                  # better than picking at random
    entries = out["next"]["classes"][0]["entries"]
    assert sum(e["p_win"] for e in entries) == pytest.approx(1.0, abs=0.01)
    assert entries[0]["name"] in ("A0", "A1", "A2")


@pytest.mark.parametrize("sid", list(MODELS))
def test_every_model_has_bounds_for_its_weights(sid):
    m = MODELS[sid]
    assert set(m.weights) == set(m.bounds)
    assert all(lo <= m.weights[k] <= hi for k, (lo, hi) in m.bounds.items())


def test_remaining_sessions_skip_what_already_ran():
    import pandas as pd
    from racepredict.championship import remaining_sessions
    df = pd.DataFrame({"season": [2026, 2026, 2026], "round": [21, 22, 22],
                       "session_type": ["race", "sprint", "sprint"]})
    up = [{"round": 22, "sessions": ["sprint", "race"]}, {"round": 23, "sessions": ["race"]}]
    assert remaining_sessions(df, up) == ["race", "race"]
    assert remaining_sessions(df, []) == []
