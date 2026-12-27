"""Shared machinery for the per-series models.

A series model (racepredict/models/*.py) decides *what* goes into a prediction:
which features, their default weights and bounds, the retirement model, how sprints
and regulation resets behave, how many places score points. This module does the
rest the same way for every series:

  * builds leakage-free samples: each past race scored only with results before it;
  * fits the feature weights and the temperature tau by Plackett-Luce maximum
    likelihood, keeping fitted weights only if they beat the defaults on held-out
    races (otherwise the series' defaults stand);
  * reports walk-forward accuracy against a uniform baseline, plus a reliability table;
  * predicts the next race by simulating each class separately.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .core import elo, features as F
from .core.simulate import pl_neg_loglik, simulate, win_probabilities

TAU_LO, TAU_HI = 0.5, 4.5


@dataclass
class Field:
    """The entries of one class in one race."""
    season: int
    session_type: str
    car_class: str
    circuit_id: str | None
    entries: list[str]
    members: list[tuple]
    names: list[str]
    numbers: list[str]
    teams: list[str]
    constructors: list[str]
    grid: list | None = None


@dataclass
class SeriesModel:
    id: str
    name: str
    series: tuple[str, ...]                     # dataset series this model serves
    weights: dict[str, float]                   # feature -> default weight
    bounds: dict[str, tuple[float, float]]
    tau: float = 1.3
    session_tau: dict[str, float] = field(default_factory=lambda: {"sprint": 0.85})
    dnf_prior: float = 0.10
    session_dnf: dict[str, float] = field(default_factory=lambda: {"sprint": 0.6})
    split_causes: bool = False                  # source says why cars retire
    elo_k: float = 24.0
    season_regression: float = 0.30
    reset_seasons: frozenset[int] = frozenset()
    reset_extra: float = 0.25                   # extra pull to the mean in a reset year
    reset_tau: float = 1.2                      # wider field early in a reset year
    group_col: str = "team"                     # team or constructor for team features / mechanical DNFs
    points_depth: int = 10
    session_points: dict[str, int] = field(default_factory=dict)   # e.g. sprint pays fewer places
    use_overtaking: bool = False                # needs grid data
    notes: str = ""

    # ------------------------------------------------------------------ inputs
    def feature_values(self, hist: pd.DataFrame, f: Field) -> dict[str, np.ndarray]:
        """Default feature set; a series model overrides this to add or drop features."""
        out = {}
        for name in self.weights:
            if name == "form":
                out[name] = F.driver_form(hist, f.members)
            elif name == "team":
                out[name] = F.group_form(hist, f.teams, "team")
            elif name == "constructor":
                out[name] = F.group_form(hist, f.constructors, "constructor", half_life=6, window=14)
            elif name == "track":
                out[name] = F.track_affinity(hist, f.members, f.circuit_id)
            elif name == "dev":
                out[name] = F.development(hist, getattr(f, self.group_col + "s"), self.group_col, f.season)
            elif name == "grid":
                out[name] = F.grid_signal(hist, f.members, f.grid)
            else:
                raise KeyError(f"{self.id}: unknown feature {name}")
        return out

    def tau_multiplier(self, hist: pd.DataFrame, f: Field, races_into_season: int) -> float:
        m = self.session_tau.get(f.session_type, 1.0)
        if f.season in self.reset_seasons:
            # widest at the opener, back to normal by round 8
            m *= 1 + (self.reset_tau - 1) * max(0.0, 1 - races_into_season / 8)
        if self.use_overtaking:
            m *= F.overtaking_multiplier(hist, f.circuit_id)
        return m

    def p_dnf(self, hist: pd.DataFrame, f: Field) -> np.ndarray:
        p = F.retirement_probability(hist, f.members, getattr(f, self.group_col + "s"), self.group_col,
                                     prior=self.dnf_prior, split_causes=self.split_causes)
        return np.clip(p * self.session_dnf.get(f.session_type, 1.0), 0.0, 0.9)

    # ------------------------------------------------------------------ helpers
    def elo_snapshots(self, df: pd.DataFrame) -> dict:
        d = df.assign(_w=np.where(df["session_type"] == "sprint", 0.5, 1.0))
        return elo.snapshots(d, "drivers", k=self.elo_k, season_regression=self.season_regression,
                             reset_seasons=set(self.reset_seasons), reset_extra=self.reset_extra,
                             weight_col="_w")


def field_from_rows(rows: pd.DataFrame, circuit_id: str | None = None, session_type: str | None = None,
                    use_grid: bool = True) -> Field:
    r0 = rows.iloc[0]
    return Field(
        season=int(r0["season"]), session_type=session_type or r0["session_type"], car_class=r0["car_class"],
        circuit_id=circuit_id if circuit_id is not None else r0["circuit_id"],
        entries=rows["entry"].tolist(), members=[tuple(x) for x in rows["drivers"]],
        names=[" / ".join(n) if n else e for n, e in zip(rows["driver_names"], rows["entry"])],
        numbers=rows["number"].astype(str).tolist(), teams=rows["team"].tolist(),
        constructors=rows["constructor"].tolist(),
        grid=rows["grid"].tolist() if use_grid and rows["grid"].notna().any() else None,
    )


# ---------------------------------------------------------------------- samples
def build_samples(model: SeriesModel, df: pd.DataFrame, n_races: int = 40, snaps: dict | None = None,
                  use_known_grid: bool = True) -> list[dict]:
    """Leakage-free (history before each race) inputs and outcomes for the last
    `n_races` races, one sample per class."""
    snaps = snaps or model.elo_snapshots(df)
    keys = sorted(df["race_key"].unique().tolist())
    samples = []
    for rk in keys[-n_races:]:
        hist = df[df["race_key"].map(lambda k: k < rk)]
        if hist.empty:
            continue
        race = df[df["race_key"].map(lambda k: k == rk)]
        into_season = len({k for k in keys if k[0] == rk[0] and k < rk})
        for cls, rows in race.groupby("car_class", sort=False):
            if len(rows) < 3:
                continue
            f = field_from_rows(rows, use_grid=use_known_grid)
            ratings = snaps[rk]
            base = np.array([elo.entry_logit(ratings, m) for m in f.members])
            z = model.feature_values(hist, f)
            mult = model.tau_multiplier(hist, f, into_season)
            finishers = rows.reset_index(drop=True)
            finishers = finishers[finishers["position"].notna()].sort_values("position")
            order = finishers.index.to_numpy()
            if len(order) < 3:
                continue
            winner_rows = rows.reset_index(drop=True)
            winner = winner_rows.index[winner_rows["position"] == 1]
            samples.append({"race": rk, "class": cls, "base": base, "z": z, "mult": mult, "order": order,
                            "winner": int(winner[0]) if len(winner) else None, "n": len(rows)})
    return samples


def _theta(s: dict, w: dict) -> np.ndarray:
    t = s["base"].copy()
    for k, v in w.items():
        t = t + v * s["z"][k]
    return t


FIT_TOP = 10   # placings scored when fitting (see pl_neg_loglik)


def _nll(samples: list[dict], w: dict, tau: float) -> float:
    return pl_neg_loglik([_theta(s, w)[s["order"]] / s["mult"] for s in samples], tau, top=FIT_TOP)


def _fit_tau(samples: list[dict], w: dict) -> float:
    grid = np.arange(TAU_LO, TAU_HI + 1e-9, 0.05)
    return float(grid[int(np.argmin([_nll(samples, w, t) for t in grid]))])


# ------------------------------------------------------------------ calibration
def calibrate(model: SeriesModel, samples: list[dict], reg: float = 0.4) -> dict:
    """Fit weights (held-out guarded) and tau. Returns a dict ready for JSON."""
    defaults = dict(model.weights)
    if len(samples) < 6:
        tau = _fit_tau(samples, defaults) if len(samples) >= 3 else model.tau
        return {"weights": defaults, "tau": tau, "fitted": False, "reason": "too few races to fit weights"}
    val = samples[::3]
    train = [s for i, s in enumerate(samples) if i % 3]
    ref_tau = _fit_tau(train, defaults)
    grids = {k: np.round(np.arange(lo, hi + 1e-9, 0.05), 3) for k, (lo, hi) in model.bounds.items()}

    def objective(w):
        pen = reg * len(train) * sum((w[k] - defaults[k]) ** 2 for k in w)
        return _nll(train, w, ref_tau) + pen

    w = dict(defaults)
    for _ in range(3):
        for k in w:
            best_v, best = w[k], objective(w)
            for v in grids[k]:
                trial = {**w, k: float(v)}
                o = objective(trial)
                if o < best:
                    best, best_v = o, float(v)
            w[k] = best_v
    fitted_ok = _nll(val, w, _fit_tau(train, w)) < _nll(val, defaults, _fit_tau(train, defaults))
    chosen = w if fitted_ok else defaults
    return {"weights": chosen, "tau": _fit_tau(samples, chosen), "fitted": bool(fitted_ok),
            "reason": "fitted weights beat the defaults on held-out races" if fitted_ok
            else "fitted weights did not generalise; series defaults kept"}


# ------------------------------------------------------------------- validation
def validate(samples: list[dict], weights: dict, tau: float, n_bins: int = 10) -> dict | None:
    brier, brier_u, ll, ll_u, top1, preds = [], [], [], [], [], []
    for s in samples:
        if s["winner"] is None:
            continue
        p = win_probabilities(_theta(s, weights), tau * s["mult"])
        n = len(p)
        o = np.zeros(n)
        o[s["winner"]] = 1
        brier.append(float(((p - o) ** 2).sum()))
        brier_u.append(float(((np.full(n, 1 / n) - o) ** 2).sum()))
        ll.append(-float(np.log(max(p[s["winner"]], 1e-12))))
        ll_u.append(float(np.log(n)))
        top1.append(float(np.argmax(p) == s["winner"]))
        preds.extend(zip(p.tolist(), o.tolist()))
    if len(brier) < 3:
        return None
    arr = np.array(preds)
    edges = np.linspace(0, 1, n_bins + 1)
    rel = []
    for b in range(n_bins):
        m = (arr[:, 0] >= edges[b]) & ((arr[:, 0] < edges[b + 1]) if b < n_bins - 1 else (arr[:, 0] <= 1))
        if m.sum():
            rel.append({"mean_pred": float(arr[m, 0].mean()), "obs_freq": float(arr[m, 1].mean()),
                        "count": int(m.sum())})
    bm, bu = float(np.mean(brier)), float(np.mean(brier_u))
    return {"races": len(brier), "brier": bm, "brier_uniform": bu, "skill": 1 - bm / bu if bu else 0.0,
            "logloss": float(np.mean(ll)), "logloss_uniform": float(np.mean(ll_u)),
            "top1": float(np.mean(top1)), "top1_uniform": float(np.mean([1 / s["n"] for s in samples
                                                                          if s["winner"] is not None])),
            "reliability": rel}


# ------------------------------------------------------------------- prediction
def next_race_inputs(model: SeriesModel, df: pd.DataFrame, weights: dict, tau: float, snaps: dict | None = None,
                     circuit_id: str | None = None, session_type: str = "race", n_sims: int = 20_000) -> dict:
    """Inputs and simulated probabilities for the next race, using the field of the
    most recent race in each class. The app re-simulates on the phone when the user
    moves the sliders, so the per-entry components are published alongside."""
    snaps = snaps or model.elo_snapshots(df)
    ratings = snaps[("final",)]
    keys = sorted(df["race_key"].unique().tolist())
    last_season = keys[-1][0]
    into_season = len([k for k in keys if k[0] == last_season and k[3] == "race"])
    classes = []
    for cls, rows_all in df[df["season"] == last_season].groupby("car_class", sort=False):
        last_key = max(rows_all["race_key"])
        rows = rows_all[rows_all["race_key"] == last_key]
        # one row per car: a source that still lists a car twice must not field it twice
        rows = rows.sort_values("position", na_position="last").drop_duplicates("entry")
        f = field_from_rows(rows, circuit_id=circuit_id, session_type=session_type, use_grid=False)
        base = np.array([elo.entry_logit(ratings, m) for m in f.members])
        z = model.feature_values(df, f)
        mult = model.tau_multiplier(df, f, into_season)
        p_dnf = model.p_dnf(df, f)
        theta = base + sum(weights[k] * z[k] for k in weights)
        depth = model.session_points.get(session_type, model.points_depth)
        sim = simulate(f.entries, theta, p_dnf, tau * mult, points_depth=depth, n_sims=n_sims, seed=7)
        entries = []
        for i in range(len(f.entries)):
            entries.append({
                "entry": f.entries[i], "number": f.numbers[i], "name": f.names[i], "team": f.teams[i],
                "constructor": f.constructors[i], "base": round(float(base[i]), 4),
                "z": {k: round(float(z[k][i]), 4) for k in z}, "p_dnf": round(float(p_dnf[i]), 4),
                "p_win": round(float(sim.p_win[i]), 4), "p_podium": round(float(sim.p_podium[i]), 4),
                "p_points": round(float(sim.p_points[i]), 4),
                "exp_position": round(float(sim.expected_position[i]), 2),
            })
        entries.sort(key=lambda e: -e["p_win"])
        classes.append({"class": cls, "tau_multiplier": round(mult, 4), "entries": entries})
    return {"session_type": session_type, "field_from": list(keys[-1]), "classes": classes}


def run_series(model: SeriesModel, df: pd.DataFrame, n_races: int = 40,
               upcoming: list[dict] | None = None, schedule: dict | None = None,
               official: dict | None = None) -> dict:
    """Calibrate, validate and predict: the JSON the iOS app reads for one series."""
    snaps = model.elo_snapshots(df)
    samples = build_samples(model, df, n_races=n_races, snaps=snaps)
    # Honest accuracy: fit on the earlier two thirds, score the latest third only.
    cut = (2 * len(samples)) // 3
    early = calibrate(model, samples[:cut]) if cut >= 3 else {"weights": model.weights, "tau": model.tau}
    metrics = validate(samples[cut:], early["weights"], early["tau"])
    defaults_metrics = validate(samples[cut:], model.weights, model.tau)
    cal = calibrate(model, samples)          # published settings use every race
    # The same backtest without the real grid: what the app can say before qualifying.
    has_grid = "grid" in model.weights and df["grid"].notna().any()
    pre_metrics, cal_pre = None, None
    if has_grid:
        # Before qualifying the grid term is only a proxy (recent qualifying form), so
        # it gets its own fitted weights and tau rather than borrowing the post-quali ones.
        pre = build_samples(model, df, n_races=n_races, snaps=snaps, use_known_grid=False)
        c = (2 * len(pre)) // 3
        early_pre = calibrate(model, pre[:c]) if c >= 3 else {"weights": model.weights, "tau": model.tau}
        pre_metrics = validate(pre[c:], early_pre["weights"], early_pre["tau"])
        cal_pre = calibrate(model, pre)
    nxt_cal = cal_pre or cal
    nxt = next_race_inputs(model, df, nxt_cal["weights"], nxt_cal["tau"], snaps=snaps)
    upcoming = upcoming or []
    nxt["event"] = upcoming[0] if upcoming else None
    champ, table = None, None
    from .championship import POINTS, project, remaining_sessions, season_status, shared_rows, table_standings
    status = season_status(df, upcoming, schedule=schedule)
    season = status["season"]
    if status["status"] == "final":
        upcoming_this = []
    else:
        upcoming_this = upcoming
    try:
        table = table_standings(df, model.id, season, official)
        table["status"] = status["status"]
    except Exception as e:  # noqa: BLE001 - the race prediction stands on its own
        table = {"error": str(e)}
    cur = df[df["season"] == season]
    single = cur["car_class"].fillna("").nunique() <= 1 and not shared_rows(cur)
    # A projection needs one field (not several classes) and to know what's left: the
    # published schedule, or last season's race count while a season is under way.
    remaining = None
    if upcoming_this:
        remaining = remaining_sessions(df, upcoming_this)
    elif status["status"] == "final":
        remaining = []
    elif status["estimated_left"]:
        remaining = status["estimated_left"]
    # NASCAR's title goes through playoff resets the points sum doesn't capture.
    playoffs = model.id.startswith("nascar")
    if model.id in POINTS and single and remaining is not None and not playoffs:
        try:
            champ = project(model, df, nxt_cal["weights"], nxt_cal["tau"], remaining, official=official)
            champ["remaining_estimated"] = bool(not upcoming_this and remaining)
        except Exception as e:  # noqa: BLE001
            champ = {"error": str(e)}
    return {
        "model": model.id, "name": model.name, "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seasons": sorted(int(s) for s in df["season"].unique()), "races_in_history": int(df["race_key"].nunique()),
        "weights": {k: round(v, 3) for k, v in cal["weights"].items()}, "default_weights": model.weights,
        "bounds": {k: list(v) for k, v in model.bounds.items()},
        "tau": round(cal["tau"], 3),
        "before_qualifying": ({"weights": {k: round(v, 3) for k, v in cal_pre["weights"].items()},
                               "tau": round(cal_pre["tau"], 3), "fitted": cal_pre["fitted"]} if cal_pre else None),
        "session_tau": model.session_tau, "session_dnf": model.session_dnf,
        "calibration": {"fitted": cal["fitted"], "reason": cal["reason"], "samples": len(samples)},
        "accuracy": metrics, "accuracy_before_qualifying": pre_metrics,
        "accuracy_with_defaults": defaults_metrics,
        "accuracy_note": ("out of sample: weights and tau fitted on earlier races, scored on the latest third. "
                          "'accuracy' uses the real starting grid where the series publishes one; "
                          "'accuracy_before_qualifying' uses recent qualifying form instead."),
        "points_depth": model.points_depth, "notes": model.notes,
        "next": nxt,
        "championship": champ,
        "standings": table,
    }
