"""Championship projection: current points plus the remaining races, simulated.

Each simulated season plays every remaining race with the same strengths and
retirement probabilities the race prediction uses (Plackett-Luce + DNF layer),
adds the points, and records the final order. Drivers' and teams' tables come
from the same simulated seasons, so they are consistent with each other.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import elo
from .model import SeriesModel, field_from_rows

POINTS = {
    "f1": {"race": [25, 18, 15, 12, 10, 8, 6, 4, 2, 1], "sprint": [8, 7, 6, 5, 4, 3, 2, 1]},
    "motogp": {"race": [25, 20, 16, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
               "sprint": [12, 9, 7, 6, 5, 4, 3, 2, 1]},
    "f2": {"race": [25, 18, 15, 12, 10, 8, 6, 4, 2, 1], "sprint": [10, 8, 6, 5, 4, 3, 2, 1]},
}
POINTS["moto2"] = POINTS["moto3"] = {"race": POINTS["motogp"]["race"]}
POINTS["motoe"] = {"race": POINTS["motogp"]["race"]}
POINTS["dtm"] = {"race": [25, 20, 16, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]}
POINTS["f3"] = {"race": POINTS["f1"]["race"], "sprint": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]}


def remaining_sessions(df: pd.DataFrame, upcoming: list[dict]) -> list[str]:
    """Session types still to run, skipping any already in the results
    (a sprint run on Saturday while the race is on Sunday)."""
    season = int(df["season"].max())
    done = set(zip(df.loc[df["season"] == season, "round"], df.loc[df["season"] == season, "session_type"]))
    out = []
    for ev in upcoming:
        for typ in ev.get("sessions", ["race"]):
            if (ev.get("round"), typ) not in done:
                out.append(typ)
    return out


def points_from_positions(cur: pd.DataFrame, table: dict) -> pd.Series:
    """Points by finishing position, for sources that publish no points (Wikipedia
    standings tables). Bonus points (pole, fastest lap) aren't included."""
    def pts(row):
        scale = table.get(row["session_type"], table["race"])
        pos = row["position"]
        return float(scale[int(pos) - 1]) if pd.notna(pos) and 1 <= int(pos) <= len(scale) else 0.0
    return cur.apply(pts, axis=1)


def standings(df: pd.DataFrame, season: int, key: str = "driver", table: dict | None = None) -> pd.Series:
    """Points so far this season, from the published results (or from positions when
    the source has no points and a points table is given)."""
    cur = df[df["season"] == season]
    pts = cur.get("points")
    if pts is None:
        raise ValueError("results carry no points")
    if table and float(pts.sum()) == 0.0:
        cur = cur.assign(points=points_from_positions(cur, table))
    if key == "driver":
        s = cur.assign(k=cur["drivers"].map(lambda d: d[0])).groupby("k")["points"].sum()
    else:
        s = cur.groupby("team")["points"].sum()
    return s.sort_values(ascending=False)


def project(model: SeriesModel, df: pd.DataFrame, weights: dict, tau: float, remaining: list[str],
            sims: int = 20_000, seed: int = 11) -> dict:
    """remaining: session types still to run, e.g. ["race", "sprint", "race"]."""
    table = POINTS.get(model.id)
    if table is None:
        raise ValueError(f"no points table for {model.id}")
    season = int(df["season"].max())
    snaps = model.elo_snapshots(df)
    ratings = snaps[("final",)]
    last_key = max(df[df["season"] == season]["race_key"])
    rows = df[(df["race_key"] == last_key)]
    f = field_from_rows(rows, session_type="race", use_grid=False)
    base = np.array([elo.entry_logit(ratings, m) for m in f.members])
    z = model.feature_values(df, f)
    theta = base + sum(weights[k] * z[k] for k in weights)
    p_dnf = model.p_dnf(df, f)

    drivers = [m[0] for m in f.members]
    teams = f.teams
    cur = standings(df, season, "driver", table)
    start = np.array([float(cur.get(d, 0.0)) for d in drivers])
    rng = np.random.default_rng(seed)
    n = len(drivers)
    total = np.tile(start, (sims, 1))
    for typ in remaining:
        pts = np.array(table.get(typ, table["race"]) + [0] * n, float)[:n]
        mult = model.session_tau.get(typ, 1.0)
        dnf = np.clip(p_dnf * model.session_dnf.get(typ, 1.0), 0, 0.9)
        g = -np.log(-np.log(rng.random((sims, n))))
        util = theta[None, :] / (tau * mult) + g
        out = rng.random((sims, n)) < dnf[None, :]
        util = np.where(out, -1e9 + g, util)
        order = np.argsort(-util, axis=1)
        place_pts = np.where(out[np.arange(sims)[:, None], order], 0.0, pts[None, :])
        np.add.at(total, (np.arange(sims)[:, None], order), place_pts)

    # drivers: final rank by points (ties broken randomly, which is fair here)
    jitter = rng.random(total.shape) * 1e-6
    rank = (-(total + jitter)).argsort(axis=1).argsort(axis=1) + 1
    drv = []
    for i, d in enumerate(drivers):
        drv.append({"id": d, "name": f.names[i], "number": f.numbers[i], "team": teams[i],
                    "points_now": start[i], "p_champion": float((rank[:, i] == 1).mean()),
                    "p_top3": float((rank[:, i] <= 3).mean()),
                    "p_position": [float((rank[:, i] == k).mean()) for k in range(1, 6)],
                    "expected_points": float(total[:, i].mean())})
    drv.sort(key=lambda r: -r["expected_points"])

    # teams: their drivers' points; teams missing from the field keep their current points
    team_now = standings(df, season, "team", table)
    names = sorted(set(teams) | set(team_now.index))
    tt = np.zeros((sims, len(names)))
    for j, t in enumerate(names):
        idx = [i for i, x in enumerate(teams) if x == t]
        gained = (total[:, idx] - start[idx]).sum(axis=1) if idx else 0.0
        tt[:, j] = float(team_now.get(t, 0.0)) + gained
    trank = (-(tt + rng.random(tt.shape) * 1e-6)).argsort(axis=1).argsort(axis=1) + 1
    tm = [{"team": t, "points_now": float(team_now.get(t, 0.0)), "p_champion": float((trank[:, j] == 1).mean()),
           "p_position": [float((trank[:, j] == k).mean()) for k in range(1, 6)],
           "expected_points": float(tt[:, j].mean())} for j, t in enumerate(names)]
    tm.sort(key=lambda r: -r["expected_points"])
    estimated = float(df.loc[df["season"] == season, "points"].sum()) == 0.0
    return {"season": season, "remaining": remaining, "sims": sims, "drivers": drv, "teams": tm,
            "points_note": "estimated from finishing positions (bonus points not included)" if estimated else None}
