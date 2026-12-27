"""Championship projection: current points plus the remaining races, simulated.

Each simulated season plays every remaining race with the same strengths and
retirement probabilities the race prediction uses (Plackett-Luce + DNF layer),
adds the points, and records the final order. Drivers' and teams' tables come
from the same simulated seasons, so they are consistent with each other.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .core import elo
from .model import SeriesModel, field_from_rows

FIA = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
MOTO = [25, 20, 16, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
POINTS = {
    "f1": {"race": FIA, "sprint": [8, 7, 6, 5, 4, 3, 2, 1]},
    "motogp": {"race": MOTO, "sprint": [12, 9, 7, 6, 5, 4, 3, 2, 1]},
    "f2": {"race": FIA, "sprint": [10, 8, 6, 5, 4, 3, 2, 1]},
    "f3": {"race": FIA, "sprint": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]},
    "moto2": {"race": MOTO}, "moto3": {"race": MOTO}, "motoe": {"race": MOTO},
    "dtm": {"race": MOTO},
    "btcc": {"race": [20, 17, 15, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]},
    "super-formula": {"race": [20, 15, 11, 8, 6, 5, 4, 3, 2, 1]},
    "formula-e": {"race": FIA}, "f1-academy": {"race": FIA}, "f4-spain": {"race": FIA},
    "eurocup-3": {"race": FIA},
    "supercars": {"race": [100, 92, 86, 80, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56, 54, 52, 50, 48, 46, 44,
                           42, 40, 38, 36, 34, 32]},
    "indycar": {"race": [50, 40, 35, 32, 30, 28, 26, 24, 22, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
                         9, 8, 7, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5]},
    "nascar-cup": {"race": [40, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
                            16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1]},
    "imsa": {"race": [350, 320, 300, 280, 260, 250, 240, 230, 220, 210, 200, 190, 180, 170, 160, 150, 140,
                      130, 120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]},
    "wec": {"race": FIA}, "elms": {"race": FIA}, "alms": {"race": FIA}, "gtwc-europe": {"race": FIA},
}
POINTS["nascar-oreilly"] = POINTS["nascar-truck"] = POINTS["nascar-cup"]
POINTS["imsa-mpc"] = POINTS["imsa"]
# Races worth more than the others, by a word in the event id.
MULTIPLIER = {"wec": [(("lms", "le-mans", "lemans"), 2.0)]}
SERIES_NOTES = {
    "nascar-cup": "Regular points only: the playoff resets that decide the NASCAR title aren't modelled.",
    "nascar-oreilly": "Regular points only: the playoff resets that decide the NASCAR title aren't modelled.",
    "nascar-truck": "Regular points only: the playoff resets that decide the NASCAR title aren't modelled.",
    "gtwc-europe": "Sprint and Endurance Cup rounds combined, standard points per finish.",
    "wec": "Le Mans counts double; other longer races' bonus isn't included.",
}
CLASS_ORDER = ["Hypercar", "GTP", "LMP2", "LMP2 Pro/Am", "LMP3", "GTDPRO", "GTD Pro", "GTD", "LMGT3", "GT",
               "GS", "TCR"]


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


def points_from_positions(cur: pd.DataFrame, table: dict, series: str | None = None) -> pd.Series:
    """Points by finishing position, for sources that publish no points (Wikipedia
    standings tables). Bonus points (pole, fastest lap) aren't included."""
    mult = MULTIPLIER.get(series or "", [])

    def pts(row):
        scale = table.get(row["session_type"], table["race"])
        pos = row["position"]
        base = float(scale[int(pos) - 1]) if pd.notna(pos) and 1 <= int(pos) <= len(scale) else 0.0
        ev = str(row.get("event_id", "")).lower()
        return base * next((m for words, m in mult if any(w in ev for w in words)), 1.0)
    return cur.apply(pts, axis=1)


def standings(df: pd.DataFrame, season: int, key: str = "driver", table: dict | None = None,
              series: str | None = None) -> pd.Series:
    """Points so far this season, from the published results (or from positions when
    the source has no points and a points table is given)."""
    cur = df[df["season"] == season]
    pts = cur.get("points")
    if pts is None:
        raise ValueError("results carry no points")
    if table and float(pts.sum()) == 0.0:
        cur = cur.assign(points=points_from_positions(cur, table, series))
    if key == "driver":
        s = cur.assign(k=cur["drivers"].map(lambda d: d[0])).groupby("k")["points"].sum()
    else:
        s = cur.groupby("team")["points"].sum()
    return s.sort_values(ascending=False)


def project(model: SeriesModel, df: pd.DataFrame, weights: dict, tau: float, remaining: list[str],
            sims: int = 20_000, seed: int = 11, official: dict | None = None) -> dict:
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
    cur = standings(df, season, "driver", table, model.id)
    published = official_points(official, df, season)
    if published:
        cur = pd.Series(published[0], dtype=float).sort_values(ascending=False)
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
    team_now = standings(df, season, "team", table, model.id)
    if published and published[1]:
        # official team totals, under the names the results use for those teams
        mine = {_team_key(t): t for t in set(teams) | set(team_now.index)}
        team_now = pd.Series({mine.get(_team_key(t), t): p for t, p in published[1].items()}, dtype=float)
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
    estimated = float(df.loc[df["season"] == season, "points"].sum()) == 0.0 and not published
    # Positions that can no longer change, worked out from the points alone. Only on
    # published points (estimated ones miss bonuses) and while races remain.
    if remaining and not estimated:
        gain = max_gain(model.id, remaining, table)
        locked = secured_positions(dict(cur), gain)
        for r in drv:
            r["secured_position"] = locked.get(r["id"])
        tlocked = secured_positions(dict(team_now), max_gain(model.id, remaining, table, cars=2))
        for r in tm:
            r["secured_position"] = tlocked.get(r["team"])
    return {"season": season, "remaining": remaining, "sims": sims, "drivers": drv, "teams": tm,
            "points_note": "estimated from finishing positions (bonus points not included)" if estimated else None}


# Extra points a race can carry beyond the finishing order (pole, fastest lap, laps led),
# counted generously so a position is never called secured when it isn't.
BONUS = {"indycar": 4, "formula-e": 4, "super-formula": 3, "btcc": 3, "dtm": 3, "f2": 3, "f3": 3,
         "f1-academy": 3, "f4-spain": 3, "eurocup-3": 3, "supercars": 0, "nascar-cup": 15,
         "nascar-oreilly": 15, "nascar-truck": 15}


def max_gain(series: str, remaining: list[str], table: dict, cars: int = 1) -> float:
    """Most points one driver (cars=1) or one team (cars=2) can still add."""
    total = 0.0
    for typ in remaining:
        scale = sorted(table.get(typ, table["race"]), reverse=True)
        total += sum(scale[:cars]) + BONUS.get(series, 0) * cars
    return total


def secured_positions(points: dict, gain: float) -> dict:
    """id -> final position, for those whose place can't change whatever happens: nobody
    below can reach them and they can't reach anyone above. Ties go to countback, so a
    position needs a strict margin."""
    order = sorted(points.items(), key=lambda kv: -kv[1])
    out = {}
    for k, (who, pts) in enumerate(order):
        safe_above = k == 0 or pts + gain < order[k - 1][1]
        safe_below = k == len(order) - 1 or order[k + 1][1] + gain < pts
        if safe_above and safe_below:
            out[who] = k + 1
    return out


# --- standings for every series --------------------------------------------------

def _num(n) -> str:
    """Car number, or '' where the source only had a name in its place."""
    n = str(n or "")
    return n if re.fullmatch(r"\d{1,3}[A-Za-z]?", n) else ""


def _class_key(c: str) -> tuple:
    return (CLASS_ORDER.index(c) if c in CLASS_ORDER else len(CLASS_ORDER), c)


def season_points(df: pd.DataFrame, series: str, season: int) -> tuple[pd.DataFrame, bool]:
    """This season's rows with points: published where the source has them, otherwise
    from finishing positions. Returns (rows, estimated)."""
    cur = df[df["season"] == season].copy()
    published = float(cur["points"].fillna(0).sum()) > 0
    if not published:
        table = POINTS.get(series, {"race": FIA})
        cur["points"] = points_from_positions(cur, table, series) if len(cur) else 0.0
    cur["points"] = cur["points"].fillna(0.0).astype(float)
    return cur, not published


def shared_rows(cur: pd.DataFrame) -> bool:
    """True when the source lists each driver of a car on its own row (Wikipedia
    standings tables for endurance series): several rows share one finishing place."""
    c = cur.dropna(subset=["position"])
    return bool(len(c)) and c.duplicated(["race_key", "car_class", "position"]).any()


def _slug(text: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9]+", "-", t).strip("-").lower()


def _person(pid: str) -> tuple[str, str]:
    """(surname, first initial) of an id like 'benjamin-barker': sources disagree on
    'Ben' / 'Benjamin' or 'A. J.' / 'AJ' far more often than on the surname."""
    parts = [p for p in str(pid).split("-") if p]
    while len(parts) > 1 and parts[-1] in ("jr", "sr", "ii", "iii", "iv"):
        parts.pop()
    return (parts[-1], parts[0][:1]) if parts else ("", "")


class _Who:
    """Finds the driver of the results that a name in an official table refers to.
    Feeds key drivers by their own ids (MotoGP's UUIDs, NASCAR's numbers), so the match
    is by name: the whole name first, then surname and initial where that is unambiguous."""

    def __init__(self, cur: pd.DataFrame):
        self.full: dict[str, str] = {}
        people: dict[tuple, set] = {}
        for ids, names in zip(cur["drivers"], cur["driver_names"]):
            for i, did in enumerate(ids):
                name = _slug(names[i]) if i < len(names) and names[i] else str(did)
                self.full[name] = did
                self.full.setdefault(str(did), did)
                people.setdefault(_person(name), set()).add(did)
        self.person = {k: next(iter(v)) for k, v in people.items() if len(v) == 1}
        self.ids = set(self.full.values())

    def find(self, official_id: str) -> str | None:
        return self.full.get(official_id) or self.person.get(_person(official_id))


def official_classes(official: dict | None, cur: pd.DataFrame) -> dict[str, dict]:
    """Official tables matched to this season's classes: {class in the results: table}.

    Class names differ between sources ('GTP' / 'Grand Touring Prototype'), so tables are
    matched by who is in them. A table that is behind the results is left out (a feed
    publishes Sunday's race before the article is brought up to date): then the points
    worked out from the results are the newer ones."""
    if not official or not official.get("classes") or not len(cur):
        return {}
    out = {}
    last_race = str(cur["date"].max() or "")[:10]
    for cls, rows in cur.groupby(cur["car_class"].fillna("").astype(str), sort=False):
        who = _Who(rows)
        best, shared = None, 0
        for c in official["classes"]:
            n = len({who.find(d["id"]) for r in c.get("drivers", []) for d in r.get("drivers", [])} - {None})
            if n > shared:
                best, shared = c, n
        if best is None:
            continue
        listed = sum(len(r.get("drivers", [])) for r in best["drivers"])
        if shared < 3 or shared < 0.5 * min(len(who.ids), listed):
            continue
        upto = best.get("last_round_date")
        if not official.get("same_source_as_results") and upto and last_race:
            import datetime as dt
            try:
                behind = (dt.date.fromisoformat(last_race) - dt.date.fromisoformat(upto)).days
            except ValueError:
                behind = 0
            if behind > 3:
                continue
        out[cls] = best
    return out


def official_points(official: dict | None, df: pd.DataFrame, season: int) -> tuple[dict, dict] | None:
    """({driver id in the results: official points}, {team: official points}) for a
    single-class series, or None when there is no usable official table."""
    cur = df[df["season"] == season]
    tables = official_classes(official, cur)
    if len(tables) != 1:
        return None
    (table,) = tables.values()
    who = _Who(cur)
    drivers = {}
    for r in table["drivers"]:
        for d in r["drivers"]:
            drivers[who.find(d["id"]) or d["id"]] = float(r["points"])
    teams = {t["team"]: float(t["points"]) for t in table.get("teams") or []}
    return drivers, teams


def _team_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def table_standings(df: pd.DataFrame, series: str, season: int, official: dict | None = None) -> dict:
    """Standings for every class. Where the dataset carries the official tables, points,
    order, numbers and teams come from them (so bonus points, dropped scores, penalties
    and playoff resets are all in); wins, podiums and starts are counted from the results."""
    out = _computed_standings(df, series, season)
    cur = df[df["season"] == season]
    tables = official_classes(official, cur)
    used = 0
    for block in out["classes"]:
        table = tables.get(block["class"] or "")
        if not table:
            continue
        used += 1
        mine = {d["id"]: d for d in block["drivers"]}
        who = _Who(cur[cur["car_class"].fillna("").astype(str) == (block["class"] or "")])
        drivers, seen = [], set()
        for r in table["drivers"]:                  # the table's own order: tie-breaks already applied
            for d in r["drivers"]:
                have = mine.get(who.find(d["id"]) or "") or {}
                did = have.get("id", d["id"])
                if did in seen:
                    continue
                seen.add(did)
                drivers.append({"id": did, "name": have.get("name") or d["name"],
                                "number": _num(r.get("number")) or have.get("number", ""),
                                "team": r.get("team") or have.get("team", ""),
                                "points": round(float(r["points"]), 1), "wins": have.get("wins", 0),
                                "podiums": have.get("podiums", 0), "starts": have.get("starts", 0)})
        block["drivers"] = drivers
        wins = {_team_key(t["team"]): t["wins"] for t in block["teams"]}
        if table.get("teams"):
            block["teams"] = [{"team": t["team"], "points": round(float(t["points"]), 1),
                               "wins": wins.get(_team_key(t["team"]), 0)} for t in table["teams"]]
        elif out["teams_label"] == "Cars":
            # A car's points are its crew's: the driver who did every race carries them all.
            cars: dict[str, dict] = {}
            car_wins = {t["team"].split(" ")[0]: t["wins"] for t in block["teams"]}
            for d in drivers:
                if not d["number"]:
                    continue
                c = cars.setdefault(d["number"], {"team": f"#{d['number']} {d['team']}".strip(), "points": 0.0,
                                                  "wins": car_wins.get(f"#{d['number']}", 0)})
                c["points"] = max(c["points"], d["points"])
            if cars:
                block["teams"] = sorted(cars.values(), key=lambda t: (-t["points"], -t["wins"], t["team"]))
    if used:
        out["official"] = True
        out["source_url"] = official.get("source_url")
        if used == len(out["classes"]):
            out["points_note"] = None
            # Notes about what the worked-out points leave out no longer apply.
            out["note"] = None
    return out


def _computed_standings(df: pd.DataFrame, series: str, season: int) -> dict:
    cur, estimated = season_points(df, series, season)
    classes = sorted({str(c or "") for c in cur["car_class"].fillna("")}, key=_class_key)
    multiclass = len(classes) > 1
    out = []
    for cls in classes:
        rows = cur[cur["car_class"].fillna("").astype(str) == cls]
        # drivers: every crew member scores the car's points
        per = []
        for _, r in rows.iterrows():
            names = list(r["driver_names"]) if len(r["driver_names"]) else []
            for i, d in enumerate(r["drivers"]):
                per.append({"id": d, "name": names[i] if i < len(names) else f"#{r['number']}",
                            "number": str(r["number"]), "team": r["team"] or "", "points": r["points"],
                            "win": r["position"] == 1, "podium": pd.notna(r["position"]) and r["position"] <= 3,
                            "date": r["date"], "race": r["race_key"]})
        p = pd.DataFrame(per)
        drivers = []
        if len(p):
            p = p.drop_duplicates(["id", "race"])
            for did, g in p.sort_values("date").groupby("id", sort=False):
                last = g.iloc[-1]
                drivers.append({"id": did, "name": last["name"],
                                "number": _num(last["number"]),
                                "team": last["team"], "points": round(float(g["points"].sum()), 1),
                                "wins": int(g["win"].sum()), "podiums": int(g["podium"].sum()),
                                "starts": int(len(g))})
            drivers.sort(key=lambda d: (-d["points"], -d["wins"], d["name"]))
        # teams (single class) or cars (multi-class): one entry per finishing place
        car = rows.dropna(subset=["position"]).sort_values(["race_key", "position"])
        car = car[car["team"].fillna("") != ""] if multiclass else car
        car = car.drop_duplicates(["race_key", "car_class", "position"])
        if multiclass:
            car = car.assign(key=car["number"].astype(str),
                             label=("#" + car["number"].astype(str) + " " + car["team"].fillna("")).str.strip())
        else:
            car = car[car["team"].fillna("") != ""]
            car = car.assign(key=car["team"].str.lower().str.strip(), label=car["team"])
        teams = [{"team": g["label"].iloc[-1], "points": round(float(g["points"].sum()), 1),
                  "wins": int((g["position"] == 1).sum())}
                 for _, g in car.groupby("key", sort=False)]
        teams.sort(key=lambda t: (-t["points"], -t["wins"], t["team"]))
        out.append({"class": cls or None, "drivers": drivers, "teams": teams})
    return {"season": season, "classes": out, "teams_label": "Cars" if multiclass else "Teams",
            "races_run": int(cur["race_key"].nunique()),
            "after_round": int(cur["round"].max()) if len(cur) and pd.notna(cur["round"].max()) else None,
            "last_race": str(cur["date"].max())[:10] if len(cur) else None,
            "points_note": ("Estimated from finishing positions with the series' standard points; bonus "
                            "points and penalties aren't included." if estimated else None),
            "note": SERIES_NOTES.get(series)}


def season_status(df: pd.DataFrame, upcoming: list[dict], today=None, schedule: dict | None = None) -> dict:
    """'final' once the season has plainly ended, else 'in_progress', with the number of
    races presumed left when the series publishes no schedule (last season's count).
    schedule: {'known': bool, 'season': int} from the dataset's upcoming.json."""
    import datetime as dt
    today = today or dt.date.today()
    season = int(df["season"].max())
    schedule = schedule or {}
    if schedule.get("known"):
        # A real schedule: nothing left this season, or the list is already next season's.
        up_season = schedule.get("season")
        if not upcoming or (up_season is not None and int(up_season) > season):
            return {"status": "final", "season": season, "estimated_left": None}
        return {"status": "in_progress", "season": season, "estimated_left": None}
    cur_n = int(df.loc[df["season"] == season, "race_key"].nunique())
    prev = df[df["season"] == season - 1]
    prev_n = int(prev["race_key"].nunique())
    last = str(df.loc[df["season"] == season, "date"].max() or "")[:10]
    idle = (today - dt.date.fromisoformat(last)).days if last else 0
    if upcoming:
        return {"status": "in_progress", "season": season, "estimated_left": None}
    if idle > 42 or (prev_n and cur_n >= prev_n and idle > 7):
        return {"status": "final", "season": season, "estimated_left": None}
    left = max(prev_n - cur_n, 0)
    # session types of last season's closing races stand in for this season's remaining ones
    types = []
    if left:
        keys = prev.drop_duplicates("race_key").sort_values("date")
        types = list(keys["session_type"].iloc[-left:])
    return {"status": "in_progress", "season": season, "estimated_left": types}
