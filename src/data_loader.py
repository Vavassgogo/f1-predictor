"""
Data ingestion.

Primary source: the Jolpica-F1 API (the maintained successor to Ergast,
which shut down at the end of 2024), accessed through FastF1's `ergast`
interface. FastF1 transparently handles caching and rate limiting.

The loader normalises everything into a single long-format results table:

    season | round | circuit_id | driver | position | mechanical_dnf

If FastF1 is unavailable or the network is unreachable, the loader falls back
to a bundled, clearly-labelled illustrative sample so the application still
launches and demonstrates the full pipeline offline.

No API key is required for Jolpica-F1.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass

import pandas as pd

from . import config

# Ergast/Jolpica race-status strings attributable to the car rather than the
# driver or external factors. Used to separate mechanical reliability from
# racing incidents.
MECHANICAL_STATUS = {
    "Engine", "Gearbox", "Transmission", "Clutch", "Hydraulics", "Electrical",
    "Electronics", "Power Unit", "Power loss", "Turbo", "Fuel system", "Fuel",
    "Battery", "ERS", "MGU-K", "MGU-H", "Cooling", "Water leak", "Oil leak",
    "Oil pressure", "Overheating", "Brakes", "Suspension", "Driveshaft",
    "Wheel", "Exhaust", "Throttle", "Vibrations", "Mechanical", "Radiator",
    "Differential", "Spark plugs", "Fuel pressure", "Fuel pump",
}
FINISHED_PREFIXES = ("Finished", "+")  # "+1 Lap", "+2 Laps", etc.

# Fallback car numbers, used only when the data source doesn't carry a number
# (e.g. the offline sample). Live results provide the authoritative number, which
# always takes precedence. Keyed by Ergast/Jolpica driverId.
DRIVER_NUMBERS = {
    "verstappen": 1, "norris": 4, "piastri": 81, "russell": 63, "leclerc": 16,
    "hamilton": 44, "antonelli": 12, "alonso": 14, "sainz": 55, "gasly": 10,
    "ocon": 31, "albon": 23, "stroll": 18, "hulkenberg": 27, "lawson": 30,
    "tsunoda": 22, "bortoleto": 5, "hadjar": 6, "bearman": 87, "colapinto": 43,
    "bottas": 77, "perez": 11, "lindblad": 8, "doohan": 7,
}


@dataclass
class RaceTarget:
    season: int
    round: int
    name: str
    circuit_id: str
    date: str
    drivers: list[str]
    races_completed_this_season: int
    offline: bool = False
    # Human-readable maps keyed by the driver identifier used throughout the
    # pipeline. Populated for both live and offline data so the UI never has to
    # show bare codes.
    driver_names: dict = None        # driver_id -> "Given Family"
    constructors: dict = None        # driver_id -> "Team name"
    grid: dict = None                # driver_id -> starting grid slot (if known)
    numbers: dict = None             # driver_id -> car number (if known)

    def __post_init__(self):
        if self.driver_names is None:
            self.driver_names = {}
        if self.constructors is None:
            self.constructors = {}
        if self.grid is None:
            self.grid = {}
        if self.numbers is None:
            self.numbers = {}

    def name_of(self, driver_id: str) -> str:
        return self.driver_names.get(driver_id, driver_id)

    def team_of(self, driver_id: str) -> str:
        return self.constructors.get(driver_id, "")

    def number_of(self, driver_id: str):
        n = self.numbers.get(driver_id)
        if n:
            return int(n)
        return DRIVER_NUMBERS.get(driver_id, "—")


def _is_mechanical(status: str) -> bool:
    return str(status) in MECHANICAL_STATUS


def _is_dnf(status) -> bool:
    """True if the status string says the driver did not take the chequered flag.

    Classified finishers read 'Finished' or a lapped classification (any status
    containing 'lap', e.g. '+1 Lap', '2 Laps', 'Lapped'); every other status is a
    retirement. A missing status is treated as a finish so it is never
    over-counted. Note this returns True for a *classified* retirement too -- a car
    that kept a finishing position but stopped before the end -- which is correct:
    it did not finish."""
    if status is None:
        return False
    s = str(status).strip().lower()
    if not s or s in ("nan", "none", "na", "<na>"):
        return False
    if s == "finished" or "lap" in s:
        return False
    return True


def _did_not_finish(status, postext) -> bool:
    """Combined DNF / not-classified decision.

    positionText is checked first for a non-classified or retirement code
    ('N' not classified, 'R' retired, 'D' disqualified, 'E' excluded, 'W' withdrawn,
    'F' failed to qualify). These are authoritative: a car many laps down that did
    not complete 90% of the race distance is marked 'N' even though its status reads
    a lap count (e.g. '+11 Laps'), and must not be counted as a finisher. Only when
    positionText is a classified (numeric) position or missing does the status string
    decide: 'Finished' or a lapped classification is a finish; any other status is a
    retirement (this still catches a classified retirement that kept a numeric
    position). With neither signal, treat as a finisher so DNFs are never
    over-counted."""
    pt = "" if postext is None else str(postext).strip()
    if pt and pt.lower() not in ("nan", "none", "na", "<na>"):
        if not pt.isdigit():
            return True
    if status is not None:
        s = str(status).strip()
        if s and s.lower() not in ("nan", "none", "na", "<na>"):
            return _is_dnf(status)
    return False


def _ergast():
    import tempfile
    from pathlib import Path

    import fastf1
    from fastf1.ergast import Ergast
    # FastF1 refuses to enable caching on a non-existent directory, so the
    # directory MUST exist before enable_cache(). On read-only or ephemeral
    # hosts (e.g. Streamlit Community Cloud) the repo dir may not be writable,
    # so fall back to a guaranteed-writable temp directory.
    for cache_dir in (config.CACHE_DIR,
                      Path(tempfile.gettempdir()) / "f1_predictor_cache"):
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fastf1.Cache.enable_cache(str(cache_dir))
            break
        except Exception:
            continue
    return Ergast(result_type="pandas", auto_cast=True)


def fetch_qualifying_grid(season: int, rnd: int) -> dict:
    """
    Best-effort starting grid from a session that has already qualified but not
    yet raced. Returns {driver_id: grid_slot}, or {} if unavailable.

    Used for an upcoming race once qualifying has run; the race rows do not exist
    yet, so the grid cannot come from results. Any failure (no session, offline,
    rate limit) returns an empty dict and the model falls back to quali pace.
    """
    try:
        ergast = _ergast()
        q = ergast.get_qualifying_results(season=season, round=rnd)
        content = q.content[0] if getattr(q, "content", None) else None
        if content is None or content.empty:
            return {}
        cols = set(content.columns)
        dcol = _detect(cols, ["driverId", "driverCode", "code", "familyName"])
        pcol = _detect(cols, ["position", "positionText"])
        if dcol is None or pcol is None:
            return {}
        out: dict = {}
        for d, p in zip(content[dcol].astype(str),
                        pd.to_numeric(content[pcol], errors="coerce")):
            if pd.notna(p) and int(p) > 0:
                out[d] = int(p)
        return out
    except Exception:
        return {}


def _detect(colnames, candidates):
    # Exact match first, then a case-insensitive fallback, so a schema that uses
    # e.g. "GridPosition" instead of "grid" is still picked up.
    lower = {str(c).lower(): c for c in colnames}
    for c in candidates:
        if c in colnames:
            return c
        hit = lower.get(str(c).lower())
        if hit is not None:
            return hit
    return None


def _normalise_results(df: pd.DataFrame, season: int, rnd: int, circuit_id: str) -> pd.DataFrame:
    cols = set(df.columns)
    driver_col = _detect(cols, ["driverId", "driverCode", "code", "familyName"])
    pos_col = _detect(cols, ["position", "positionText"])
    postext_col = _detect(cols, ["positionText"])
    status_col = _detect(cols, ["status"])
    grid_col = _detect(cols, ["grid", "GridPosition", "gridPosition",
                              "grid_position", "starting_grid", "StartingGrid"])
    wet_col = _detect(cols, ["wet", "rainfall", "is_wet"])
    given_col = _detect(cols, ["givenName"])
    family_col = _detect(cols, ["familyName"])
    code_col = _detect(cols, ["driverCode", "code"])
    cons_col = _detect(cols, ["constructorName", "constructorId"])
    num_col = _detect(cols, ["number", "permanentNumber", "driverNumber",
                             "DriverNumber", "car_number", "carNumber"])
    laps_col = _detect(cols, ["laps", "Laps", "laps_completed", "lapsCompleted"])
    if driver_col is None or pos_col is None:
        raise ValueError("unexpected results schema from data source")

    out = pd.DataFrame()
    out["driver"] = df[driver_col].astype(str)

    # Readable full name: "Given Family", falling back to code or id.
    if given_col and family_col:
        out["driver_name"] = (df[given_col].astype(str).str.strip() + " "
                              + df[family_col].astype(str).str.strip()).str.strip()
    elif family_col:
        out["driver_name"] = df[family_col].astype(str)
    elif code_col:
        out["driver_name"] = df[code_col].astype(str)
    else:
        out["driver_name"] = out["driver"]

    out["constructor"] = df[cons_col].astype(str) if cons_col else ""
    if num_col is not None:
        out["number"] = (pd.to_numeric(df[num_col], errors="coerce")
                         .fillna(0).astype(int))
    else:
        out["number"] = 0

    out["position"] = pd.to_numeric(df[pos_col], errors="coerce")
    # Retirements without a numeric classified position sink to the back.
    out["position"] = out["position"].fillna(out["position"].max(skipna=True))
    if grid_col is not None:
        out["grid"] = (pd.to_numeric(df[grid_col], errors="coerce")
                       .fillna(0).astype(int))
    else:
        out["grid"] = 0
    if wet_col is not None:
        out["wet"] = (pd.to_numeric(df[wet_col], errors="coerce")
                      .fillna(0).astype(int).clip(0, 1))
    else:
        out["wet"] = 0
    # DNF detection. Status is authoritative (it separates a lapped finisher from
    # a retirement, including a late classified retirement); positionText is the
    # fallback when status is missing.
    if status_col or postext_col is not None:
        st_ser = (df[status_col] if status_col
                  else pd.Series(index=df.index, dtype=object))
        pt_ser = (df[postext_col] if postext_col is not None
                  else pd.Series(index=df.index, dtype=object))
        dnf_ser = pd.Series(
            [_did_not_finish(a, b) for a, b in zip(st_ser, pt_ser)], index=df.index)
        # FIA 90%-distance rule: a car that completes under 90% of the winner's lap
        # count is not classified (a DNF), even if its status shows a lap count. This
        # is the authoritative backstop when the data source still lists such a car
        # with a numeric position (e.g. a runner many laps down).
        if laps_col is not None:
            laps = pd.to_numeric(df[laps_col], errors="coerce")
            if laps.notna().any():
                max_laps = float(laps.max(skipna=True))
                if max_laps > 0:
                    not_classified = (laps < 0.9 * max_laps).fillna(False)
                    dnf_ser = dnf_ser | not_classified
        out["dnf"] = dnf_ser.astype(int)
        if status_col:
            out["mechanical_dnf"] = (st_ser.apply(_is_mechanical) & dnf_ser).astype(int)
        else:
            out["mechanical_dnf"] = 0
    else:
        out["dnf"] = 0
        out["mechanical_dnf"] = 0
    out["season"] = season
    out["round"] = rnd
    out["circuit_id"] = circuit_id
    return out[["season", "round", "circuit_id", "driver", "driver_name",
                "constructor", "position", "mechanical_dnf", "dnf", "grid", "wet",
                "number"]]


def _results_with_retry(ergast, season: int, rnd: int, retries: int = 4):
    """Fetch one race's results, retrying with backoff on transient failures
    (e.g. Jolpica rate limiting), which otherwise silently drop the round."""
    for attempt in range(retries):
        try:
            resp = ergast.get_race_results(season=season, round=rnd)
            return resp.content[0] if resp.content else None
        except Exception:
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))  # 0.8s, 1.6s, 2.4s backoff
    return None


def load_results(seasons: list[int]) -> pd.DataFrame:
    """Pull race results for the given seasons from Jolpica-F1 via FastF1.

    Seasons are fetched newest-first so that, if the data source rate-limits the
    large cold-start request, it is the OLDER seasons that get dropped rather
    than the current one (whose grid and form drive the prediction).
    """
    ergast = _ergast()
    frames = []
    for season in sorted(seasons, reverse=True):
        try:
            schedule = ergast.get_race_schedule(season)
        except Exception:
            continue
        for _, row in schedule.iterrows():
            rnd = int(row["round"])
            circuit_id = str(row.get("circuitId", f"r{rnd}"))
            content = _results_with_retry(ergast, season, rnd)
            if content is None or len(content) == 0:
                continue
            frames.append(_normalise_results(content, season, rnd, circuit_id))
            time.sleep(0.15)  # stay under Jolpica's burst rate limit
    if not frames:
        raise RuntimeError("no results returned from data source")
    return pd.concat(frames, ignore_index=True)


def next_race_target(current_season: int) -> RaceTarget:
    """
    Identify the next unraced event of the current season. If the season is
    complete (or the schedule is unavailable), fall back to the most recent
    event so the app still has a concrete target to predict.
    """
    ergast = _ergast()
    schedule = ergast.get_race_schedule(current_season)
    today = dt.date.today()
    schedule = schedule.sort_values("round")

    def _date(row):
        d = row.get("raceDate", row.get("date"))
        return pd.to_datetime(d).date() if pd.notna(d) else None

    upcoming = None
    completed = 0
    for _, row in schedule.iterrows():
        d = _date(row)
        if d is not None and d >= today and upcoming is None:
            upcoming = row
        if d is not None and d < today:
            completed += 1
    target_row = upcoming if upcoming is not None else schedule.iloc[-1]

    rnd = int(target_row["round"])
    circuit_id = str(target_row.get("circuitId", f"r{rnd}"))
    name = str(target_row.get("raceName", f"Round {rnd}"))
    rdate = str(target_row.get("raceDate", target_row.get("date", "")))

    # Entry list = classification of the most recently completed race.
    drivers, names, teams = _current_field(ergast, current_season, rnd)

    return RaceTarget(
        season=current_season, round=rnd, name=name, circuit_id=circuit_id,
        date=rdate, drivers=drivers, races_completed_this_season=completed,
        driver_names=names, constructors=teams,
    )


def _field_maps(content) -> tuple[list[str], dict, dict]:
    """From a results dataframe, return (driver_ids, name_map, team_map)."""
    cols = set(content.columns)
    idc = _detect(cols, ["driverId", "driverCode", "code", "familyName"])
    given = _detect(cols, ["givenName"])
    family = _detect(cols, ["familyName"])
    code = _detect(cols, ["driverCode", "code"])
    cons = _detect(cols, ["constructorName", "constructorId"])
    ids = content[idc].astype(str).tolist()
    names, teams = {}, {}
    for _, row in content.iterrows():
        did = str(row[idc])
        if given and family:
            names[did] = f"{row[given]} {row[family]}".strip()
        elif family:
            names[did] = str(row[family])
        elif code:
            names[did] = str(row[code])
        else:
            names[did] = did
        teams[did] = str(row[cons]) if cons else ""
    return ids, names, teams


def _current_field(ergast, season: int, target_round: int) -> tuple[list[str], dict, dict]:
    for rnd in range(target_round - 1, 0, -1):
        try:
            resp = ergast.get_race_results(season=season, round=rnd)
            content = resp.content[0] if resp.content else None
        except Exception:
            content = None
        if content is not None and len(content):
            return _field_maps(content)
    # Season just started: use last race of previous season.
    try:
        resp = ergast.get_race_results(season=season - 1, round=1)
    except Exception:
        return [], {}, {}
    content = resp.content[0] if resp.content else None
    if content is None:
        return [], {}, {}
    return _field_maps(content)


# ---------------------------------------------------------------------------
# Offline fallback
# ---------------------------------------------------------------------------

def load_sample() -> tuple[pd.DataFrame, RaceTarget]:
    """Load the bundled illustrative dataset (no network required)."""
    df = pd.read_csv(config.SAMPLE_DATA)
    # Back-compat: synthesise readable labels if an older sample lacks them.
    if "driver_name" not in df.columns:
        df["driver_name"] = df["driver"]
    if "constructor" not in df.columns:
        df["constructor"] = ""
    last_season = int(df["season"].max())
    season_df = df[df["season"] == last_season]
    last_round = int(season_df["round"].max())
    field_df = season_df[season_df["round"] == last_round]
    field = field_df["driver"].tolist()
    names = dict(zip(field_df["driver"], field_df["driver_name"]))
    teams = dict(zip(field_df["driver"], field_df["constructor"]))
    target = RaceTarget(
        season=last_season,
        round=last_round + 1,
        name="Illustrative Next Round (sample data)",
        circuit_id=field_df["circuit_id"].iloc[0],
        date="",
        drivers=field,
        races_completed_this_season=last_round,
        offline=True,
        driver_names=names,
        constructors=teams,
    )
    return df, target


def load_all(current_season: int, seasons_back: int):
    """
    Top-level entry point. Returns (results, target, offline_flag, reason).

    Attempts the live source; on any failure, returns the bundled sample and a
    human-readable `reason` string explaining why live data was unavailable
    (empty string when live data loaded successfully).
    """
    try:
        seasons = list(range(current_season - seasons_back + 1, current_season + 1))
        results = load_results(seasons)
        target = next_race_target(current_season)
        if not target.drivers:
            raise RuntimeError("the data source returned an empty entry list")
        return results, target, False, ""
    except Exception as e:  # noqa: BLE001
        df, target = load_sample()
        reason = f"{type(e).__name__}: {e}"
        return df, target, True, reason


# ---------------------------------------------------------------------------
# Race selection (choose any race, not only the next one)
# ---------------------------------------------------------------------------

def sprint_rounds(season: int) -> set[int]:
    """Rounds in `season` that include a sprint race.

    Best-effort and resilient: first the FastF1 event schedule's format flag
    (which also covers upcoming rounds whose sprint hasn't run yet), then the
    Ergast/Jolpica sprint-results listing (completed sprints only). Returns an
    empty set if neither source is reachable, in which case the sprint view is
    simply hidden rather than shown incorrectly."""
    rounds: set[int] = set()
    try:
        import fastf1
        sched = fastf1.get_event_schedule(season, include_testing=False)
        if "EventFormat" in sched.columns and "RoundNumber" in sched.columns:
            for _, r in sched.iterrows():
                if "sprint" in str(r["EventFormat"]).lower() and int(r["RoundNumber"]) > 0:
                    rounds.add(int(r["RoundNumber"]))
    except Exception:
        pass
    if not rounds:
        try:
            resp = _ergast().get_sprint_results(season=season)
            desc = getattr(resp, "description", None)
            if desc is not None and "round" in desc.columns:
                rounds.update(int(x) for x in desc["round"].tolist())
        except Exception:
            pass
    return rounds


def get_schedule(season: int) -> list[dict]:
    """
    Return the full calendar for a season as a list of
    {round, name, circuit_id, date, completed} dicts (live source).
    Raises on failure so the caller can fall back to the offline schedule.
    """
    ergast = _ergast()
    schedule = ergast.get_race_schedule(season).sort_values("round")
    sprints = sprint_rounds(season)
    today = dt.date.today()
    out = []
    for _, row in schedule.iterrows():
        d = row.get("raceDate", row.get("date"))
        ddate = pd.to_datetime(d).date() if pd.notna(d) else None
        out.append({
            "round": int(row["round"]),
            "name": str(row.get("raceName", f"Round {int(row['round'])}")),
            "circuit_id": str(row.get("circuitId", f"r{int(row['round'])}")),
            "date": str(row.get("raceDate", row.get("date", ""))),
            "completed": bool(ddate is not None and ddate < today),
            "has_sprint": int(row["round"]) in sprints,
        })
    return out


def schedule_from_results(results: pd.DataFrame, season: int) -> list[dict]:
    """
    Build a race list from already-loaded results (offline or as a fallback).
    Every round present is 'completed'; one extra 'next round' entry is appended.
    """
    sdf = results[results["season"] == season].sort_values("round")
    out = []
    for rnd in sdf["round"].unique():
        rrows = sdf[sdf["round"] == rnd]
        out.append({
            "round": int(rnd),
            "name": f"Round {int(rnd)}",
            "circuit_id": str(rrows["circuit_id"].iloc[0]),
            "date": "",
            "completed": True,
            "has_sprint": False,
        })
    if out:
        nxt = out[-1]["round"] + 1
        out.append({"round": nxt, "name": f"Round {nxt} (next)",
                    "circuit_id": out[-1]["circuit_id"], "date": "", "completed": False,
                    "has_sprint": False})
    return out


def _name_team_maps(results: pd.DataFrame) -> tuple[dict, dict]:
    """Latest known display name and constructor for each driver in `results`."""
    df = results.sort_values(["season", "round"])
    names, teams = {}, {}
    has_name = "driver_name" in df.columns
    has_team = "constructor" in df.columns
    for d, sub in df.groupby("driver"):
        last = sub.iloc[-1]
        names[str(d)] = str(last["driver_name"]) if has_name else str(d)
        teams[str(d)] = str(last["constructor"]) if has_team else ""
    return names, teams


def filter_history(results: pd.DataFrame, season: int, rnd: int) -> pd.DataFrame:
    """Rows strictly before (season, rnd), so the target race never leaks in."""
    return results[(results["season"] < season) |
                   ((results["season"] == season) & (results["round"] < rnd))].copy()


def target_for_round(results: pd.DataFrame, season: int, rnd: int,
                     name: str | None = None, circuit_id: str | None = None,
                     date: str = "", offline: bool = False) -> RaceTarget:
    """
    Build a RaceTarget for an arbitrary (season, round) using only history.

    The entry list is taken from the most recent completed race before the
    target, so the prediction uses the grid as it stood going into that race.
    """
    history = filter_history(results, season, rnd)
    names, teams = _name_team_maps(results)
    same = results[(results["season"] == season) & (results["round"] == rnd)]

    # Identity: prefer the name and team as they were IN the target race's own
    # rows, falling back to the latest-known for anything missing. Without this,
    # a driver who changed teams is labelled with their most recent team (so a
    # past race can show three cars for one team), and a driver new to the data
    # can show up as a bare id.
    if not same.empty:
        has_n = "driver_name" in same.columns
        has_t = "constructor" in same.columns
        for _, r in same.iterrows():
            d = str(r["driver"])
            if has_n:
                nm = str(r["driver_name"]).strip()
                if nm and nm.lower() != "nan":
                    names[d] = nm
            if has_t:
                tm = str(r["constructor"]).strip()
                if tm and tm.lower() != "nan":
                    teams[d] = tm

    # Field: prefer the drivers who actually took part in THIS race (the target
    # round's own rows). That is the correct entry list -- it includes this
    # season's rookies and excludes drivers who have left -- and it is the only
    # thing that gets round 1 right, where the previous race is last season's
    # finale with a different line-up. The participant list is a pre-race fact, so
    # using it does not leak the result. For an upcoming race whose rows do not
    # exist yet, fall back to the most recent race before the target.
    if not same.empty:
        field = same["driver"].astype(str).tolist()
    elif not history.empty:
        last_season = int(history["season"].max())
        last_rounds = history[history["season"] == last_season]
        last_round = int(last_rounds["round"].max())
        field = last_rounds[last_rounds["round"] == last_round]["driver"].astype(str).tolist()
    else:
        field = []

    # Circuit: prefer an explicit value, else the round's own circuit if present.
    if circuit_id is None:
        circuit_id = str(same["circuit_id"].iloc[0]) if not same.empty else (
            str(history["circuit_id"].iloc[-1]) if not history.empty else f"r{rnd}")

    completed_before = int(
        results[(results["season"] == season) & (results["round"] < rnd)]["round"].nunique())

    # Starting grid for the target race, if those rows exist (a completed race, or
    # one whose qualifying has already been recorded). Grid is a pre-race input set
    # by qualifying, so using it does not leak the result we are predicting.
    grid_map: dict = {}
    if not same.empty and "grid" in same.columns:
        for d, g in zip(same["driver"].astype(str), same["grid"]):
            try:
                gi = int(g)
            except (TypeError, ValueError):
                continue
            if gi > 0:
                grid_map[d] = gi

    # Car numbers from the target race's own rows, when present.
    number_map: dict = {}
    if not same.empty and "number" in same.columns:
        for d, n in zip(same["driver"].astype(str), same["number"]):
            try:
                ni = int(n)
            except (TypeError, ValueError):
                continue
            if ni > 0:
                number_map[d] = ni

    return RaceTarget(
        season=season, round=rnd,
        name=name or f"Round {rnd}",
        circuit_id=circuit_id, date=date, drivers=field,
        races_completed_this_season=completed_before, offline=offline,
        driver_names={d: names.get(d, d) for d in field},
        constructors={d: teams.get(d, "") for d in field},
        grid=grid_map, numbers=number_map,
    )
