"""Load a series from the motorsport-data dataset into one long results table.

Source is either the published site (https://vavassgogo.github.io/motorsport-data)
or a local directory built with `python -m msdata.build`.

One row per entry per race session:
    season, round, date, event_id, circuit_id, session, session_type, car_class,
    entry, drivers (tuple of competitor ids), team, constructor,
    position (within class; NaN if not classified), field (classified + DNFs in class),
    status, dnf, dnf_mech, dnf_acc, grid, laps
`entry` is the car/bike number plus the season, so a car number reused by another
team next year is a different entry.
"""
from __future__ import annotations

import re
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SOURCE = "https://vavassgogo.github.io/motorsport-data"

RACE_TYPES = ("race", "sprint")


class Dataset:
    def __init__(self, source: str | Path = DEFAULT_SOURCE):
        self.source = str(source).rstrip("/")
        self._local = not self.source.startswith("http")

    def _get(self, rel: str):
        if self._local:
            p = Path(self.source) / rel
            return json.loads(p.read_text()) if p.exists() else None
        try:
            with urllib.request.urlopen(f"{self.source}/{rel}", timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def index(self) -> dict:
        return self._get("index.json") or {"series": {}}

    def calendar(self, series: str, season: int) -> list[dict]:
        cal = self._get(f"{series}/{season}/calendar.json")
        return cal["events"] if cal else []

    def upcoming(self, series: str) -> list[dict]:
        """Events still to run this season, where the source publishes a schedule."""
        up = self._get(f"{series}/upcoming.json")
        return up["events"] if up else []

    def schedule(self, series: str) -> dict:
        """{'known': the source publishes a schedule, 'season': the season it covers}."""
        up = self._get(f"{series}/upcoming.json") or {}
        known = up.get("schedule")
        if known is None:   # files written before the flag existed
            known = series == "f1" or series.startswith(("moto", "nascar"))
        return {"known": bool(known), "season": up.get("season")}

    def session(self, series: str, season: int, event_id: str, session_id: str) -> dict | None:
        return self._get(f"{series}/{season}/{event_id}/{session_id}.json")

    def results(self, series: str, seasons: list[int] | None = None) -> pd.DataFrame:
        info = self.index()["series"].get(series)
        if seasons is None:
            seasons = info["seasons"] if info else []
        rows = []
        for season in seasons:
            for ev in self.calendar(series, season):
                for s in ev["sessions"]:
                    if s["type"] not in RACE_TYPES or s.get("available") is False:
                        continue
                    data = self.session(series, season, ev["id"], s["id"])
                    if data:
                        rows.extend(_rows(season, ev, s, data))
        return frame(rows)



def _class(c) -> str:
    """Class label as published, minus caption words a table parser left in ('for LMGT3')."""
    c = re.sub(r"(?i)^(for|class)\s+", "", str(c or "").strip())
    return c

def _rows(season: int, ev: dict, s: dict, data: dict) -> list[dict]:
    out = []
    for r in data["results"]:
        status = r["status"]
        if status in ("dns", "dnq"):
            continue                       # never took the start: not part of the race
        drivers = tuple(c["id"] for c in r.get("competitors", [])) or (r["number"],)
        out.append({
            "season": season, "round": ev["round"], "date": ev.get("date") or "",
            "event_id": ev["id"], "circuit_id": ev["circuit"]["id"],
            "session": s["id"], "session_type": s["type"],
            "car_class": _class(r.get("car_class")),
            "entry": f"{season}:{_class(r.get('car_class'))}:{r['number']}",
            "number": r["number"], "drivers": drivers,
            "driver_names": tuple(c["name"] for c in r.get("competitors", [])),
            "team": r.get("team") or "", "constructor": r.get("constructor") or r.get("team") or "",
            "position": r.get("position"), "status": status,
            "dnf": int(status.startswith("dnf") or status == "dsq"),
            "dnf_mech": int(status == "dnf_mechanical"),
            "dnf_acc": int(status == "dnf_accident"),
            "grid": r.get("grid"), "laps": r.get("laps"), "points": r.get("points") or 0.0,
        })
    return out


def frame(rows: list[dict]) -> pd.DataFrame:
    cols = ["season", "round", "date", "event_id", "circuit_id", "session", "session_type", "car_class",
            "entry", "number", "drivers", "driver_names", "team", "constructor", "position", "status",
            "dnf", "dnf_mech", "dnf_acc", "grid", "laps", "points"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    df["position"] = pd.to_numeric(df["position"], errors="coerce")
    df["grid"] = pd.to_numeric(df["grid"], errors="coerce")
    # A race key that orders sessions inside a weekend (sprint before race).
    order = {"sprint": 0, "race": 1}
    df["session_rank"] = df["session"].map(lambda s: order.get(s, 1 + (int(s[-1]) if s[-1].isdigit() else 0)))
    df["race_key"] = list(zip(df["season"], df["round"], df["session_rank"], df["session"]))
    # Class field size and a 0..1 finishing score (1 = won, 0 = last or retired),
    # so features compare across fields of 12 and of 40.
    df["field"] = df.groupby(["race_key", "car_class"])["entry"].transform("count")
    pos = df["position"].fillna(df["field"])
    df["score"] = np.where(df["field"] > 1, 1.0 - (pos - 1) / (df["field"] - 1).clip(lower=1), 1.0)
    return df.sort_values(["season", "round", "session_rank", "car_class", "position"]).reset_index(drop=True)


def races(df: pd.DataFrame) -> list[tuple]:
    """Chronological list of race keys."""
    return sorted(df["race_key"].unique().tolist())
