"""Standings tables and season status for series without a published schedule."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from racepredict.championship import season_status, shared_rows, table_standings


def _rows(season, rnd, date, cls, finishers, event="01-x"):
    out = []
    for pos, (num, crew, team) in enumerate(finishers, start=1):
        out.append({"season": season, "round": rnd, "date": date, "event_id": event, "session": "race",
                    "session_type": "race", "car_class": cls, "number": num, "drivers": tuple(crew),
                    "driver_names": tuple(c.title() for c in crew), "team": team, "position": float(pos),
                    "points": 0.0, "race_key": (season, rnd, "race")})
    return out


def _multiclass():
    rows = []
    for rnd, date in [(1, "2026-03-01"), (2, "2026-04-01")]:
        rows += _rows(2026, rnd, date, "GTP", [("7", ["a", "b"], "Porsche"), ("40", ["c", "d"], "Cadillac")])
        rows += _rows(2026, rnd, date, "GTD", [("57", ["e", "f"], "Winward"), ("96", ["g", "h"], "Turner")])
    return pd.DataFrame(rows)


def test_multiclass_tables_per_class_with_crews_and_cars():
    t = table_standings(_multiclass(), "imsa", 2026)
    assert [c["class"] for c in t["classes"]] == ["GTP", "GTD"]
    gtp = t["classes"][0]
    assert gtp["drivers"][0]["points"] == gtp["drivers"][1]["points"] == 700.0   # both crew members score
    assert gtp["teams"][0] == {"team": "#7 Porsche", "points": 700.0, "wins": 2}
    assert t["teams_label"] == "Cars" and t["points_note"]


def test_shared_rows_detected_for_per_driver_sources():
    df = pd.DataFrame(_rows(2026, 1, "2026-03-01", "Hypercar", [("8", ["a"], "Toyota")])
                      + _rows(2026, 1, "2026-03-01", "Hypercar", [("8", ["b"], "Toyota")]))
    assert shared_rows(df)
    t = table_standings(df, "wec", 2026)
    assert len(t["classes"][0]["teams"]) == 1    # the car counted once


def test_status_final_after_a_long_break_and_estimate_while_running():
    df = pd.DataFrame(_rows(2025, 1, "2025-03-01", "", [("1", ["a"], "T")])
                      + _rows(2025, 2, "2025-04-01", "", [("1", ["a"], "T")])
                      + _rows(2026, 1, "2026-03-01", "", [("1", ["a"], "T")]))
    running = season_status(df, [], today=dt.date(2026, 3, 10))
    assert running["status"] == "in_progress" and running["estimated_left"] == ["race"]
    assert season_status(df, [], today=dt.date(2026, 6, 1))["status"] == "final"
    assert season_status(df, [{"round": 2}], today=dt.date(2026, 6, 1))["status"] == "in_progress"


def test_published_schedule_decides_the_status():
    df = pd.DataFrame(_rows(2026, 1, "2026-11-20", "", [("1", ["a"], "T")]))
    today = dt.date(2026, 11, 25)
    assert season_status(df, [], today=today, schedule={"known": True, "season": 2026})["status"] == "final"
    nxt = [{"round": 1, "sessions": ["race"]}]
    assert season_status(df, nxt, today=today, schedule={"known": True, "season": 2027})["status"] == "final"
    assert season_status(df, nxt, today=today, schedule={"known": True, "season": 2026})["status"] == "in_progress"


def test_secured_positions_need_a_margin_bigger_than_the_points_left():
    from racepredict.championship import secured_positions
    pts = {"ant": 427, "ver": 316, "rus": 282, "lec": 280, "nor": 250}
    locked = secured_positions(pts, 25)
    assert locked == {"ant": 1, "ver": 2, "nor": 5}     # Russell and Leclerc can still swap
    assert secured_positions({"a": 100, "b": 75}, 25) == {}   # a tie would go to countback


def test_one_row_per_car_when_the_source_lists_each_driver():
    from racepredict.data import _merge_crews
    row = lambda num, drv, pos, cls="Hypercar": {
        "car_class": cls, "number": num, "position": pos, "status": "finished", "dnf": 0, "dnf_mech": 0,
        "dnf_acc": 0, "drivers": (drv,), "driver_names": (drv.title(),), "team": "T", "constructor": "T", "points": 25.0}
    out = _merge_crews([row("8", "buemi", 1), row("8", "hartley", 1), row("8", "hirakawa", 1), row("51", "calado", 2),
                        row("8", "someone", 3, cls="LMGT3"), row("jane-doe", "jane-doe", 4)])
    assert [(r["number"], r["car_class"], len(r["drivers"])) for r in out] == [
        ("8", "Hypercar", 3), ("51", "Hypercar", 1), ("8", "LMGT3", 1), ("jane-doe", "Hypercar", 1)]
    assert out[0]["driver_names"] == ("Buemi", "Hartley", "Hirakawa")
