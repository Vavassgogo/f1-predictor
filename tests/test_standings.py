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
        "dnf_acc": 0, "drivers": (drv,), "driver_names": (drv.title(),), "team": "T", "constructor": "T",
        "points": 25.0, "entry": f"2026:{cls}:{num}"}
    out = _merge_crews([row("8", "buemi", 1), row("8", "hartley", 1), row("8", "hirakawa", 1), row("51", "calado", 2),
                        row("8", "someone", 3, cls="LMGT3"), row("jane-doe", "jane-doe", 4)])
    assert [(r["number"], r["car_class"], len(r["drivers"])) for r in out] == [
        ("8", "Hypercar", 3), ("51", "Hypercar", 1), ("8", "LMGT3", 1), ("jane-doe", "Hypercar", 1)]
    assert out[0]["driver_names"] == ("Buemi", "Hartley", "Hirakawa")


def test_two_drivers_given_one_number_stay_two_competitors():
    from racepredict.data import _merge_crews
    row = lambda drv, pos: {
        "car_class": "", "number": "38", "position": pos, "status": "finished", "dnf": 0, "dnf_mech": 0,
        "dnf_acc": 0, "drivers": (drv,), "driver_names": (drv.title(),), "team": "T", "constructor": "T",
        "points": 0.0, "entry": "2026::38"}
    out = _merge_crews([row("urabe", 21), row("sakaguchi", 5)])
    assert [r["drivers"] for r in out] == [("urabe",), ("sakaguchi",)]
    assert len({r["entry"] for r in out}) == 2          # never the same entry twice in a race


def _official(rows, cls=None, rounds=2, teams=None):
    return {"source_url": "https://example.org/season", "classes": [{
        "class": cls, "rounds_run": rounds, "teams": teams or [],
        "drivers": [{"position": pos, "number": num, "team": team, "points": pts,
                     "drivers": [{"id": i, "name": i.replace("-", " ").title()} for i in ids]}
                    for pos, num, team, pts, ids in rows]}]}


def _single(rounds=2):
    rows = []
    for rnd in range(1, rounds + 1):
        rows += _rows(2026, rnd, f"2026-0{rnd + 2}-01", "", [
            ("1", ["ann-lee"], "Alpha"), ("2", ["bob-ray"], "Beta"), ("3", ["cy-fox"], "Alpha"), ("4", ["di-orr"], "Beta")])
    return pd.DataFrame(rows)


def test_official_points_replace_the_worked_out_ones():
    off = _official([(1, "2", "Beta Racing", 61.0, ["bob-ray"]), (2, "1", "Alpha", 57.0, ["ann-lee"]),
                     (3, "3", "Alpha", 30.0, ["cyrus-fox"]),            # the article spells the name out
                     (4, "9", "Gamma", 2.0, ["eve-kim"])],              # in the table, not in the results held
                    teams=[{"position": 1, "team": "Alpha", "points": 87.0}, {"position": 2, "team": "Beta", "points": 61.0}])
    t = table_standings(_single(), "f2", 2026, off)
    d = t["classes"][0]["drivers"]
    assert [(x["id"], x["points"], x["wins"], x["starts"]) for x in d] == [
        ("bob-ray", 61.0, 0, 2), ("ann-lee", 57.0, 2, 2), ("cy-fox", 30.0, 0, 2), ("eve-kim", 2.0, 0, 0)]
    assert d[0]["team"] == "Beta Racing" and "di-orr" not in [x["id"] for x in d]
    assert t["classes"][0]["teams"] == [{"team": "Alpha", "points": 87.0, "wins": 2},
                                        {"team": "Beta", "points": 61.0, "wins": 0}]
    assert t["official"] and t["points_note"] is None and t["source_url"]


def test_official_table_that_is_behind_the_results_is_not_used():
    rows = [(1, "2", "Beta", 25.0, ["bob-ray"]), (2, "1", "Alpha", 18.0, ["ann-lee"]), (3, "3", "Alpha", 15.0, ["cy-fox"])]
    off = _official(rows, rounds=1)
    off["classes"][0]["last_round_date"] = "2026-03-01"          # the results run to 1 April
    t = table_standings(_single(rounds=2), "f2", 2026, off)
    assert t["classes"][0]["drivers"][0]["id"] == "ann-lee" and not t.get("official") and t["points_note"]
    # ... unless the results were read from that very table: then it cannot be behind
    assert table_standings(_single(rounds=2), "f2", 2026, {**off, "same_source_as_results": True})["official"]
    off["classes"][0]["last_round_date"] = "2026-03-31"          # a day's difference between sources is not "behind"
    assert table_standings(_single(rounds=2), "f2", 2026, off)["official"]


def test_official_names_find_drivers_a_feed_keys_by_its_own_ids():
    rows = []
    for rnd in (1, 2):
        for pos, (did, name) in enumerate([("9f1c", "Marc Marquez"), ("77aa", "Alex Marquez"), ("1361", "AJ Allmendinger"),
                                           ("2215", "Ricky Stenhouse Jr.")], start=1):
            rows.append({"season": 2026, "round": rnd, "date": f"2026-0{rnd + 2}-01", "event_id": "e", "session": "race",
                         "session_type": "race", "car_class": "", "number": str(pos), "drivers": (did,),
                         "driver_names": (name,), "team": "T", "position": float(pos), "points": 0.0,
                         "race_key": (2026, rnd, "race")})
    off = _official([(1, "93", "Ducati", 50.0, ["marc-marquez"]), (2, "73", "Gresini", 40.0, ["alex-marquez"]),
                     (3, "16", "Kaulig", 30.0, ["a-j-allmendinger"]), (4, "47", "Hyak", 20.0, ["ricky-stenhouse-jr"])])
    d = table_standings(pd.DataFrame(rows), "motogp", 2026, off)["classes"][0]["drivers"]
    assert [(x["id"], x["name"], x["wins"]) for x in d] == [
        ("9f1c", "Marc Marquez", 2), ("77aa", "Alex Marquez", 0), ("1361", "AJ Allmendinger", 0),
        ("2215", "Ricky Stenhouse Jr.", 0)]


def test_official_tables_find_their_class_by_who_is_in_them():
    off = {"classes": [
        {"class": "GT Daytona", "rounds_run": 2, "teams": [], "drivers": [
            {"position": 1, "number": "96", "team": "Turner", "points": 640.0, "drivers": [{"id": "g", "name": "G"}, {"id": "h", "name": "H"}]},
            {"position": 2, "number": "57", "team": "Winward", "points": 600.0, "drivers": [{"id": "e", "name": "E"}, {"id": "f", "name": "F"}]}]},
        {"class": "Championships", "rounds_run": 2, "teams": [], "drivers": [
            {"position": 1, "number": "7", "team": "Porsche", "points": 760.0, "drivers": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]},
            {"position": 2, "number": "40", "team": "Cadillac", "points": 650.0, "drivers": [{"id": "c", "name": "C"}, {"id": "d", "name": "D"}]}]}]}
    t = table_standings(_multiclass(), "imsa", 2026, off)
    gtp, gtd = t["classes"]
    assert [d["id"] for d in gtp["drivers"]] == ["a", "b", "c", "d"] and gtp["drivers"][0]["points"] == 760.0
    assert gtd["drivers"][0]["id"] == "g"
    assert gtp["teams"][0] == {"team": "#7 Porsche", "points": 760.0, "wins": 2}


def test_cars_outside_the_championship_are_left_out():
    from racepredict.data import _rows as data_rows
    ev = {"id": "04-lms", "round": 4, "date": "2025-06-15", "circuit": {"id": "le-mans"}}
    r = lambda num, pos, **kw: {"number": num, "position": pos, "status": "finished", "car_class": "LMP2", "team": "T",
                                "competitors": [{"id": f"d{num}", "name": f"D {num}"}], **kw}
    out = data_rows(2025, ev, {"id": "race", "type": "race"}, {"results": [r("8", 1), r("99", 2, guest=True), r("7", 3, guest=None)]})
    assert [x["number"] for x in out] == ["8", "7"]
