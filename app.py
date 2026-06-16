"""
F1 race-prediction dashboard (Streamlit).

Launch path (<= 3 clicks): double-click run.command / run.sh / run.bat -> the
browser opens -> the next race is predicted automatically on load. You can also
pick any other race from the calendar in the sidebar.
"""

from __future__ import annotations

import datetime as dt
import os

import altair as alt
import pandas as pd
import streamlit as st

from src import config, data_loader, weather
from src import calibration, championship, accuracy, features, validation
from src.predict import build_prediction

st.set_page_config(page_title="F1 Race Predictor", page_icon="🏁", layout="wide")

# When deployed (e.g. Streamlit Community Cloud), allow the AI layer to use a
# hosted open-source endpoint configured via Streamlit secrets. Locally this is
# a no-op and the launcher's local Ollama + Gemma 4 is used instead.
try:
    for _k in ("F1_AI_BASE_URL", "F1_AI_MODEL", "F1_AI_API_KEY"):
        if _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

CURRENT_SEASON_DEFAULT = dt.date.today().year


@st.cache_data(show_spinner="Fetching F1 data (Jolpica-F1)…", ttl=60 * 60)
def _load(season: int, seasons_back: int):
    """Cached data load. Returns (results, default_target, offline, reason)."""
    return data_loader.load_all(season, seasons_back)


@st.cache_data(show_spinner=False, ttl=60 * 60)
def _auto_params(season: int, seasons_back: int, nrows: int):
    """Feature weights and temperature fitted to the loaded results (cached; `nrows`
    busts the cache when the data changes). Reuses the cached load."""
    results, *_ = _load(season, seasons_back)
    return calibration.calibrate_params(results, config.ModelConfig())


@st.cache_data(show_spinner=False, ttl=60 * 60)
def _validation(season: int, seasons_back: int, nrows: int, tau: float, sig: str):
    """Walk-forward validation metrics and a calibration reliability table for the
    model as currently configured. Cached on the fitted parameters."""
    results, *_ = _load(season, seasons_back)
    cfg = config.ModelConfig()
    cfg.tau = tau
    for part in sig.split("|"):
        if ":" in part:
            k, v = part.split(":")
            setattr(cfg, k, float(v))
    return validation.reliability_and_metrics(results, cfg)


@st.cache_data(show_spinner=False, ttl=30 * 60)
def _championship(season: int, seasons_back: int, nrows: int,
                  total_rounds: int, tau: float):
    """Season championship projection (drivers + constructors), cached."""
    results, *_ = _load(season, seasons_back)
    sdf = results[results["season"] == season]
    if sdf.empty:
        return None
    cfg = config.ModelConfig()
    cur = championship.current_points(results, season)
    rnd = int(sdf["round"].max())
    completed = int(sdf["round"].nunique())
    target = data_loader.target_for_round(results, season, rnd)
    field = target.drivers
    team_of = {d: target.team_of(d) for d in field}
    names = {d: target.name_of(d) for d in field}
    theta = championship.season_strength(results, field, team_of, cfg)
    pdnf_map = features.dnf_rate(
        results, field, window=cfg.dnf_window,
        prior_rate=cfg.dnf_prior_rate, prior_strength=cfg.dnf_prior_strength)
    pdnf = [pdnf_map.get(d, cfg.dnf_prior_rate) for d in field]
    remaining = max(int(total_rounds) - completed, 0)
    dprob, tprob, proj = championship.simulate(
        theta, pdnf, field, team_of, cur, remaining, tau)
    drivers = sorted(
        ({"name": names[d], "team": team_of.get(d, ""),
          "prob": dprob.get(d, 0.0), "points": cur.get(d, 0.0)} for d in field),
        key=lambda r: -r["prob"])
    teams = sorted(({"team": t, "prob": p} for t, p in tprob.items()),
                   key=lambda r: -r["prob"])
    return {"remaining": remaining, "completed": completed,
            "drivers": drivers, "teams": teams}


@st.cache_data(show_spinner=False, ttl=30 * 60)
def _accuracy(season: int, seasons_back: int, nrows: int):
    """Backward-looking accuracy over recent completed races, cached."""
    results, *_ = _load(season, seasons_back)
    return accuracy.season_accuracy(results, config.ModelConfig())


@st.cache_data(show_spinner=False, ttl=60 * 60)
def _live_schedule(season: int):
    """Cached live calendar; returns None on any failure."""
    try:
        return data_loader.get_schedule(season)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=30 * 60)
def _quali_grid(season: int, rnd: int):
    """Cached best-effort starting grid for an upcoming race; {} if unavailable."""
    return data_loader.fetch_qualifying_grid(season, rnd)


@st.cache_data(show_spinner=False, ttl=30 * 60)
def _forecast(circuit_id: str, date_str: str):
    """Cached best-effort race-day weather (Open-Meteo); unavailable on any error."""
    return weather.race_weather_forecast(circuit_id, date_str)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _recent_str(xs) -> str:
    return " · ".join(str(x) for x in xs) if xs else "—"


_BLUE = "#4c9be8"
_ORANGE = "#ff7f0e"


def _ctable(df):
    """Render a DataFrame as a centered, dark-themed HTML table. st.dataframe draws
    to a canvas and cannot centre text, so the tables are rendered here instead."""
    sty = (df.style
           .hide(axis="index")
           .set_table_attributes('class="ctbl"')
           .set_properties(**{"text-align": "center"})
           .set_table_styles([{"selector": "th", "props": [("text-align", "center")]}]))
    st.markdown(
        "<style>"
        ".ctbl{width:100%;border-collapse:collapse;font-size:0.9rem;margin:0.15rem 0 0.4rem;}"
        ".ctbl th,.ctbl td{text-align:center!important;padding:7px 12px;}"
        ".ctbl td{border-bottom:1px solid rgba(255,255,255,0.07);}"
        ".ctbl th{color:#9aa0a6;font-weight:600;white-space:nowrap;"
        "border-bottom:1px solid rgba(255,255,255,0.20);}"
        ".ctbl tbody tr:hover{background:rgba(255,255,255,0.04);}"
        "</style>"
        f"<div style='overflow-x:auto'>{sty.to_html()}</div>",
        unsafe_allow_html=True)


def _predicted_pos_map(frame, tiebreak):
    """Map driver -> unique predicted finishing position (1..N), ranked by expected
    position. Expected position is a continuous mean so ties effectively never
    occur; the rare exact tie is broken by `tiebreak` (higher = better), so every
    driver gets a distinct position. Does not reorder `frame`."""
    order = frame.sort_values(["exp_position", tiebreak], ascending=[True, False])
    return {drv: i for i, drv in enumerate(order["driver"], start=1)}


def _prob_bar_chart(rows, value_col, highlight_ids):
    """Horizontal probability bars; drivers in `highlight_ids` are drawn orange
    (used to mark who actually won / made the podium)."""
    data = pd.DataFrame(rows).copy()
    data["Driver"] = data["label"]
    data["Probability"] = data[value_col]
    data["Actual"] = data["driver"].isin(set(highlight_ids))
    color = (alt.condition("datum.Actual", alt.value(_ORANGE), alt.value(_BLUE))
             if highlight_ids else alt.value(_BLUE))
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("Probability:Q", axis=alt.Axis(format="%"), title=None),
            y=alt.Y("Driver:N", sort="-x", title=None),
            color=color,
            tooltip=["Driver:N", alt.Tooltip("Probability:Q", format=".1%")],
        )
        .properties(height=360)
    )


# --------------------------------------------------------------------------- #
# Sidebar — race selection (primary) + advanced controls (optional)
# --------------------------------------------------------------------------- #
cfg = config.ModelConfig()

with st.sidebar:
    st.header("Race")
    season = st.number_input(
        "Season", min_value=2018, max_value=CURRENT_SEASON_DEFAULT + 1,
        value=CURRENT_SEASON_DEFAULT, step=1,
        help="Pick which season's calendar you're choosing from. The current "
             "season includes upcoming races; an older season lets you replay what "
             "the model would have said going into a race that's already run.")

    # Load data for the chosen season (cached).
    try:
        results, default_target, offline, reason = _load(int(season), cfg.seasons_back)
    except Exception as e:  # noqa: BLE001
        st.error(f"Data load failed: {e}")
        st.stop()

    # Build the list of selectable races.
    sched = None if offline else _live_schedule(int(season))
    if not sched:
        sched = data_loader.schedule_from_results(results, int(season))
    if not sched:  # season not present in offline sample
        st.warning("No races available for this season in offline mode. "
                   "Showing the sample's latest season instead.")
        season = int(results["season"].max())
        sched = data_loader.schedule_from_results(results, season)

    # Default selection = the next race (or last available).
    default_round = default_target.round
    round_to_race = {r["round"]: r for r in sched}
    rounds = list(round_to_race)
    default_idx = rounds.index(default_round) if default_round in rounds else len(rounds) - 1

    def _fmt(rnd):
        r = round_to_race[rnd]
        tick = "✓ " if r["completed"] else "→ "
        return f"{tick}R{r['round']} — {r['name']}"

    sel_round = st.selectbox("Which race?", rounds, index=default_idx, format_func=_fmt,
                             help="✓ marks a race that already happened (predicted "
                                  "using only the races before it). → marks an "
                                  "upcoming one (uses every result so far).")
    sel = round_to_race[sel_round]

    # Prominent on/off switches (the heavier tuning stays in Advanced below).
    use_ai = st.toggle(
        "AI news layer", value=True,
        help="Open-source Gemma 4 via Ollama (auto-installed by the launcher) plus "
             "retrieved F1 headlines. Off = pure statistical model.")
    use_weather = st.toggle(
        "Weather", value=True,
        help="Pulls the race-day forecast (Open-Meteo, no API key) so rain can widen "
             "the field and reward wet-weather drivers.")

    with st.expander("Advanced (optional)", expanded=False):
        st.caption("The defaults already account for the current regulations, so "
                   "you can leave them alone and just read off the prediction.")
        auto_cal = st.checkbox(
            "Auto-calibrate weights & temperature from results", value=True,
            help="Fits the feature weights and the simulator temperature to recent "
                 "finishing orders (Plackett-Luce likelihood, with a held-out check "
                 "so the weights only change if they generalise). No manual tuning.")
        if not auto_cal:
            cfg.tau = st.slider("Race randomness τ (base)", 0.6, 2.5, config.DEFAULT.tau, 0.05)
            cfg.w_form = st.slider("Recent-form weight", 0.0, 1.0, config.DEFAULT.w_form, 0.05)
            cfg.w_track = st.slider("Circuit-affinity weight", 0.0, 1.0, config.DEFAULT.w_track, 0.05)
            cfg.w_dev = st.slider("Team-development weight", 0.0, 1.0, config.DEFAULT.w_dev, 0.05)
        cfg.n_sims = st.select_slider("Monte Carlo iterations",
                                      options=[5000, 10000, 20000, 50000],
                                      value=config.DEFAULT.n_sims)

    # Parameters: fitted to the data by default (no tuning needed), or the manual
    # values from Advanced when the user opted out.
    fitted_params = None
    if auto_cal:
        weights, tau = _auto_params(int(season), cfg.seasons_back, len(results))
        cfg.tau = tau
        for _k, _v in weights.items():
            setattr(cfg, _k, _v)
        fitted_params = (weights, tau)

    st.divider()
    st.subheader("Status")
    if offline:
        st.warning("Offline — 2026 grid sample")
    else:
        st.success(f"Live · Jolpica-F1 · {len(results)} results")
    if fitted_params:
        w, t = fitted_params
        st.caption(
            f"Auto-calibrated · τ={t:.2f} · form {w['w_form']:.2f}, "
            f"quali {w['w_quali']:.2f}, track {w['w_track']:.2f}, dev {w['w_dev']:.2f}")
    if st.button("🔄 Refresh data", help="Re-fetch the latest results from "
                 "Jolpica-F1 (clears the cache)."):
        st.cache_data.clear()
        st.rerun()

# --------------------------------------------------------------------------- #
# Build the prediction for the SELECTED race (history before it only)
# --------------------------------------------------------------------------- #
history = data_loader.filter_history(results, int(season), sel["round"])
target = data_loader.target_for_round(
    results, int(season), sel["round"],
    name=sel["name"], circuit_id=sel["circuit_id"], date=sel["date"], offline=offline)

# If the starting grid didn't come through from the results (an upcoming race
# whose grid isn't set yet, or a completed race where the data source omitted the
# grid column), fetch it from the qualifying session. Best-effort and cached;
# falls back to recent qualifying pace otherwise.
if not offline and not target.grid:
    qgrid = _quali_grid(int(season), int(sel["round"]))
    if qgrid:
        target.grid = {d: qgrid[d] for d in target.drivers if d in qgrid}

st.title("🏁 Formula 1 Race Predictor")

# Transparency: if live but the selected season has no loaded results, the grid
# and form come from an earlier season (e.g. the data source hasn't published the
# current season yet, or it was dropped by rate limiting on a cold fetch).
if not offline and not results.empty:
    latest_loaded = int(results["season"].max())
    if latest_loaded < int(season):
        with st.container(border=True):
            st.warning(
                f"No {int(season)} results came through, so this prediction falls "
                f"back to the {latest_loaded} grid and form. If {int(season)} races "
                "have already run, Jolpica is most likely lagging or throttling that "
                "first large fetch. Use Refresh data in the sidebar to try again; it "
                "loads the current season first.")

if offline:
    with st.container(border=True):
        st.warning("This is the offline sample. The drivers and teams are the real "
                   "2026 line-up, but the finishing data is made up, so the numbers "
                   "here only show that the pipeline runs end to end. Live data from "
                   "Jolpica-F1 didn't load this time.")
        st.caption(f"Reason live data was unavailable: `{reason}`")
        st.markdown(
            "To switch to live data, check that you're online and that nothing "
            "(a VPN, firewall, or proxy) is blocking `api.jolpi.ca`, then press the "
            "button below. The first live load pulls a few seasons and takes about a "
            "minute. If it keeps falling back, it's usually a blocked network, a "
            "brief Jolpica outage, or a stale cache; deleting the `.fastf1_cache` "
            "folder clears the last one.")
        if st.button("🔄 Retry live data"):
            st.cache_data.clear()
            st.rerun()

if not target.drivers:
    st.error("No prior results exist before this race, so there is nothing to "
             "build a prediction from. Pick a later race in the season.")
    st.stop()

# Race-day weather (best-effort, cached). Skipped offline or when toggled off; the
# model treats an unavailable forecast as dry/neutral.
forecast = None
if use_weather and not offline and target.circuit_id and target.date:
    forecast = _forecast(str(target.circuit_id), str(target.date))

with st.spinner("Running prediction…"):
    report = build_prediction(int(season), cfg=cfg, use_ai=use_ai,
                              results=history, target=target, offline=offline,
                              forecast=forecast)

# Actual results for the selected race, if it has been run (used to compare the
# model against reality). Finishing position and grid are pre/post-race facts in
# the results table; an upcoming race simply has no rows here.
_actual_rows = results[(results["season"] == int(season)) &
                       (results["round"] == sel["round"])]
has_actual = sel["completed"] and not _actual_rows.empty
actual_finish, actual_grid, actual_dnf = {}, {}, {}
if has_actual:
    for _, r in _actual_rows.iterrows():
        d = str(r["driver"])
        if pd.notna(r["position"]):
            actual_finish[d] = int(r["position"])
        if "grid" in _actual_rows.columns and pd.notna(r["grid"]) and int(r["grid"]) > 0:
            actual_grid[d] = int(r["grid"])
        actual_dnf[d] = int(r["dnf"]) if "dnf" in _actual_rows.columns and pd.notna(r.get("dnf")) else 0

# AI status badge (sidebar)
with st.sidebar:
    if report.ai.enabled:
        st.success(f"AI: {report.ai.backend.split(' @ ')[0]} · "
                   f"{report.ai.news_used} headlines")
    elif use_ai:
        st.info("AI layer inactive")

# Header block
c1, c2, c3 = st.columns([3, 1, 1])
status = "completed (predicted from prior history)" if sel["completed"] else "upcoming"
c1.subheader(f"{report.target.name}")
c1.caption(f"Season {report.target.season} · Round {report.target.round} · {status}"
           + (f" · {report.target.date}" if report.target.date else "")
           + f" · circuit `{report.target.circuit_id}`")
c2.metric("Field size", len(report.target.drivers))
c3.metric("Simulations", f"{report.sim.n_sims:,}")

if report.regime.is_reset_year:
    st.info(f"⚠️ **{report.target.season} is a regulation reset year** "
            "(new power unit and active aerodynamics). The model leans less on "
            f"last season's form and adds more randomness (τ = {report.tau_used:.2f}, "
            f"×{report.regime.tau_multiplier:.2f}), so anything this early in the "
            "season is a rough guess.")

# Track character: overtaking difficulty + which qualifying signal is in use.
tk = report.track
if tk is not None:
    short = tk.label.replace(" to overtake", "").capitalize()
    quali_tag = {"actual grid": "Actual grid",
                 "recent qualifying pace": "Quali pace",
                 "unavailable": "—"}.get(report.quali_source, "—")
    tcol1, tcol2, tcol3 = st.columns(3)
    tcol1.metric("Track: overtaking", short)
    tcol2.metric("Overtaking τ", f"×{tk.tau_multiplier:.2f}")
    tcol3.metric("Qualifying input", quali_tag)
    grid_note = {
        "actual grid": "the actual qualifying grid for this race",
        "recent qualifying pace": "recent qualifying pace (the grid isn't set yet)",
        "unavailable": "no qualifying data, so this term is neutral",
    }.get(report.quali_source, report.quali_source)
    st.caption(
        f"Overtaking difficulty at `{tk.circuit_id}` is read from how far cars move "
        f"between grid and finish ({tk.source}, {tk.n_races} races). Hard-to-overtake "
        f"tracks pull the race randomness down (effective τ = {report.tau_used:.2f}), "
        f"so the qualifying order sticks more. The qualifying term here uses "
        f"{grid_note}.")

# Weather: forecast (or recorded conditions for a past race) and its effect.
wx = report.weather
if wx is not None and wx.available:
    wcol1, wcol2, wcol3 = st.columns(3)
    band = ("Wet" if report.wet_prob >= 0.6 else
            "Mixed" if report.wet_prob >= 0.3 else "Dry")
    wcol1.metric("Weather", band)
    wcol2.metric("Rain chance", f"{report.wet_prob * 100:.0f}%")
    wcol3.metric("Weather τ", f"×{weather.wet_tau_multiplier(report.wet_prob, cfg):.2f}")
    verb = "Recorded conditions" if wx.source == "historical" else "Forecast"
    st.caption(
        f"{verb} for this race: {wx.summary} (Open-Meteo). Rain widens the field, so "
        f"a wet race raises the randomness and lifts drivers with a strong wet-weather "
        f"record; both effects scale with the rain chance, so a dry forecast leaves "
        f"the prediction unchanged.")
elif use_weather and not offline and wx is None:
    st.caption("Weather: no forecast available for this race (it may be beyond the "
               "16-day horizon, or the circuit has no coordinates on file). The "
               "model is treating it as dry.")

# Prediction tabs. The sprint view only appears for rounds that actually run a
# sprint, since most Grands Prix don't have one.
show_sprint = bool(sel.get("has_sprint"))
_labels = (["Race result", "Starting grid"]
           + (["Sprint race"] if show_sprint else [])
           + ["Actual result", "Championship"])
_tabs = st.tabs(_labels)
tab_race, tab_grid = _tabs[0], _tabs[1]
if show_sprint:
    tab_sprint, tab_actual, tab_champ = _tabs[2], _tabs[3], _tabs[4]
else:
    tab_sprint, tab_actual, tab_champ = None, _tabs[2], _tabs[3]

with tab_race:
    df = pd.DataFrame(report.table)
    pmap = _predicted_pos_map(df, "p_win")
    df["estfin"] = df["driver"].map(pmap).astype(int)
    df = df.sort_values("estfin")
    base = df.assign(
        **{"No.": df["driver"].map(report.target.number_of)},
        Driver=df["driver_name"], Team=df["team"],
        Recent=df["recent"].map(_recent_str),
        Win=df["p_win"].map(_pct), Podium=df["p_podium"].map(_pct),
        Points=df["p_points"].map(_pct), DNF=df["p_dnf"].map(_pct),
    ).rename(columns={"estfin": "Est. finish"})
    race_cols = ["No.", "Driver", "Team", "Recent", "Win", "Podium", "Points", "DNF", "Est. finish"]
    if has_actual:
        base["Actual"] = df["driver"].map(
            lambda d: actual_finish.get(d, "—")).astype("object")
        race_cols.append("Actual")
    st.caption("Ordered by ‘Est. finish’, the model's predicted finishing position "
               "(a unique place per driver). ‘No.’ is the car number; Win / Podium / "
               "Points / DNF are probabilities over the full race; ‘Recent’ = last "
               "five finishes, most recent first."
               + (" ‘Actual’ = where the driver actually finished." if has_actual else ""))
    _ctable(base[race_cols])

    with st.expander("What does the DNF probability mean?"):
        st.markdown(
            "DNF stands for **Did Not Finish**. The percentage is the model's "
            "estimate of the chance a driver retires before the end of the race "
            "for any reason: a mechanical failure, a crash, or a collision.\n\n"
            "It comes from how often that driver has failed to finish in their "
            "recent races, pulled toward a typical baseline (around one in ten) so "
            "that one unlucky race doesn't swing the number too far. A driver with "
            "a clean recent record sits near that baseline; a string of retirements "
            "pushes it up.\n\n"
            "It is separate from where a driver finishes. A high DNF chance lowers "
            "their win and points chances (they have to finish to score), but the "
            "two answer different questions: *will they finish* versus *how far up "
            "if they do*.")

    chart_df = df.sort_values("p_win", ascending=False).head(12).copy()
    chart_df["label"] = chart_df["driver_name"] + " (" + chart_df["team"].str.slice(0, 12) + ")"
    actual_winner = next((d for d, p in actual_finish.items() if p == 1), None) if has_actual else None
    win_actual = {actual_winner} if actual_winner else set()
    pod_actual = {d for d, p in actual_finish.items() if p <= 3} if has_actual else set()
    left, right = st.columns(2)
    with left:
        st.markdown("#### Win probability")
        st.altair_chart(_prob_bar_chart(chart_df.to_dict("records"), "p_win", win_actual),
                        width="stretch")
    with right:
        st.markdown("#### Podium probability")
        st.altair_chart(_prob_bar_chart(chart_df.to_dict("records"), "p_podium", pod_actual),
                        width="stretch")
    if has_actual:
        st.caption("Orange marks the driver who actually won (left) and the three "
                   "who actually finished on the podium (right).")

with tab_grid:
    st.caption("A projection of where each driver would line up, built from one-lap "
               "pace (Elo, recent form, and recent qualifying pace). It does not use "
               "the actual grid, so it is a genuine qualifying forecast rather than a "
               "read-back.")
    gdf = pd.DataFrame(report.grid_table)
    gmap = _predicted_pos_map(gdf, "pole")
    gdf["estgrid"] = gdf["driver"].map(gmap).astype(int)
    gdf = gdf.sort_values("estgrid")
    g_base = gdf.assign(
        **{"No.": gdf["driver"].map(report.target.number_of)},
        Driver=gdf["driver_name"], Team=gdf["team"],
        Pole=gdf["pole"].map(_pct),
        **{"Front row": gdf["front_row"].map(_pct),
           "Top 10 (Q3)": gdf["top10"].map(_pct)},
    ).rename(columns={"estgrid": "Est. grid"})
    grid_cols = ["No.", "Driver", "Team", "Pole", "Front row", "Top 10 (Q3)", "Est. grid"]
    if has_actual and actual_grid:
        g_base["Actual grid"] = gdf["driver"].map(
            lambda d: actual_grid.get(d, "—")).astype("object")
        grid_cols.append("Actual grid")
    _ctable(g_base[grid_cols])
    gc = gdf.sort_values("pole", ascending=False).head(12).copy()
    gc["label"] = gc["driver_name"] + " (" + gc["team"].str.slice(0, 12) + ")"
    st.markdown("#### Pole probability")
    st.bar_chart(gc.set_index("label")["pole"], height=360, horizontal=True)

if show_sprint:
  with tab_sprint:
    st.caption("A sprint is roughly a third of race distance, so the starting order "
               "sticks more and fewer cars retire. Points pay to the top 8. The "
               "projection reuses race pace with a lower temperature and reduced "
               "retirement rate.")
    sdf = pd.DataFrame(report.sprint_table)
    smap = _predicted_pos_map(sdf, "win")
    sdf["estfin"] = sdf["driver"].map(smap).astype(int)
    sdf = sdf.sort_values("estfin")
    s_display = sdf.assign(
        **{"No.": sdf["driver"].map(report.target.number_of)},
        Driver=sdf["driver_name"], Team=sdf["team"],
        Recent=sdf["recent"].map(_recent_str),
        Win=sdf["win"].map(_pct), Podium=sdf["podium"].map(_pct),
        DNF=sdf["p_dnf"].map(_pct),
        **{"Points (top 8)": sdf["points"].map(_pct)},
    ).rename(columns={"estfin": "Est. finish"})[
        ["No.", "Driver", "Team", "Recent", "Win", "Podium", "Points (top 8)", "DNF", "Est. finish"]]
    _ctable(s_display)
    sc = sdf.sort_values("win", ascending=False).head(12).copy()
    sc["label"] = sc["driver_name"] + " (" + sc["team"].str.slice(0, 12) + ")"
    st.markdown("#### Sprint win probability")
    st.bar_chart(sc.set_index("label")["win"], height=360, horizontal=True)

with tab_actual:
    if not has_actual:
        st.info("This race hasn't been run yet, so there are no actual results to "
                "compare against. Pick a completed race (marked with a tick in the "
                "sidebar) to see how the model did.")
    else:
        name_of = report.target.name_of
        team_of = report.target.team_of
        pred_win = {r["driver"]: r["p_win"] for r in report.table}
        pred_pos_map = _predicted_pos_map(pd.DataFrame(report.table), "p_win")

        # Accuracy snapshot
        actual_winner = next((d for d, p in actual_finish.items() if p == 1), None)
        pred_winner = report.table[0]["driver"]
        actual_top3 = {d for d, p in actual_finish.items() if p <= 3}
        pred_top3 = {r["driver"] for r in sorted(
            report.table, key=lambda r: -r["p_podium"])[:3]}
        podium_hits = len(actual_top3 & pred_top3)
        actual_pole = next((d for d, g in actual_grid.items() if g == 1), None)
        pred_pole = report.grid_table[0]["driver"] if report.grid_table else None
        brier = sum((pred_win.get(d, 0.0) - (1.0 if d == actual_winner else 0.0)) ** 2
                    for d in report.target.drivers)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted winner hit", "Yes" if pred_winner == actual_winner else "No")
        if actual_winner is not None:
            m2.metric("Actual winner", name_of(actual_winner),
                      f"model gave {_pct(pred_win.get(actual_winner, 0.0))} to win")
        m3.metric("Podium hits", f"{podium_hits} / 3")
        if actual_pole is not None and pred_pole is not None:
            m4.metric("Pole hit", "Yes" if pred_pole == actual_pole else "No")
        st.caption(f"Single-race Brier score for the win outcome: {brier:.3f} "
                   "(lower is better; 0 = certainty on the right winner).")

        # Official classification
        st.markdown("#### Actual classification")
        rows = []
        for d, fin in sorted(actual_finish.items(), key=lambda kv: kv[1]):
            g = actual_grid.get(d)
            rows.append({
                "Pos": fin, "No.": report.target.number_of(d),
                "Driver": name_of(d), "Team": team_of(d),
                "Grid": g if g is not None else "—",
                "+/−": (g - fin) if g is not None else "—",
                "Status": "DNF" if actual_dnf.get(d) else "Finished",
            })
        _ctable(pd.DataFrame(rows))
        st.caption("‘+/−’ = places gained from grid to finish (positive = moved up).")

        # Predicted vs actual graph
        st.markdown("#### Predicted vs actual")
        comp = pd.DataFrame({
            "Driver": [name_of(d) for d in actual_finish],
            "Predicted": [pred_pos_map.get(d, float("nan")) for d in actual_finish],
            "Actual": [actual_finish[d] for d in actual_finish],
        }).dropna()
        comp["Predicted"] = comp["Predicted"].astype(int)
        n = max(len(report.target.drivers), 1)
        x_scale = alt.Scale(domain=[0.5, n + 0.5])
        y_scale = alt.Scale(domain=[n + 0.5, 0.5])   # reversed so P1 sits at the top
        diagonal = (
            alt.Chart(pd.DataFrame({"x": [1, n], "y": [1, n]}))
            .mark_line(color=_ORANGE, strokeDash=[5, 4], size=2)
            .encode(x=alt.X("x:Q", scale=x_scale), y=alt.Y("y:Q", scale=y_scale))
        )
        points = (
            alt.Chart(comp)
            .mark_circle(size=110, color=_BLUE, opacity=0.85)
            .encode(
                x=alt.X("Predicted:Q", title="Predicted finishing position", scale=x_scale),
                y=alt.Y("Actual:Q", title="Actual finishing position", scale=y_scale),
                tooltip=["Driver:N", "Predicted:Q", "Actual:Q"],
            )
        )
        st.altair_chart((diagonal + points).properties(height=420),
                        width="stretch")
        st.caption("Each dot is a driver: predicted finish runs left (P1) to right, "
                   "actual finish runs top (P1) to bottom, so the best results sit in "
                   "the top-left. The orange line is a perfect call — the further a dot "
                   "is from it, the bigger the miss. Dots above the line finished better "
                   "than the model predicted; dots below finished worse.")

with tab_champ:
    total_rounds = max((r["round"] for r in sched), default=0)
    champ = _championship(int(season), cfg.seasons_back, len(results),
                          int(total_rounds), float(cfg.tau))
    if not champ or not champ["drivers"]:
        st.info("Not enough of the season has run to project the championship.")
    elif champ["remaining"] == 0:
        st.info("The season is complete (no races remaining), so the championship "
                "is already decided by the standings.")
    else:
        st.caption(f"{champ['completed']} races run, {champ['remaining']} to go. "
                   "Probabilities come from simulating every remaining race with the "
                   "model and scoring each simulated season (race points only; sprint "
                   "points are not included in the running total).")
        cda, cdb = st.columns(2)
        with cda:
            st.markdown("#### Drivers' championship — top 3")
            dtop = pd.DataFrame([
                {"Driver": r["name"], "Team": r["team"],
                 "Title %": _pct(r["prob"]), "Points now": int(r["points"])}
                for r in champ["drivers"][:3]])
            _ctable(dtop)
        with cdb:
            st.markdown("#### Constructors' championship — top 3")
            ttop = pd.DataFrame([
                {"Team": r["team"], "Title %": _pct(r["prob"])}
                for r in champ["teams"][:3]])
            _ctable(ttop)
        st.caption("A title chance is the share of simulated seasons that driver or "
                   "team finishes the year on top.")

# Team development & adaptation — only meaningful alongside the AI notes, so it is
# shown only when the AI layer actually ran.
if report.ai.enabled:
    st.markdown("#### Team development & upgrade adaptation")
    st.caption("'Dev trend' comes from the history: whether a team's finishing "
               "positions improve from the first third of a season to the last "
               "(＋ means they develop the car well). The AI note adds a short "
               "qualitative read.")
    team_rows = {}
    for d in report.target.drivers:
        team = report.target.team_of(d)
        if team and team not in team_rows:
            team_rows[team] = report.components["dev_z"].get(d, 0.0)
    tdf = pd.DataFrame(
        [{"Team": t, "Dev trend": round(v, 2),
          "AI note": report.ai.team_adaptation.get(t, "")} for t, v in team_rows.items()]
    ).sort_values("Dev trend", ascending=False)
    _ctable(tdf)

# Model accuracy — how the predicted order has matched reality, in plain percentages.
with st.expander("Model accuracy (recent races)"):
    acc = _accuracy(int(season), cfg.seasons_back, len(results))
    if not acc:
        st.caption("Not enough completed races yet to measure accuracy.")
    else:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Winner called", _pct(acc["winner"]))
        a2.metric("Podium hit rate", _pct(acc["podium"]))
        a3.metric("Finish within ±3", _pct(acc["within3"]))
        a4.metric("Exact position", _pct(acc["exact"]))
        st.caption(
            f"Measured over the last {acc['races']} completed races, comparing the "
            "model's predicted finishing order to the actual classification. Each race "
            "is predicted from prior results only (no hindsight). ‘Winner called’ is "
            "how often the top pick won; ‘podium hit rate’ is the average share of the "
            "predicted top three that finished on the podium; ‘within ±3’ is the share "
            "of drivers who finished within three places of their predicted spot.")

# Validation & calibration — walk-forward scoring against a uniform baseline, plus a
# reliability curve showing whether the stated win probabilities match reality.
with st.expander("Validation & calibration (probability quality)"):
    val = _validation(int(season), cfg.seasons_back, len(results), float(cfg.tau),
                      "|".join(f"{k}:{getattr(cfg, k):.3f}" for k in calibration.WEIGHT_KEYS))
    if not val:
        st.caption("Not enough completed races yet to validate the probabilities.")
    else:
        m = val["metrics"]
        v1, v2, v3 = st.columns(3)
        v1.metric("Brier (win)", f"{m['brier']:.3f}",
                  delta=f"{m['brier'] - m['brier_uniform']:+.3f} vs uniform",
                  delta_color="inverse")
        v2.metric("Log-loss (win)", f"{m['logloss']:.3f}",
                  delta=f"{m['logloss'] - m['logloss_uniform']:+.3f} vs uniform",
                  delta_color="inverse")
        v3.metric("Top-1 hit rate", _pct(m["top1"]))
        st.caption(
            f"Walk-forward over the last {m['n_races']} races: each is predicted from "
            "prior results only, then scored on who actually won. Brier and log-loss "
            "are lower-is-better; the model beats a uniform guess by a skill score of "
            f"{m['skill']:.0%} (share of the uniform Brier removed).")

        rel = pd.DataFrame(val["reliability"])
        if not rel.empty:
            diag = pd.DataFrame({"x": [0.0, rel["mean_pred"].max()],
                                 "y": [0.0, rel["mean_pred"].max()]})
            line = (alt.Chart(diag).mark_line(strokeDash=[5, 5], color=_ORANGE)
                    .encode(x="x:Q", y="y:Q"))
            pts = (alt.Chart(rel).mark_circle(color=_BLUE).encode(
                x=alt.X("mean_pred:Q", title="Predicted win probability",
                        scale=alt.Scale(domain=[0, float(rel["mean_pred"].max()) * 1.1])),
                y=alt.Y("obs_freq:Q", title="Observed win frequency",
                        scale=alt.Scale(domain=[0, 1])),
                size=alt.Size("count:Q", title="predictions", legend=None),
                tooltip=[alt.Tooltip("mean_pred:Q", format=".2f", title="predicted"),
                         alt.Tooltip("obs_freq:Q", format=".2f", title="observed"),
                         "count:Q"]))
            st.altair_chart((line + pts).properties(height=300), use_container_width=True)
            st.caption(
                "Reliability diagram: every driver's win probability is binned, and "
                "the observed win rate in each bin (blue) is compared to the dashed "
                "diagonal of perfect calibration. Points on the line mean a stated "
                "20% chance happens about 20% of the time.")

# Transparency
with st.expander("Model component breakdown (per driver)"):
    comp = report.components
    cdf = pd.DataFrame({
        "Driver": [report.target.name_of(d) for d in report.target.drivers],
        "Team": [report.target.team_of(d) for d in report.target.drivers],
        "Elo": [comp["elo"][d] for d in report.target.drivers],
        "form_z": [comp["form_z"][d] for d in report.target.drivers],
        "track_z": [comp["track_z"][d] for d in report.target.drivers],
        "dev_z": [comp["dev_z"][d] for d in report.target.drivers],
        "quali_z": [comp["quali_z"][d] for d in report.target.drivers],
        "wet_z": [comp["wet_z"][d] for d in report.target.drivers],
        "θ (strength)": [comp["theta"][d] for d in report.target.drivers],
        "p_dnf": [comp["p_dnf"][d] for d in report.target.drivers],
    }).sort_values("θ (strength)", ascending=False).round(3)
    _ctable(cdf)
    st.caption("θ = Elo (logit) + w_form·form_z + w_track·track_z + w_dev·dev_z "
               "+ w_quali·quali_z + w_wet·wet_z (+ AI). quali_z is the qualifying/grid "
               "signal; wet_z is wet-weather skill, shown raw here but applied in "
               "proportion to the rain chance (so it is inert in the dry). The "
               "simulator samples finishing orders from a Plackett-Luce model over θ "
               "via the Gumbel-max method, with the temperature set by the "
               "regulations, the track's overtaking difficulty, and the weather.")

if report.ai.enabled and report.ai.rationale:
    with st.expander("AI adjustment rationale (open-source model)"):
        st.caption(f"Backend: {report.ai.backend} · "
                   f"{report.ai.news_used} headlines retrieved.")
        for d, why in report.ai.rationale.items():
            st.write(f"**{report.target.name_of(d)}** "
                     f"({report.ai.adjustments[d]:+.2f}): {why}")
elif use_ai and not report.ai.enabled:
    with st.expander("Why is the AI layer inactive?"):
        st.write(report.ai.status)
        st.markdown(
            "The AI layer needs an open-source model to talk to.\n\n"
            "Running locally, the launcher handles this for you: it installs Ollama "
            "and pulls Gemma 4. To set it up by hand, install Ollama from "
            "`https://ollama.com`, run `ollama pull gemma4:e4b`, then start the app "
            "again.\n\n"
            "On a shared deployment like Streamlit Cloud there's no local model to "
            "run, so the owner has to point it at a hosted open-source endpoint "
            "through the `F1_AI_BASE_URL`, `F1_AI_MODEL`, and `F1_AI_API_KEY` "
            "secrets. Without that, the app just runs the statistical model, which "
            "is what produces the table above anyway.")

with st.expander("How this works (methodology summary)"):
    st.markdown(
        "The prediction is built from a few layers stacked on top of each other. "
        "A multiplayer Elo rating tracks how strong each driver-and-car pairing is, "
        "updated race by race from Jolpica-F1 results. Around that sit a handful of "
        "features: recent form (the last few finishes, which you can read straight "
        "off the table), how well a driver tends to go at this particular circuit, "
        "each team's development trend over the season, and a shrunk estimate of how "
        "often they fail to finish, counting every retirement (mechanical failures, "
        "accidents, and collisions).\n\n"
        "Two of those layers come straight from the videos this was based on. "
        "Qualifying matters a lot: if the grid for the race is known it goes in "
        "directly, and if it isn't yet, each driver's recent qualifying pace stands "
        "in for it. And every track has its own overtaking character, measured from "
        "how much cars actually move between the grid and the flag there. Somewhere "
        "like Monaco the order barely changes, so the model turns the race "
        "randomness down and the grid largely decides the result; somewhere like "
        "Bahrain it turns it up.\n\n"
        "Weather works the same way. The app pulls the race-day forecast from "
        "Open-Meteo (free, no key); rain is an equalizer, so a wet forecast raises "
        "the randomness and gives a bump to drivers with a strong wet-weather "
        "record, both scaled by the rain chance so a dry day changes nothing.\n\n"
        "Reset years (2014, 2017, 2022, 2026) get special treatment, since the "
        "order tends to reshuffle: the model leans less on old form and adds more "
        "randomness. To turn all of that into probabilities, the simulator runs "
        "thousands of races, sampling finishing orders from a Plackett-Luce model "
        "with a separate layer for retirements.\n\n"
        "There's also an optional AI layer (Gemma 4, run locally) that reads recent "
        "F1 headlines and nudges each driver by at most "
        f"±{config.DEFAULT.ai_max_adjustment} in the rating, so news can inform a "
        "prediction without ever taking it over.\n\n"
        "The full derivation, references, and backtest are in "
        "`docs/METHODOLOGY.md`.")

with st.expander("Acknowledgements & sources"):
    st.markdown(
        "This project stands on a lot of freely shared work. With thanks to:\n\n"
        "**Inspiration**\n"
        "- Apex Data — *Building a Machine Learning Model to Predict Formula 1 Race "
        "Winners*, which framed qualifying performance and race conditions as the "
        "core inputs.\n"
        "- Mariana Antaya — *Let's build a Machine Learning Model to Predict the "
        "Winner of the F1 Monaco Grand Prix*, for the track-specific angle.\n\n"
        "**Data**\n"
        "- Jolpica-F1, the community-run successor to the Ergast API, for all the "
        "historical results and schedules.\n"
        "- Open-Meteo, for the free, no-key weather forecasts and archive.\n\n"
        "**Libraries**\n"
        "- FastF1 by theOehrly, the access layer for F1 timing and results.\n"
        "- Streamlit, pandas, and NumPy, which the app and model are built on.\n\n"
        "**Methods and papers**\n"
        "- Luce (1959) and Plackett (1975) for the ranking model; Elo (1978) for the "
        "rating system; Gumbel-max sampling as set out by Maddison, Tarlow and Minka "
        "(2014); and Box (1979) on useful-but-wrong models.\n\n"
        "Full citations and licensing are in `docs/DATA_SOURCES.md` and "
        "`docs/METHODOLOGY.md`.")

st.caption("Data: Jolpica-F1 (successor to Ergast). Forecasts are probabilistic.")
