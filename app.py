"""
F1 race-prediction dashboard (Streamlit).

Launch path (<= 3 clicks): double-click run.command / run.sh / run.bat -> the
browser opens -> the next race is predicted automatically on load. You can also
pick any other race from the calendar in the sidebar.
"""

from __future__ import annotations

import datetime as dt
import os

import pandas as pd
import streamlit as st

from src import config, data_loader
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
def _live_schedule(season: int):
    """Cached live calendar; returns None on any failure."""
    try:
        return data_loader.get_schedule(season)
    except Exception:
        return None


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _recent_str(xs) -> str:
    return " · ".join(str(x) for x in xs) if xs else "—"


# --------------------------------------------------------------------------- #
# Sidebar — race selection (primary) + advanced controls (optional)
# --------------------------------------------------------------------------- #
cfg = config.ModelConfig()

with st.sidebar:
    st.header("Race")
    season = st.number_input(
        "Season", min_value=2018, max_value=CURRENT_SEASON_DEFAULT + 1,
        value=CURRENT_SEASON_DEFAULT, step=1,
        help="Which season's calendar to pick a race from. The current season "
             "includes upcoming races; past seasons let you see what the model "
             "would have predicted for races that already happened.")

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
                             help="✓ = already happened (predicted from prior "
                                  "history only). → = upcoming (uses all results "
                                  "so far).")
    sel = round_to_race[sel_round]

    use_ai = True
    with st.expander("Advanced (optional)", expanded=False):
        st.caption("Defaults are calibrated and regulation-aware. Leave as-is for "
                   "an automatic prediction.")
        use_ai = st.toggle("Open-source AI news layer", value=True,
                           help="Uses local Gemma 4 via Ollama (auto-installed by "
                                "the launcher) plus retrieved F1 headlines.")
        cfg.tau = st.slider("Race randomness τ (base)", 0.6, 2.5, config.DEFAULT.tau, 0.05)
        cfg.w_form = st.slider("Recent-form weight", 0.0, 1.0, config.DEFAULT.w_form, 0.05)
        cfg.w_track = st.slider("Circuit-affinity weight", 0.0, 1.0, config.DEFAULT.w_track, 0.05)
        cfg.w_dev = st.slider("Team-development weight", 0.0, 1.0, config.DEFAULT.w_dev, 0.05)
        cfg.n_sims = st.select_slider("Monte Carlo iterations",
                                      options=[5000, 10000, 20000, 50000],
                                      value=config.DEFAULT.n_sims)

    st.divider()
    st.subheader("Status")
    if offline:
        st.warning("Offline — 2026 grid sample")
    else:
        st.success(f"Live · Jolpica-F1 · {len(results)} results")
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

st.title("🏁 Formula 1 Race Predictor")

# Transparency: if live but the selected season has no loaded results, the grid
# and form come from an earlier season (e.g. the data source hasn't published the
# current season yet, or it was dropped by rate limiting on a cold fetch).
if not offline and not results.empty:
    latest_loaded = int(results["season"].max())
    if latest_loaded < int(season):
        with st.container(border=True):
            st.warning(
                f"**No {int(season)} results have loaded**, so this prediction "
                f"uses the **{latest_loaded}** grid and form. If {int(season)} "
                "races have already happened, the data source may be rate-limiting "
                "the cold fetch or lagging behind. Click **Refresh data** in the "
                "sidebar to retry (it re-fetches the current season first).")

if offline:
    with st.container(border=True):
        st.warning("**Running on the offline sample (real 2026 grid, synthetic "
                   "results).** Live results from Jolpica-F1 could not be loaded, "
                   "so drivers/teams are the real line-up but the finishing data "
                   "is generated, not historical.")
        st.caption(f"Reason live data was unavailable: `{reason}`")
        st.markdown(
            "**How to get live data:** ensure you have internet access and that "
            "`api.jolpi.ca` is reachable (no VPN/firewall blocking it), then press "
            "the button below. First live load fetches several seasons and can take "
            "a minute. If it keeps failing, the most common causes are a blocked "
            "network, a temporary Jolpica outage, or a stale cache "
            "(delete the `.fastf1_cache` folder).")
        if st.button("🔄 Retry live data"):
            st.cache_data.clear()
            st.rerun()

if not target.drivers:
    st.error("No prior results exist before this race, so there is nothing to "
             "build a prediction from. Pick a later race in the season.")
    st.stop()

with st.spinner("Running prediction…"):
    report = build_prediction(int(season), cfg=cfg, use_ai=use_ai,
                              results=history, target=target, offline=offline)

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
            "(new power unit + active aerodynamics). Prior-season form is "
            f"down-weighted and race randomness inflated (τ = {report.tau_used:.2f}, "
            f"×{report.regime.tau_multiplier:.2f}). Treat early-season predictions "
            "as high-variance.")

# Prediction table
df = pd.DataFrame(report.table)
df_display = df.assign(
    Driver=df["driver_name"], Team=df["team"],
    Recent=df["recent"].map(_recent_str),
    Win=df["p_win"].map(_pct), Podium=df["p_podium"].map(_pct),
    Points=df["p_points"].map(_pct), DNF=df["p_dnf"].map(_pct),
    **{"E[pos]": df["exp_position"].round(1)},
).rename(columns={"rank": "#"})[
    ["#", "Driver", "Team", "Recent", "Win", "Podium", "Points", "DNF", "E[pos]"]]

st.markdown("#### Predicted outcome probabilities")
st.caption("‘Recent’ = last five finishing positions, most recent first.")
st.dataframe(df_display, hide_index=True, width="stretch",
             height=min(38 * len(df) + 38, 820))

# Charts labelled by driver name
chart_df = df.head(12).copy()
chart_df["label"] = chart_df["driver_name"] + " (" + chart_df["team"].str.slice(0, 12) + ")"
left, right = st.columns(2)
with left:
    st.markdown("#### Win probability")
    st.bar_chart(chart_df.set_index("label")["p_win"], height=360, horizontal=True)
with right:
    st.markdown("#### Podium probability")
    st.bar_chart(chart_df.set_index("label")["p_podium"], height=360, horizontal=True)

# Team development & adaptation
st.markdown("#### Team development & upgrade adaptation")
st.caption("‘Dev trend’ is measured from history: how a team’s finishing "
           "positions move from the start to the end of a season (＋ = develops "
           "well / adapts to upgrades). AI note is qualitative if a model is active.")
team_rows = {}
for d in report.target.drivers:
    team = report.target.team_of(d)
    if team and team not in team_rows:
        team_rows[team] = report.components["dev_z"].get(d, 0.0)
tdf = pd.DataFrame(
    [{"Team": t, "Dev trend": round(v, 2),
      "AI note": report.ai.team_adaptation.get(t, "")} for t, v in team_rows.items()]
).sort_values("Dev trend", ascending=False)
st.dataframe(tdf, hide_index=True, width="stretch")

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
        "θ (strength)": [comp["theta"][d] for d in report.target.drivers],
        "p_dnf": [comp["p_dnf"][d] for d in report.target.drivers],
    }).sort_values("θ (strength)", ascending=False)
    st.dataframe(cdf, hide_index=True, width="stretch")
    st.caption("θ = Elo (logit) + w_form·form_z + w_track·track_z + w_dev·dev_z "
               "(+ AI). The simulator samples finishing orders from a "
               "Plackett-Luce model over θ via the Gumbel-max method.")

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
            "The AI layer needs an open-source model endpoint.\n\n"
            "- **Running locally:** the one-click launcher installs **Ollama** and "
            "pulls **Gemma 4** automatically. To do it by hand: install Ollama "
            "(`https://ollama.com`), run `ollama pull gemma4:e4b`, then re-run.\n"
            "- **On a deployed/shared instance** (e.g. Streamlit Cloud), a local "
            "model can't run; the app owner can point it at a hosted open-source "
            "endpoint by setting `F1_AI_BASE_URL`, `F1_AI_MODEL` and "
            "`F1_AI_API_KEY` (in Streamlit secrets). Otherwise the statistical "
            "model is used, which is fully functional on its own.")

with st.expander("How this works (methodology summary)"):
    st.markdown(
        "- **Ratings** — a multiplayer Elo backbone captures combined driver+car "
        "strength, updated race-by-race from Jolpica-F1 results.\n"
        "- **Features** — recency-weighted form (last results explicit in the "
        "table), circuit affinity, **team development trend**, and Beta-Binomial "
        "shrunk reliability (DNF) rates.\n"
        "- **Regulations** — reset years (2014/2017/2022/2026) down-weight prior "
        "form and inflate race randomness automatically.\n"
        "- **Simulator** — a Monte Carlo over a Plackett-Luce ranking model "
        "(Gumbel-max sampling) plus an independent DNF layer.\n"
        "- **AI layer** — **Gemma 4** (open-weight) run locally via Ollama, "
        "grounded on retrieved F1 headlines; bounded ±"
        f"{config.DEFAULT.ai_max_adjustment} logits per driver.\n\n"
        "Full derivation, citations and backtest: `docs/METHODOLOGY.md`.")

st.caption("Data: Jolpica-F1 (successor to Ergast). Forecasts are probabilistic.")
