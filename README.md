# F1 Race Predictor

[![CI](https://github.com/vavassgogo/f1-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/vavassgogo/f1-predictor/actions/workflows/ci.yml)

A probabilistic forecaster for upcoming Formula 1 races. It pulls historical
results, rates every driver with a multiplayer Elo system, builds a strength
score for the whole grid, and then simulates the race a few thousand times to get
win, podium, points, and DNF probabilities for whatever race is next on the
calendar. There's also an optional AI layer that reads recent news and folds it in
as a small, capped adjustment.

The model fits its own free parameters to the data: the feature weights and the
simulator temperature are calibrated from recent finishing orders by maximum
likelihood (with a held-out check so the weights only change if they generalise),
and the app reports its own probability calibration — see "Validation" below.

It's an independent project. The maths and the reasoning behind each modelling
choice live in `docs/`.


## Run it online (to share with friends)

The app runs for free on Streamlit Community Cloud, which gives you a public
`*.streamlit.app` link anyone can open in a browser. `DEPLOY.md` has the full
walkthrough: push to GitHub, connect the repo on share.streamlit.io, share the
link. One caveat: the local Ollama + Gemma 4 AI layer can't run on Streamlit's
servers, so the deployed version uses the statistical model on live data. That's
the whole app apart from the news nudges, and you can switch the AI layer back on
in the cloud by pointing it at a hosted model (see `DEPLOY.md`).

---

## Quickstart

No command line needed.

| Platform | What to do |
|----------|------------|
| Windows | Double-click `run.bat` |
| macOS   | Double-click `run.command` (first time: right-click → Open, to clear Gatekeeper) |
| Linux   | Run `./run.sh` |

The first launch sets everything up: it builds a local virtual environment,
installs the dependencies, and gets the AI model ready by installing Ollama and
pulling Gemma 4. That part happens once, needs an internet connection, and takes a
few minutes. Every launch after that goes straight through: your browser opens and
the next race is already predicted by the time you look at it.

The one thing you need yourself is Python 3.10 or newer, on your PATH
(https://www.python.org/downloads/). On macOS the automatic Ollama install uses
Homebrew if you have it; if you don't, the app still runs and just skips the AI
layer.

---

## What it actually does

It reads historical F1 results through FastF1, which now sources from Jolpica-F1,
the community successor to the old Ergast API. That's free and needs no key.
Everything it shows is labelled with the driver's real name and team, not a code.

Each driver gets an Elo rating from a round-robin comparison against everyone
they've actually raced, with a regression toward the mean between seasons so a
strong year doesn't carry over untouched. That rating feeds a single strength
score per driver, built from Elo plus recent form (a weighted average of recent
finishes), how well they tend to go at this particular circuit, a development
trend that measures whether a team improves its car over the course of a season,
and qualifying. Qualifying carries real weight: if the grid for the race is known
(a completed race, or one where qualifying has already run) it goes straight in,
and if it isn't, each driver's recent qualifying pace stands in for it. The table
also lists each driver's last five finishes outright, so you can read the form
instead of trusting one number for it.

From those strengths the simulator runs the race 20,000 times by default.
Finishing orders come from a Plackett-Luce model sampled with the Gumbel-max
trick, and a separate coin-flip layer handles mechanical retirements. Averaging
over all those races gives the win, podium, points, and DNF probabilities and an
expected finishing position.

Each track also has its own overtaking character, and that changes the result.
The app measures, from history, how much cars actually move between the grid and
the finish at a circuit. Where they barely move (Monaco) the grid order mostly
survives, so it pulls the race randomness down and qualifying largely decides the
race; where they move a lot (Bahrain) it pushes the randomness up. Circuits the
data hasn't seen much of fall back to a curated overtaking table.

Weather is handled the same way. The app pulls the race-day forecast from
Open-Meteo (free, no API key) for the circuit's location and date. Rain is an
equalizer, so a wet forecast raises the race randomness and gives a bump to
drivers with a strong wet-weather record. Both effects scale with the rain chance,
so a dry forecast changes nothing, and if no forecast is available (a race beyond
the ~16-day horizon, or running offline) the race is simply treated as dry.

It also knows about regulation resets (2014, 2017, 2022, and 2026). The field
tends to reshuffle in those years, so the model widens the simulation's randomness
and trusts last season's form less.

You don't have to configure any of this. It picks the next race, sets a sensible
randomness level for the regulations, and predicts on load. Every knob is tucked
into an optional "Advanced" panel you can happily ignore.

The results are shown across three tabs. "Race result" is the full grand prix
prediction (win, podium, points, DNF). "Starting grid" projects qualifying from
one-lap pace alone (Elo, recent form, recent qualifying pace), without peeking at
the real grid, so it's a genuine forecast of pole, the front row, and Q3. "Sprint
race" applies the sprint format to the round: about a third of the distance, so the
grid sticks more and fewer cars retire, with points to the top eight.

### A note on 2026

2026 is an unusual one: a new power unit and a new aerodynamic package at the same
time, the first double reset in about a decade. Last year's form means less across
a change that big, so the model deliberately turns the randomness up at the season
opener and eases it back to normal over the first several rounds. There's more on
this in `docs/METHODOLOGY.md`.

---

## The AI layer (Gemma 4, no key)

The optional layer runs Gemma 4, Google's open-weight Apache-2.0 model, locally
through Ollama. Nothing leaves your machine and there's no paid key. The launcher
sets it up for you: it installs Ollama, starts it, and pulls the model on the
first run.

A local model has a training cut-off, so it doesn't know this week's news on its
own. To get around that, it's handed recent F1 headlines (via RSS) along with the
field's recent results and the team-development trends, and asked for a small
adjustment per driver. That adjustment is hard-capped at ±0.40 in logit terms, so
it can lean a prediction one way or the other but never take it over. It also
hands back a one-line reason per driver and a quick read on how each team is
adapting. If the model isn't there, the layer quietly steps aside and the
statistical model carries on.

If the automatic setup doesn't happen for some reason, you can do it by hand:
install Ollama from `https://ollama.com`, run `ollama pull gemma4:e4b`, and
relaunch. To use a hosted model instead (OpenRouter, Groq, Together, and so on),
set `F1_AI_BASE_URL`, `F1_AI_MODEL`, and `F1_AI_API_KEY` before launching.

---

## Picking a race, and what "Season" means

By default the app predicts the next race, so you don't have to do anything. If
you want a different one, there are two controls at the top of the sidebar.
"Season" is just which year's calendar you're choosing from: the current season
includes races that haven't happened yet, and an older season lets you go back and
see what the model would have said before a race that's already run. "Which race?"
is any round on that calendar; a tick means it has happened, an arrow means it's
still to come.

When you pick a race that's already run, the model only uses the rounds before it.
It doesn't peek at the result, so what you get is an honest version of what it
would have predicted going in. For an upcoming race it uses everything available
so far.

---

## Offline mode (and why you might land in it)

If the badge says "Offline — 2026 grid sample", the app couldn't reach the live
data and fell back to `data/sample_results.csv`. That file has the real 2026 grid
(all 22 drivers and 11 teams) but made-up results, so the drivers and teams are
genuine while the finishing data is only there to exercise the pipeline.

When it happens, the app shows the actual reason and a "Retry live data" button.
The usual culprits:

- You're offline, or something (a VPN, firewall, or proxy) is blocking
  `api.jolpi.ca`. Sort that out and hit Retry.
- `fastf1` isn't installed. The launcher puts it in `.venv` on the first run; if
  you started the app some other way, run `pip install -r requirements.txt`.
- Jolpica is briefly down or rate-limiting you. Wait a minute and Retry.
- The cache went stale. Delete the `.fastf1_cache/` folder and it'll refetch
  cleanly.

The first live load pulls a few seasons and takes about a minute; after that it's
cached.

---

## Project layout

```
f1-predictor/
├── app.py                  Streamlit UI (entry point)
├── run.bat / run.sh / run.command   One-click launchers
├── requirements.txt
├── src/
│   ├── config.py           Hyperparameters (the ModelConfig dataclass)
│   ├── data_loader.py      FastF1/Jolpica ingestion, with names and teams
│   ├── ratings.py          Multiplayer Elo, Elo-to-logit scaling, theta assembly
│   ├── features.py         Form, track affinity, DNF rate, constructor development
│   ├── regulations.py      Regime detection and the tau / form-weight adjustment
│   ├── tracks.py           Per-circuit overtaking difficulty (tau multiplier)
│   ├── weather.py          Open-Meteo forecast, wet-skill, weather tau multiplier
│   ├── simulator.py        Monte Carlo (Plackett-Luce + Gumbel-max + DNF)
│   ├── ai_layer.py         The open-source AI layer plus news retrieval
│   └── predict.py          Orchestrator that returns a PredictionReport
├── tests/
│   └── test_model.py       Unit tests plus a walk-forward backtest harness
├── data/
│   └── sample_results.csv  Synthetic offline fallback (not real data)
└── docs/
    ├── METHODOLOGY.md      Model derivation, maths, validation, references
    ├── ARCHITECTURE.md     System diagram, data flow, design decisions
    └── DATA_SOURCES.md     Data provenance, licensing, regulation citations
```

---

## How well does it work?

Walk-forward backtest on the synthetic sample (22-car field, 10 scored races after
a 20-race warm-up; the full model includes the development term):

| Model | Top-1 | Brier | Log-loss |
|-------|-------|-------|----------|
| full | 0.500 | 0.755 | 1.776 |
| elo_only | 0.300 | 0.882 | 2.457 |
| uniform | 0.200 | 0.955 | 3.091 |

On both proper scoring rules, Brier and log-loss, the full model beats the
Elo-only and uniform baselines, and the gap is clear in each case. Top-1 accuracy
isn't worth much here: with 22 cars and only 10 races it's mostly noise, so it's
reported but not leaned on. And to be clear, this checks that the pipeline works,
not real-world accuracy, because the data is synthetic. `docs/METHODOLOGY.md` has
the full write-up.

Run the tests:

```
python -m pytest tests/test_model.py -q      # unit tests
python -m tests.test_model                   # backtest harness
```

---

## What it doesn't do

These forecasts are probabilistic and meant for fun; F1 is genuinely
unpredictable, and some of that variance can't be modelled away. The bundled
sample is synthetic, so real predictions need live data on the first run. Tyre
strategy and mid-season upgrades aren't modelled directly; their effects only show
up indirectly, through form and the simulation's randomness. Qualifying and
weather are now in the model, but each has a caveat: for a race whose grid isn't
set yet it leans on recent qualifying pace, and the weather term needs a forecast
within the ~16-day horizon (and, for the wet-skill bump, a history of wet/dry
labels, which the synthetic sample carries but live history doesn't yet backfill).
And the AI adjustment is capped on purpose, so it stays a small input rather than a
replacement for the model.

---

## References

The full citation list (Luce 1959, Plackett 1975, Elo 1978, Yellott 1977,
Maddison-Tarlow-Minka 2014, Box 1979) and the data-source licensing are in
`docs/METHODOLOGY.md` and `docs/DATA_SOURCES.md`.

## Validation

The app does not just produce probabilities — it scores them. A walk-forward
backtest predicts each recent race from prior results only (no hindsight) and
measures:

- **Brier score and log-loss** on the win outcome, against a uniform baseline, so
  the model's edge is explicit (a *skill score* of `1 - Brier/Brier_uniform`).
- **Top-1 hit rate** — how often the favourite actually won.
- **A reliability diagram** — every driver's win probability is binned and the
  observed win frequency in each bin is plotted against the predicted probability.
  A calibrated model sits on the diagonal: a stated 20% chance happens ~20% of the
  time.

These appear in the app under "Validation & calibration (probability quality)" and
are computed from whatever data is loaded, so the same figures describe the
deployed model. The methodology is detailed in `docs/METHODOLOGY.md`.

## Tests

```
python -m pytest tests/ -q
```

The suite covers the statistical invariants (probability normalisation, strength
monotonicity, doubly-stochastic position matrix, DNF shrinkage), the
parameter-calibration math (it recovers a known temperature from simulated
orders), and the validation metrics. CI runs it on every push (Python 3.11 / 3.12).
