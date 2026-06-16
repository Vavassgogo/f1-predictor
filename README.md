# F1 Race Predictor

A probabilistic forecaster for upcoming Formula 1 races. It ingests historical
results, rates drivers with a multiplayer Elo system, builds a strength model,
and runs a Monte Carlo race simulation to produce win / podium / points / DNF
probabilities for the next unraced event on the calendar. An optional AI layer
can fold in recent news and regulation context as a bounded adjustment.

Built as an independent project. The modelling rationale, derivations, and
validation are documented in `docs/`.

## Deploy it online (share with friends)

This app runs free on **Streamlit Community Cloud**, giving a public
`*.streamlit.app` URL anyone can open in a browser. See **`DEPLOY.md`** for the
full walkthrough: push to GitHub → connect on share.streamlit.io → share the URL.
Note that the local Ollama + Gemma 4 AI layer can't run in the cloud, so the
deployed app uses the statistical model on live data (fully functional); the AI
layer can optionally be re-enabled via a hosted endpoint in Streamlit secrets.

---

## Quickstart (≤3 clicks)

No command line required.

| Platform | Action |
|----------|--------|
| **Windows** | Double-click `run.bat` |
| **macOS**   | Double-click `run.command` (first time: right-click → Open, to clear Gatekeeper) |
| **Linux**   | Run `./run.sh` |

On first launch the script creates a local virtual environment, installs
dependencies, and sets up the local AI model — it installs Ollama and pulls
**Gemma 4** automatically (one-time, a few minutes; needs internet). Every launch
after that goes straight to the app. Your browser opens automatically and the next
race is predicted on load — zero further clicks needed.

**Prerequisite:** Python 3.10+ installed and on PATH
(https://www.python.org/downloads/). This is the only manual setup. (On macOS,
automatic Ollama install uses Homebrew if present; otherwise the app still runs
and only the AI layer is skipped.)

---

## What it does

- Pulls historical F1 results via **FastF1** (which sources from **Jolpica-F1**,
  the successor to the now-retired Ergast API). No API key, free, rate-limited.
  Every output is labelled with the driver's **full name and team**, not a code.
- Rates drivers with a **round-robin multiplayer Elo** backbone, with
  between-season regression to the mean.
- Assembles a per-driver **strength score** (θ) from Elo + recent form (EWMA of
  finishing position) + track affinity + a **constructor-development trend**
  (how well a team adapts its package across a season), all in logit units.
- Surfaces each driver's **last five finishing positions** verbatim, so recent
  form is explicit rather than buried in a single number.
- Simulates the race **N times** (default 20,000) with a **Plackett-Luce**
  finishing-order model sampled via the **Gumbel-max trick**, plus an independent
  **Bernoulli DNF** layer for mechanical retirements.
- Aggregates the simulations into win / podium / points / DNF probabilities and
  an expected finishing position per driver.
- Detects **regulation-reset seasons** (2014, 2017, 2022, **2026**) and widens
  the simulation's randomness (temperature τ) while down-weighting prior-season
  form, because resets compress and reshuffle the field.
- Runs **fully automatically**: it picks the next race, sets a
  regulation-aware τ, and predicts on load. Every tunable parameter lives in an
  optional, collapsed "Advanced" panel — touch nothing for a valid prediction.

### 2026 note

2026 is a combined power-unit **and** aerodynamic reset — the first dual overhaul
in roughly a decade. Prior-season form is a weaker predictor across such a
discontinuity, so the model deliberately inflates τ at the season opener and
decays it back to baseline over the first several rounds. See
`docs/METHODOLOGY.md` § "Regulation regimes".

---

## AI layer — Gemma 4, automatic (no key)

An augmentation layer complements the statistical model with **Gemma 4** —
Google's open-weight, Apache-2.0 model — run locally through **Ollama**. No paid
API key is needed and nothing leaves your machine. **Setup is automatic:** the
one-click launcher installs Ollama, starts it, and pulls the model on first run.

Because a local model has a training cut-off, it is grounded on **retrieved
current information**: recent F1 news headlines (via RSS) plus the field's recent
results and measured team-development trends. It returns a **bounded** per-driver
adjustment to θ (hard-clamped to ±0.40 logits — it can nudge, never dominate), a
sourced rationale, and a short per-team read on how well each constructor has
adapted to recent upgrades. The layer auto-engages once the model is ready and
degrades silently to the statistical model otherwise.

Manual fallback (only if the automatic step is skipped): install Ollama from
`https://ollama.com`, run `ollama pull gemma4:e4b`, then relaunch. To use a
hosted open-source model instead (OpenRouter, Groq, Together, …), set
`F1_AI_BASE_URL`, `F1_AI_MODEL`, and `F1_AI_API_KEY` before launch.

---

## Choosing a race (and what "Season" means)

On load the app predicts the **next** race automatically — no input needed. To
predict a different one, use the two controls at the top of the sidebar:

- **Season** — which year's calendar you're choosing from. The current season
  includes upcoming races; a past season lets you see what the model *would have*
  predicted for races that already happened.
- **Which race?** — any round on that season's calendar. `✓` marks a race that has
  already happened; `→` marks an upcoming one.

When you pick a race that has **already happened**, the model is built using only
the rounds *before* it (no peeking at the result), so the prediction is a genuine,
leakage-free "what would it have said going in". Upcoming races use every result
so far.

---

## Offline / demo mode (and why you might see it)

The badge **"Offline — 2026 grid sample"** means the live data source could not be
reached, so the app fell back to `data/sample_results.csv`: the **real 2026 grid**
(all 22 drivers and 11 teams) with **synthetic, illustrative results**. The
drivers and teams are real; the finishing data is generated, not historical.

When this happens the app now shows the **exact reason** it couldn't load live
data, plus a **"Retry live data"** button. Common causes and fixes:

- **No network / blocked endpoint** — make sure you're online and that
  `api.jolpi.ca` isn't blocked by a VPN, firewall, or proxy, then click *Retry*.
- **`fastf1` not installed** — the launcher installs it into `.venv` on first run.
  If you started the app another way, run `pip install -r requirements.txt`.
- **Temporary Jolpica outage or rate limit** — wait a minute and click *Retry*.
- **Stale cache** — delete the `.fastf1_cache/` folder to force a clean refetch.

The first live load fetches several seasons and can take a minute; after that it's
cached.

---

## Project structure

```
f1-predictor/
├── app.py                  Streamlit UI (entry point)
├── run.bat / run.sh / run.command   One-click launchers
├── requirements.txt
├── src/
│   ├── config.py           All hyperparameters (ModelConfig dataclass)
│   ├── data_loader.py      FastF1/Jolpica ingestion (+ names/teams) → table
│   ├── ratings.py          Multiplayer Elo + Elo→logit scaling + θ assembly
│   ├── features.py         Form, track affinity, DNF, constructor development
│   ├── regulations.py      Regime detection + τ / form-weight adjustment
│   ├── simulator.py        Monte Carlo (Plackett-Luce + Gumbel-max + DNF)
│   ├── ai_layer.py         Open-source AI layer (Ollama default) + news RAG
│   └── predict.py          Orchestrator → PredictionReport
├── tests/
│   └── test_model.py       6 unit tests + walk-forward backtest harness
├── data/
│   └── sample_results.csv  Synthetic offline fallback (not real data)
└── docs/
    ├── METHODOLOGY.md      Model derivation, math, validation, references
    ├── ARCHITECTURE.md     System diagram, data flow, design decisions
    └── DATA_SOURCES.md     Data provenance, licensing, regulation citations
```

---

## Validation

Walk-forward backtest on the synthetic sample (22-car field, 10 scored races,
20-race warm-up; the full model includes the constructor-development term):

| Model | Top-1 | Brier | Log-loss |
|-------|-------|-------|----------|
| full | 0.100 | 0.918 | 2.682 |
| elo_only | 0.000 | 0.931 | 2.848 |
| uniform | 0.200 | 0.955 | 3.091 |

The full model improves both proper scoring rules (Brier, log-loss) over the
Elo-only and uniform baselines, with clear separation on each. Top-1 accuracy is
not informative at this scale (22-car field, n=10) and is reported rather than
relied upon. This validates the **pipeline**, not absolute real-world skill — the
results are synthetic. See `docs/METHODOLOGY.md` § "Calibration".

Run the tests:

```
python -m pytest tests/test_model.py -q      # unit tests
python -m tests.test_model                   # backtest harness
```

---

## Limitations

- Forecasts are probabilistic and for entertainment; F1 outcomes are
  high-variance and partially irreducible.
- The bundled sample data is synthetic. Real predictions require live data
  access on first run.
- Qualifying, weather, tyre strategy, and in-season car development are not
  modelled explicitly; their effects are absorbed implicitly through form and
  the simulation temperature.
- The AI layer's adjustment is intentionally bounded and is not a substitute for
  the statistical model.

---

## References

Full citation list (Luce 1959, Plackett 1975, Elo 1978, Yellott 1977,
Maddison–Tarlow–Minka 2014, Box 1979) and data-source licensing are in
`docs/METHODOLOGY.md` and `docs/DATA_SOURCES.md`.
