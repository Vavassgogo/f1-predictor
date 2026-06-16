# Architecture

## Overview

The app is a thin Streamlit UI sitting on top of a pure-Python prediction engine.
The engine has no UI dependencies, so it can be tested on its own. The UI just
loads data, calls one function to run the pipeline, and draws the result.

```
                         ┌──────────────────────────────┐
                         │          app.py (UI)          │
                         │  Streamlit · controls · render │
                         └───────────────┬───────────────┘
                                         │ build_prediction(...)
                         ┌───────────────▼───────────────┐
                         │        src/predict.py          │
                         │     pipeline orchestrator      │
                         └───┬───────┬───────┬───────┬────┘
            ┌────────────────┘       │       │       └────────────────┐
            ▼                        ▼       ▼                        ▼
   ┌──────────────────┐   ┌──────────────┐ ┌──────────────┐  ┌────────────────┐
   │ src/data_loader  │   │ src/features │ │ src/ratings  │  │ src/regulations│
   │ Jolpica-F1 +     │   │ form, track, │ │ Elo backbone │  │ regime weights │
   │ offline fallback │   │ DNF rates    │ │ + θ assembly │  │ + τ inflation  │
   └──────────────────┘   └──────────────┘ └──────────────┘  └────────────────┘
                                         │
                              ┌──────────▼──────────┐     ┌──────────────────┐
                              │   src/simulator.py   │◄────│  src/ai_layer.py │
                              │ Monte Carlo (PL via  │     │ open-source LLM   │
                              │ Gumbel-max) + DNF    │     │ + news retrieval  │
                              └──────────────────────┘     └──────────────────┘
```

## Data flow

1. Load (`data_loader.load_all`): pull recent seasons' results and the next race
   target from Jolpica-F1 through FastF1, falling back to the bundled sample if
   anything fails. The output is one normalised long table that keeps readable
   identity:
   `season | round | circuit_id | driver | driver_name | constructor | position | mechanical_dnf`.
2. Rate (`ratings.compute_elo`): walk the history in order, produce an Elo rating
   per driver, and convert it to logit units.
3. Build features (`features.*`): recency-weighted form (the last five results are
   kept for display), circuit affinity, the constructor development trend, the
   qualifying / grid signal, and shrunk DNF rates for the field that's racing.
4. Set the temperature: the regulation regime (`regulations`) down-weights
   pre-reset history and inflates `τ`, while the track's overtaking difficulty
   (`tracks`) and the race-day weather (`weather`) each multiply `τ` again, so the
   grid order sticks where passing is hard and the field spreads out in the wet.
5. Optionally augment (`ai_layer.augment`): a bounded qualitative `Δθ` from an
   open-source model (Ollama by default), grounded on retrieved F1 headlines, plus
   a per-team note on upgrade adaptation.
6. Assemble θ (`ratings.assemble_theta`): combine every layer in logit units.
7. Simulate (`simulator.simulate_race`): Monte Carlo finishing orders, then the
   outcome probabilities and the position-distribution matrix.
8. Render: `app.py` draws the table, the bar charts, the component breakdown, the
   regime banner, and the AI rationale if it ran.

## Module responsibilities

| Module | Responsibility | Pure? |
|--------|----------------|:-----:|
| `config.py` | All hyperparameters and paths | yes |
| `data_loader.py` | Ingestion + normalisation + offline fallback | I/O |
| `features.py` | Form, circuit affinity, development, qualifying, DNF rates | yes |
| `ratings.py` | Elo, Elo→logit, θ assembly | yes |
| `regulations.py` | Regime detection, weights, τ inflation | yes |
| `tracks.py` | Per-circuit overtaking difficulty, τ multiplier | yes |
| `weather.py` | Open-Meteo forecast, wet-skill, weather τ multiplier | partial (network) |
| `ai_layer.py` | Open-source AI augmentation + news retrieval | I/O |
| `simulator.py` | Monte Carlo PL + DNF, aggregation | yes |
| `predict.py` | Orchestration → `PredictionReport` | mixed |
| `app.py` | Streamlit UI only | UI |

"Pure" modules are deterministic given inputs and covered by unit tests. I/O is
isolated to `data_loader` and `ai_layer`, so the engine is testable offline.

## Design decisions

There's a clean split between the engine and the UI. `build_prediction` is the
only entry point the UI needs, and the same function drives the backtest, so the
code that gets validated is the code that ships.

Everything works in logit units. Each strength contribution is additive in
log-odds, which is what keeps the Elo backbone, the features, and the ranking
model consistent with each other.

The Monte Carlo is vectorised. The whole `N×D` simulation is NumPy array
arithmetic with no Python loop over the simulations, so 20,000 iterations over a
20-car field finish in well under a second.

It also degrades gracefully: a network problem never crashes the app, it just
drops to the clearly labelled offline sample so anyone can still run it. And both
FastF1's on-disk cache and a Streamlit `@st.cache_data` layer cut down on repeat
API calls and keep it within Jolpica-F1's rate limits.

## Performance and limits

- Jolpica-F1 unauthenticated rate limit applies; FastF1 caches to
  `.fastf1_cache/`. Keep `seasons_back` modest (default 4) for fast cold starts.
- Monte Carlo cost is `O(N · D log D)`; default `N = 20 000` is ample for stable
  win probabilities to ~0.3% standard error.
