# Architecture

## Overview

The system is a thin Streamlit UI over a pure-Python prediction engine. The
engine has no UI dependencies and is fully testable in isolation; the UI only
loads data, calls one orchestration function, and renders the result.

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

1. **Load** (`data_loader.load_all`) — pull recent seasons' results and the next
   race target from Jolpica-F1 via FastF1; on any failure, fall back to the
   bundled sample. Output is one normalised long table carrying readable identity:
   `season | round | circuit_id | driver | driver_name | constructor | position | mechanical_dnf`.
2. **Rate** (`ratings.compute_elo`) — walk the history chronologically, produce
   an Elo rating per driver, convert to logit units.
3. **Engineer features** (`features.*`) — recency-weighted form (last-five
   results retained for display), circuit affinity, constructor development
   trend, and shrunk DNF rates for the target field.
4. **Apply regime** (`regulations`) — down-weight pre-reset history; compute the
   `τ` multiplier for the target season.
5. **(Optional) augment** (`ai_layer.augment`) — bounded qualitative `Δθ` from an
   open-source model (Ollama by default) grounded on retrieved F1 headlines, plus
   a per-team upgrade-adaptation note.
6. **Assemble θ** (`ratings.assemble_theta`) — combine all layers in logit units.
7. **Simulate** (`simulator.simulate_race`) — Monte Carlo finishing orders →
   outcome probabilities and the position-distribution matrix.
8. **Render** — `app.py` displays the table, bar charts, component breakdown,
   regime banner, and (if used) AI rationale.

## Module responsibilities

| Module | Responsibility | Pure? |
|--------|----------------|:-----:|
| `config.py` | All hyperparameters and paths | yes |
| `data_loader.py` | Ingestion + normalisation + offline fallback | I/O |
| `features.py` | Form, circuit affinity, development, DNF rates | yes |
| `ratings.py` | Elo, Elo→logit, θ assembly | yes |
| `regulations.py` | Regime detection, weights, τ inflation | yes |
| `ai_layer.py` | Open-source AI augmentation + news retrieval | I/O |
| `simulator.py` | Monte Carlo PL + DNF, aggregation | yes |
| `predict.py` | Orchestration → `PredictionReport` | mixed |
| `app.py` | Streamlit UI only | UI |

"Pure" modules are deterministic given inputs and covered by unit tests. I/O is
isolated to `data_loader` and `ai_layer`, so the engine is testable offline.

## Design decisions

- **Engine/UI separation** — `build_prediction` is the only entry point the UI
  needs; the same function drives the backtest, guaranteeing the validated code
  path is the deployed one.
- **Logit units everywhere** — every strength contribution is additive in
  log-odds, which keeps the Elo backbone, the features, and the ranking model
  mathematically consistent.
- **Vectorised Monte Carlo** — the whole `N×D` simulation is NumPy array
  arithmetic (no Python loop over simulations), so 20 000 iterations over a
  20-car field run in well under a second.
- **Graceful degradation** — the app never hard-fails on network issues; it
  drops to a clearly-labelled offline sample so a portfolio reviewer can always
  run it.
- **Caching** — FastF1's on-disk cache plus a Streamlit `@st.cache_data` layer
  avoid repeated API calls and respect Jolpica-F1 rate limits.

## Performance and limits

- Jolpica-F1 unauthenticated rate limit applies; FastF1 caches to
  `.fastf1_cache/`. Keep `seasons_back` modest (default 4) for fast cold starts.
- Monte Carlo cost is `O(N · D log D)`; default `N = 20 000` is ample for stable
  win probabilities to ~0.3% standard error.
