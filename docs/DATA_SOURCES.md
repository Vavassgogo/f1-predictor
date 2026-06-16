# Data sources, licensing and citations

## Primary data API — Jolpica-F1

All live historical results, schedules and standings are obtained from the
**Jolpica-F1 API**, the community-maintained, open-source successor to the
Ergast Motor Racing Database. Ergast was shut down at the end of the 2024
season; Jolpica-F1 provides drop-in-compatible endpoints and covers every
season from 1950 to the present.

- API root: `http://api.jolpi.ca/ergast/f1/`
- Project: https://github.com/jolpica/jolpica-f1
- Docs: https://github.com/jolpica/jolpica-f1/blob/main/docs/README.md
- Access: free, no authentication. An unauthenticated rate limit applies
  (on the order of a few hundred requests per hour); this project relies on
  FastF1's caching and on its own `@st.cache_data` layer to stay well within it.
- Licence: Apache-2.0 (code). Data is provided for non-commercial use; this
  project is non-commercial and educational.

If you use Jolpica-F1 at any scale, consider supporting their hosting costs —
the maintainers run it as a volunteer, donation-funded project.

## Access library — FastF1

Data is reached through **FastF1** (v3.7+), whose `ergast` interface now sources
from Jolpica-F1 transparently while preserving the legacy module names for
backwards compatibility. FastF1 also handles on-disk caching and rate-limit
enforcement.

- Project: https://github.com/theOehrly/Fast-F1
- Jolpica interface docs: https://docs.fastf1.dev/api_reference/jolpica.html
- Licence: MIT.

FastF1 additionally exposes session telemetry (lap times, car data); this
project does not yet use it (see METHODOLOGY §9, future work).

## 2026 technical regulations — domain references

The regulation-regime layer (`src/regulations.py`) treats 2026 as a dual reset.
The relevant facts — paraphrased from the sources below — are:

- 2026 introduces a new power-unit formula and a new aerodynamic concept
  simultaneously, the first such combined overhaul in over a decade, resetting
  the competitive order.
- Power unit: the 1.6 L V6 turbo ICE is retained, the MGU-H is removed, and the
  MGU-K electrical output rises substantially (to roughly 350 kW), giving an
  approximately even split between combustion and electrical power, on fully
  sustainable fuel.
- Aerodynamics: movable front and rear wings ("active aero") replace DRS, with
  distinct straight-line low-drag and cornering high-downforce modes; cars are
  smaller and lighter (shorter wheelbase, reduced width and weight, narrower
  tyres), and the underfloor Venturi tunnels are removed.

Sources:

- FIA / Formula 1, "2026 regulations explained" and terminology updates,
  formula1.com and corp.formula1.com (Dec 2025 – Jan 2026).
- McLaren Racing, "Explaining F1's new 2026 regulations" (Jan 2026).
- Secondary explainers (GPFans, Sportskeeda) used only for cross-checking the
  numerical figures above.

These are cited for the regulation *context* only; no third-party text is
reproduced.

## Driver and team identity

The Jolpica-F1 results include each driver's given and family names and their
constructor. The loader (`src/data_loader.py`) retains these so every prediction
is labelled with a real name and team rather than an opaque identifier. The
offline sample uses clearly-synthetic placeholder names and team names.

## Open-source AI layer and news retrieval

The optional augmentation layer (`src/ai_layer.py`) uses an **open-source LLM**
served through any OpenAI-compatible endpoint:

- **Ollama** (default) — a local runtime for open-weight models, installed and
  started automatically by the launcher. No key, nothing leaves the machine.
  Project: https://ollama.com
- Open-weight model **Gemma 4** (Google DeepMind, Apache-2.0), pulled
  automatically by the launcher. Gemma: https://deepmind.google/models/gemma/
- The generic **`openai`** Python client is used only as an OpenAI-compatible
  transport; no OpenAI account is required for a local server.

To ground the model on current information (a local model has a training
cut-off), the layer retrieves recent F1 headlines at run time from a public RSS
feed (Autosport / Motorsport / PlanetF1 are tried in order). Only headline text
is used as transient grounding context; no article text is stored or reproduced.

## Inspirations

The project sits in the lineage of open F1 analytics built on Ergast/FastF1 —
Elo-style driver trackers, fantasy-tipping tools, and lap-time analysis
notebooks. The modelling here (Plackett-Luce finishing-order model sampled by the
Gumbel-max method, with a regime-aware Monte Carlo temperature and an Elo
backbone calibrated to be consistent with that ranking model) and all code are
original to this project. Academic references for the statistical methods are
listed in `docs/METHODOLOGY.md §11`.

## Reproducibility note

The bundled `data/sample_results.csv` uses the **real 2026 F1 grid** (all 22
drivers and 11 constructors) with **synthetic results**: finishing orders are
generated from the project's own strength-plus-Gumbel model (fixed seed) so the
offline demo and the backtest are self-consistent. The drivers and teams are
real; the per-race results are not historical fact and must not be read as such.
