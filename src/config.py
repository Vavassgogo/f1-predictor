"""
Central configuration.

All model hyperparameters live here so they can be inspected, version-controlled
and overridden from the UI without editing logic. Defaults were chosen from the
backtest in tests/test_model.py (see METHODOLOGY.md, "Calibration").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".fastf1_cache"
SAMPLE_DATA = ROOT / "data" / "sample_results.csv"

JOLPICA_BASE = "http://api.jolpi.ca/ergast/f1"


@dataclass
class ModelConfig:
    # Elo backbone
    elo_k: float = 24.0
    elo_base: float = 1500.0
    elo_season_regression: float = 0.30   # pull toward mean between seasons

    # Feature windows
    form_half_life: float = 4.0           # races
    form_window: int = 8
    track_min_samples: int = 2
    dnf_window: int = 16
    dnf_prior_rate: float = 0.10          # baseline retirement rate (all causes)
    dnf_prior_strength: float = 10.0

    # Strength assembly weights (logit per std-dev)
    w_form: float = 0.35
    w_track: float = 0.25
    w_dev: float = 0.20                   # constructor development / upgrade adaptation
    w_quali: float = 0.45                 # qualifying / grid position (a top predictor)

    # Qualifying feature
    quali_window: int = 6                 # recent races for the quali-pace fallback

    # Track overtaking difficulty -> simulation-temperature modulation.
    # Measured from history as how much positions shuffle from grid to flag at a
    # circuit. Hard-to-overtake tracks (Monaco) compress that, so the grid order
    # largely sticks: tau is scaled down there and up where passing is easy.
    overtaking_beta: float = 0.16         # sensitivity of tau to the shuffle score
    overtaking_tau_lo: float = 0.70       # min tau multiplier (hardest tracks)
    overtaking_tau_hi: float = 1.30       # max tau multiplier (easiest tracks)
    overtaking_prior_races: float = 4.0   # shrinkage toward the curated prior

    # Weather (Open-Meteo forecast, no API key). Rain widens the field and rewards
    # wet-weather specialists, both scaled by the forecast wet probability.
    w_wet: float = 0.40                   # wet-skill weight at full wet probability
    weather_tau_max_boost: float = 0.35   # max tau increase at a fully wet forecast
    wet_min_samples: int = 3              # wet races needed before trusting wet-skill
    wet_prior_races: float = 4.0          # shrinkage on the wet-skill estimate

    # Simulator
    tau: float = 1.30                     # base temperature
    n_sims: int = 20_000

    # Starting-grid (qualifying) projection: predicts the grid from one-lap pace
    # (Elo + form + recent qualifying pace), not the actual grid. Lower temperature
    # because qualifying is more deterministic than a race, and near-zero DNF.
    grid_w_quali: float = 0.70            # qualifying-pace weight for the grid model
    grid_tau: float = 0.85
    grid_dnf: float = 0.01

    # Sprint projection: a third-distance race, so the grid sticks more (lower tau)
    # and there are fewer retirements than a full grand prix.
    sprint_tau_factor: float = 0.82
    sprint_dnf_factor: float = 0.55

    # History depth used to build ratings
    seasons_back: int = 4

    # AI layer (open-source model via any OpenAI-compatible endpoint).
    # Defaults target a local Ollama server running Google's Gemma 4; no API key,
    # nothing leaves the machine. The one-click launcher installs Ollama and pulls
    # this model automatically. Override with the F1_AI_* environment variables.
    ai_max_adjustment: float = 0.40       # |Delta theta| cap, logit units
    ai_base_url: str = "http://localhost:11434/v1"   # Ollama default
    ai_model: str = "gemma4:e4b"          # Gemma 4 (open-weight, Apache-2.0)
    ai_news_items: int = 12               # recent headlines retrieved for grounding


DEFAULT = ModelConfig()
