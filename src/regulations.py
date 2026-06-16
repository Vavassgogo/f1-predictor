"""
Regulation-regime handling.

A change of technical regulations partially or wholly invalidates prior-season
form: the competitive order resets. The model accounts for this in two ways:

    1. Pre-regime results are down-weighted when computing form/ratings
       (handled by the loader via `regime_weight`).
    2. The simulator temperature `tau` is inflated early in a new regime to
       reflect genuine uncertainty about the pecking order.

2026 is a *dual* reset: a new power-unit formula (MGU-H deleted, MGU-K raised
to 350 kW, ~50/50 ICE/electric split, fully sustainable fuel) and a new
aerodynamic concept (active front/rear wings replacing DRS, smaller and lighter
cars, Venturi tunnels removed). Official sources describe every team as
"starting from scratch", so early-2026 predictions carry structurally higher
variance than a stable mid-regulation season. (Sources: docs/DATA_SOURCES.md.)
"""

from __future__ import annotations

from dataclasses import dataclass

# First season of each modern technical regime (chassis/PU reset year).
REGIME_START_SEASONS = [2014, 2017, 2022, 2026]


@dataclass
class RegimeContext:
    season: int
    is_reset_year: bool
    races_into_regime: int          # 0 = before any race of the new regime
    regime_start: int

    @property
    def tau_multiplier(self) -> float:
        """
        Temperature inflation factor for the simulator.

        Uncertainty is highest before the regime's first race and decays as
        results accumulate, asymptoting to 1.0 (normal) after ~8 races.
        """
        if not self.is_reset_year:
            return 1.0
        decay_races = 8.0
        peak = 1.8
        frac = min(self.races_into_regime, decay_races) / decay_races
        return peak - (peak - 1.0) * frac

    @property
    def pre_regime_weight(self) -> float:
        """Weight applied to results from before the current regime start."""
        return 0.15 if self.is_reset_year else 1.0


def regime_for(season: int, races_completed_this_season: int = 0) -> RegimeContext:
    start = max(s for s in REGIME_START_SEASONS if s <= season) \
        if any(s <= season for s in REGIME_START_SEASONS) else season
    is_reset = season == start
    return RegimeContext(
        season=season,
        is_reset_year=is_reset,
        races_into_regime=races_completed_this_season if is_reset else 99,
        regime_start=start,
    )


def regime_weight(result_season: int, regime: RegimeContext) -> float:
    """Per-result weight for ratings/form, given the active regime context."""
    if result_season < regime.regime_start:
        return regime.pre_regime_weight
    return 1.0
