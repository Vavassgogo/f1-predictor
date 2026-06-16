"""
Track characteristics.

Different circuits make overtaking easy or nearly impossible, and that changes how
much a race deviates from the starting order. Monaco is the obvious case: it is so
narrow that the grid order tends to survive to the flag, so qualifying effectively
decides the race. Somewhere like Bahrain, with long straights and wide runoff,
positions change constantly.

This module turns that idea into a single number: a multiplier on the simulation
temperature tau. A hard-to-overtake circuit pulls tau down (the strength/grid
order sticks), an easy one pushes it up (more shuffling). The score is measured
from history where there is enough of it -- specifically how far cars move between
their grid slot and their finishing position -- and blended with a curated prior
for circuits the data hasn't seen much of.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Curated overtaking "ease" per circuit, 0 = grid sticks (Monaco), 1 = lots of
# passing (Bahrain). Keyed by Jolpica/Ergast circuitId. Used as a prior, and as
# the only source for circuits with little history. Values are a rough read of
# the modern layouts rather than anything precise.
CIRCUIT_EASE: dict[str, float] = {
    "monaco": 0.05, "imola": 0.20, "hungaroring": 0.20, "zandvoort": 0.22,
    "marina_bay": 0.25, "suzuka": 0.35, "albert_park": 0.40, "catalunya": 0.40,
    "monza": 0.55, "silverstone": 0.55, "miami": 0.55, "villeneuve": 0.60,
    "spa": 0.62, "americas": 0.62, "losail": 0.60, "yas_marina": 0.55,
    "vegas": 0.65, "rodriguez": 0.62, "interlagos": 0.70, "red_bull_ring": 0.72,
    "jeddah": 0.72, "shanghai": 0.75, "baku": 0.78, "bahrain": 0.80,
}
DEFAULT_EASE = 0.5  # neutral when a circuit is unknown


@dataclass
class TrackEffect:
    circuit_id: str
    tau_multiplier: float       # applied to the base/regime tau
    ease: float                 # 0..1, blended (1 = easy to overtake)
    label: str                  # short human-readable difficulty band
    source: str                 # where the score came from
    n_races: int                # circuit races seen in history


def _band(ease: float) -> str:
    if ease < 0.30:
        return "very hard to overtake"
    if ease < 0.45:
        return "hard to overtake"
    if ease < 0.65:
        return "moderate"
    if ease < 0.80:
        return "easy to overtake"
    return "very easy to overtake"


def overtaking_factor(results: pd.DataFrame, circuit_id: str | None,
                      cfg) -> TrackEffect:
    """
    Build the tau multiplier for a circuit.

    Data signal: mean |grid - finish| at the circuit, standardised against every
    circuit in the history (more movement = easier to overtake). Blended with the
    curated prior by a shrinkage weight that trusts the data more as races
    accumulate. The blended ease maps linearly onto a tau multiplier, clamped to
    [overtaking_tau_lo, overtaking_tau_hi].
    """
    prior_ease = CIRCUIT_EASE.get(str(circuit_id), DEFAULT_EASE)
    n_here = 0
    ease_data = None

    have_cols = (results is not None and not results.empty
                 and {"grid", "position", "circuit_id"}.issubset(results.columns))
    if have_cols:
        df = results[(results["grid"] > 0) & results["position"].notna()].copy()
        if not df.empty:
            df["shuffle"] = (df["grid"] - df["position"]).abs()
            per_circuit = df.groupby("circuit_id")["shuffle"].mean()
            here = df[df["circuit_id"] == circuit_id]
            n_here = int(here.shape[0])
            if n_here > 0 and per_circuit.std(ddof=0) > 1e-9:
                z = (per_circuit[circuit_id] - per_circuit.mean()) / per_circuit.std(ddof=0)
                # squash z (~[-2,2]) into an ease in [0,1]
                ease_data = float(np.clip(0.5 + 0.22 * z, 0.0, 1.0))

    if ease_data is None:
        ease = prior_ease
        source = "curated prior"
    else:
        w = n_here / (n_here + cfg.overtaking_prior_races)
        ease = w * ease_data + (1.0 - w) * prior_ease
        source = ("measured from history" if w > 0.6
                  else "history + curated prior")

    # ease 0.5 -> multiplier 1.0; below -> <1 (grid sticks); above -> >1.
    mult = float(np.clip(1.0 + cfg.overtaking_beta * (ease - 0.5) / 0.25,
                         cfg.overtaking_tau_lo, cfg.overtaking_tau_hi))
    return TrackEffect(circuit_id=str(circuit_id), tau_multiplier=mult,
                       ease=round(ease, 3), label=_band(ease),
                       source=source, n_races=n_here)
