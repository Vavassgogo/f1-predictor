"""
Backward-looking accuracy.

For recent completed races it reconstructs the model's predicted finishing order
(leakage-free: from prior results only, using the same strengths the model would
have had going in) and compares it to the actual classification. Reported as plain
percentages so the headline is easy to read. Uses the closed-form strength order,
so it needs no Monte Carlo and runs in the background.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data_loader
from .calibration import _strength


def season_accuracy(results: pd.DataFrame, cfg: config.ModelConfig = config.DEFAULT,
                    n_races: int = 12) -> dict | None:
    """Return accuracy percentages over up to `n_races` recent completed races, or
    None if there isn't enough history. Keys: races, winner, podium, within3, exact."""
    races = (results[["season", "round"]].drop_duplicates()
             .sort_values(["season", "round"]).itertuples(index=False, name=None))
    races = list(races)
    if len(races) < 4:
        return None

    winner_hits = 0
    podium_frac, within3, exact = [], [], []
    scored = 0
    for season, rnd in races[-n_races:]:
        season, rnd = int(season), int(rnd)
        hist = data_loader.filter_history(results, season, rnd)
        if hist.empty:
            continue
        target = data_loader.target_for_round(results, season, rnd)
        drivers, theta, _ = _strength(hist, target, cfg)
        if len(drivers) < 5:
            continue
        order = np.argsort(-theta)                       # predicted order, best first
        pred_pos = {drivers[order[i]]: i + 1 for i in range(len(order))}

        same = results[(results["season"] == season) & (results["round"] == rnd)]
        finishers = same.sort_values("position")
        actual = {str(d): int(p) for d, p in
                  zip(finishers["driver"], finishers["position"]) if pd.notna(p)}
        if len(actual) < 5:
            continue

        actual_winner = next((d for d, p in actual.items() if p == 1), None)
        if actual_winner is not None:
            winner_hits += int(drivers[order[0]] == actual_winner)
        pred_top3 = {drivers[order[i]] for i in range(min(3, len(order)))}
        actual_top3 = {d for d, p in actual.items() if p <= 3}
        if actual_top3:
            podium_frac.append(len(pred_top3 & actual_top3) / 3.0)
        common = [d for d in drivers if d in actual]
        if common:
            within3.append(np.mean([abs(pred_pos[d] - actual[d]) <= 3 for d in common]))
            exact.append(np.mean([pred_pos[d] == actual[d] for d in common]))
        scored += 1

    if scored == 0:
        return None
    return {
        "races": scored,
        "winner": winner_hits / scored,
        "podium": float(np.mean(podium_frac)) if podium_frac else 0.0,
        "within3": float(np.mean(within3)) if within3 else 0.0,
        "exact": float(np.mean(exact)) if exact else 0.0,
    }
