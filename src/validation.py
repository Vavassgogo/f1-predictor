"""
Walk-forward validation and probability calibration.

Every recent race is predicted using only results from before it (no hindsight),
the predicted win probabilities are compared to who actually won, and two things are
reported:

  * scoring metrics -- multiclass Brier and log-loss on the win outcome, and the
    top-1 hit rate, each against a uniform baseline so the model's edge is explicit;
  * a reliability table -- every (driver, race) win probability is binned, and the
    observed win frequency in each bin is compared to the mean predicted probability.
    A well-calibrated model sits on the diagonal.

Everything is computed from whatever results are loaded (the offline sample, or live
data once deployed), so the same figures describe the deployed model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calibration, config, data_loader


def _win_probs(theta: np.ndarray, tau: float) -> np.ndarray:
    x = theta / tau
    x = x - x.max()
    p = np.exp(x)
    s = p.sum()
    return p / s if s > 0 else np.full_like(p, 1.0 / len(p))


def reliability_and_metrics(results: pd.DataFrame,
                            cfg: config.ModelConfig = config.DEFAULT,
                            n_races: int = 24, n_bins: int = 10):
    """Return {'metrics': {...}, 'reliability': [...], } or None if too little data.

    Uses the weights and tau already set on `cfg`, so it reflects the model as the
    app is currently configured.
    """
    try:
        races = list(results[["season", "round"]].drop_duplicates()
                     .sort_values(["season", "round"]).itertuples(index=False, name=None))
    except Exception:
        return None

    preds: list[tuple[float, float]] = []          # (p_win, won)
    brier_m, brier_u, ll_m, ll_u, top1 = [], [], [], [], []
    used = 0
    for season, rnd in races[-n_races:]:
        season, rnd = int(season), int(rnd)
        hist = data_loader.filter_history(results, season, rnd)
        if hist.empty:
            continue
        target = data_loader.target_for_round(results, season, rnd)
        drivers, theta, mult = calibration._strength(hist, target, cfg)
        if len(drivers) < 3 or mult <= 0:
            continue
        same = results[(results["season"] == season) & (results["round"] == rnd)]
        win_rows = same[same["position"] == 1]
        if win_rows.empty:
            continue
        winner = str(win_rows.iloc[0]["driver"])
        idx = {d: i for i, d in enumerate(drivers)}
        if winner not in idx:
            continue

        p = _win_probs(theta, cfg.tau * mult)
        d = len(drivers)
        o = np.zeros(d)
        o[idx[winner]] = 1.0
        brier_m.append(float(np.sum((p - o) ** 2)))
        brier_u.append(float(np.sum((np.full(d, 1.0 / d) - o) ** 2)))
        ll_m.append(-float(np.log(max(p[idx[winner]], 1e-12))))
        ll_u.append(-float(np.log(1.0 / d)))
        top1.append(1.0 if int(np.argmax(p)) == idx[winner] else 0.0)
        preds.extend((float(p[i]), 1.0 if i == idx[winner] else 0.0) for i in range(d))
        used += 1

    if used < 3:
        return None

    arr = np.array(preds)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = ((arr[:, 0] >= lo) & (arr[:, 0] <= hi)) if b == n_bins - 1 \
            else ((arr[:, 0] >= lo) & (arr[:, 0] < hi))
        if mask.sum() == 0:
            continue
        reliability.append({
            "mean_pred": float(arr[mask, 0].mean()),
            "obs_freq": float(arr[mask, 1].mean()),
            "count": int(mask.sum()),
        })

    metrics = {
        "n_races": used,
        "brier": float(np.mean(brier_m)),
        "brier_uniform": float(np.mean(brier_u)),
        "logloss": float(np.mean(ll_m)),
        "logloss_uniform": float(np.mean(ll_u)),
        "top1": float(np.mean(top1)),
        "skill": float(1.0 - np.mean(brier_m) / np.mean(brier_u)) if np.mean(brier_u) > 0 else 0.0,
    }
    return {"metrics": metrics, "reliability": reliability}
