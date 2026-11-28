"""Feature building blocks. Every function looks only at `hist` (results strictly
before the race being predicted) and returns one value per target entry, z-scored
across the field so that the weights are in logit per standard deviation and
higher always means stronger.

Results are compared through `score` (1 = won the class, 0 = last or retired),
which keeps fields of 12 and of 40 on the same footing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def zscore(values: np.ndarray, known: np.ndarray | None = None) -> np.ndarray:
    """z-score over the entries that have information; the rest get 0 (neutral)."""
    v = np.asarray(values, float)
    mask = np.isfinite(v) if known is None else (known & np.isfinite(v))
    out = np.zeros_like(v)
    if mask.sum() >= 2:
        mu, sd = v[mask].mean(), v[mask].std()
        if sd > 1e-9:
            out[mask] = (v[mask] - mu) / sd
    return out


def _explode(hist: pd.DataFrame) -> pd.DataFrame:
    """One row per driver per race (crews expanded)."""
    h = hist[["race_key", "drivers", "score", "circuit_id", "dnf", "dnf_acc", "dnf_mech", "grid", "field",
              "session_type"]].copy()
    h = h.explode("drivers").rename(columns={"drivers": "driver"})
    return h


def _ew_mean(series_by_member: pd.Series, half_life: float) -> float:
    vals = series_by_member.to_numpy(float)
    age = np.arange(len(vals))[::-1]
    w = 0.5 ** (age / half_life)
    return float((w * vals).sum() / w.sum())


def driver_form(hist: pd.DataFrame, members: list[tuple], half_life: float = 4.0, window: int = 8) -> np.ndarray:
    """Recency-weighted finishing score of the drivers in each entry."""
    h = _explode(hist)
    recent = h.groupby("driver").tail(window)
    per = recent.groupby("driver", sort=False)["score"].apply(lambda s: _ew_mean(s, half_life))
    vals = np.array([np.nanmean([per.get(m, np.nan) for m in ms]) if any(m in per for m in ms) else np.nan
                     for ms in members])
    return zscore(vals)


def group_form(hist: pd.DataFrame, groups: list[str], col: str, half_life: float = 4.0, window: int = 10) -> np.ndarray:
    """Recency-weighted score of a team or constructor (best car per race, so a
    two-car team isn't averaged down by a back-marker second entry)."""
    if not col or hist.empty:
        return np.zeros(len(groups))
    best = hist.groupby(["race_key", col], sort=True)["score"].max().reset_index()
    recent = best.groupby(col).tail(window)
    per = recent.groupby(col, sort=False)["score"].apply(lambda s: _ew_mean(s, half_life))
    return zscore(np.array([per.get(g, np.nan) for g in groups]))


def track_affinity(hist: pd.DataFrame, members: list[tuple], circuit_id: str | None, min_samples: int = 2) -> np.ndarray:
    if not circuit_id:
        return np.zeros(len(members))
    h = _explode(hist[hist["circuit_id"] == circuit_id])
    stats = h.groupby("driver")["score"].agg(["mean", "count"])
    vals = []
    for ms in members:
        rows = stats.loc[[m for m in ms if m in stats.index]]
        rows = rows[rows["count"] >= min_samples]
        vals.append(rows["mean"].mean() if len(rows) else np.nan)
    return zscore(np.array(vals, float))


def development(hist: pd.DataFrame, groups: list[str], col: str, season: int, min_races: int = 4) -> np.ndarray:
    """Slope of a team's best result across the current season: who is bringing
    upgrades that work. Neutral before `min_races` of the season."""
    cur = hist[hist["race_key"].map(lambda k: k[0]) == season]
    if cur.empty or not col:
        return np.zeros(len(groups))
    best = cur.groupby(["race_key", col], sort=True)["score"].max().reset_index()
    vals = []
    for g in groups:
        s = best[best[col] == g]["score"].to_numpy(float)
        if len(s) < min_races:
            vals.append(np.nan)
            continue
        x = np.arange(len(s), dtype=float)
        vals.append(np.polyfit(x, s, 1)[0])
    return zscore(np.array(vals, float))


def grid_signal(hist: pd.DataFrame, members: list[tuple], target_grid: list[float | None] | None = None,
                window: int = 6) -> np.ndarray:
    """Known grid for this race if supplied; otherwise recent grid slots as a
    proxy for one-lap pace. Grid is turned into a 0..1 score like results."""
    if target_grid is not None and any(g is not None and g == g for g in target_grid):
        g = np.array([np.nan if (x is None or x != x) else float(x) for x in target_grid])
        n = np.nanmax(g) if np.isfinite(g).any() else 1
        return zscore(1 - (g - 1) / max(n - 1, 1))
    h = _explode(hist.dropna(subset=["grid"]))
    if h.empty:
        return np.zeros(len(members))
    h = h.assign(gscore=1 - (h["grid"] - 1) / (h["field"] - 1).clip(lower=1))
    per = h.groupby("driver").tail(window).groupby("driver")["gscore"].mean()
    vals = np.array([np.nanmean([per.get(m, np.nan) for m in ms]) if any(m in per for m in ms) else np.nan
                     for ms in members])
    return zscore(vals)


def retirement_probability(hist: pd.DataFrame, members: list[tuple], groups: list[str], group_col: str,
                           prior: float, strength: float = 10.0, window: int = 16,
                           split_causes: bool = False) -> np.ndarray:
    """Beta-binomial shrunk retirement rate.

    With cause data (split_causes): accidents follow the drivers, mechanical
    failures follow the team/constructor, other retirements are shared, and
    P(out) = 1 - (1-p_acc)(1-p_mech)(1-p_other). Without it: one rate per entry.
    """
    h = _explode(hist)
    def rate(sub: pd.DataFrame, col: str, p0: float) -> float:
        sub = sub.tail(window)
        return (float(sub[col].sum()) + p0 * strength) / (len(sub) + strength)

    out = np.empty(len(members))
    if not split_causes:
        for i, ms in enumerate(members):
            sub = h[h["driver"].isin(ms)].drop_duplicates("race_key")
            out[i] = rate(sub, "dnf", prior)
        return out

    shares = {
        "acc": float(hist["dnf_acc"].mean()) if len(hist) else prior / 3,
        "mech": float(hist["dnf_mech"].mean()) if len(hist) else prior / 3,
    }
    shares["other"] = max(float(hist["dnf"].mean()) - shares["acc"] - shares["mech"], 0.0) if len(hist) else prior / 3
    total = sum(shares.values()) or 1.0
    p0 = {k: prior * v / total for k, v in shares.items()}
    hh = hist.assign(dnf_other=hist["dnf"] - hist["dnf_acc"] - hist["dnf_mech"])
    for i, (ms, g) in enumerate(zip(members, groups)):
        drv = h[h["driver"].isin(ms)].drop_duplicates("race_key")
        team = hh[hh[group_col] == g] if group_col else hh.iloc[0:0]
        p_acc = rate(drv, "dnf_acc", p0["acc"])
        p_mech = rate(team.drop_duplicates("race_key"), "dnf_mech", p0["mech"]) if len(team) else p0["mech"]
        p_oth = rate(drv.assign(dnf_other=drv["dnf"] - drv["dnf_acc"] - drv["dnf_mech"]), "dnf_other", p0["other"])
        out[i] = 1 - (1 - p_acc) * (1 - p_mech) * (1 - p_oth)
    return out


def overtaking_multiplier(hist: pd.DataFrame, circuit_id: str | None, lo: float = 0.75, hi: float = 1.25,
                          prior_races: float = 3.0) -> float:
    """How much the order shuffles between grid and flag at this circuit, relative
    to the series average, mapped to a temperature multiplier. Needs grid data."""
    h = hist.dropna(subset=["grid", "position"])
    if h.empty or not circuit_id:
        return 1.0
    h = h.assign(move=(h["grid"] - h["position"]).abs() / h["field"].clip(lower=2))
    series_mean = h["move"].mean()
    at = h[h["circuit_id"] == circuit_id]
    n_races = at["race_key"].nunique()
    if series_mean <= 0 or n_races == 0:
        return 1.0
    shrunk = (at["move"].mean() * n_races + series_mean * prior_races) / (n_races + prior_races)
    return float(np.clip(shrunk / series_mean, lo, hi))
