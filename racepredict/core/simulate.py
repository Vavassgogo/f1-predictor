"""Monte Carlo race simulator, shared by every series.

Finishing order ~ Plackett-Luce over strengths theta, sampled exactly with the
Gumbel-max trick: sort entries by theta/tau + Gumbel noise. Retirements are an
independent Bernoulli layer that drops the entry behind every finisher. This is
the simulator of the original F1 app, generalised to any field size and points depth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Simulation:
    entries: list[str]
    p_win: np.ndarray
    p_podium: np.ndarray
    p_points: np.ndarray
    p_dnf: np.ndarray
    expected_position: np.ndarray
    position_matrix: np.ndarray      # (D, D): P(entry i classified in position j+1)
    n_sims: int

    def table(self) -> list[dict]:
        order = np.argsort(-self.p_win)
        return [{"entry": self.entries[i], "p_win": float(self.p_win[i]),
                 "p_podium": float(self.p_podium[i]), "p_points": float(self.p_points[i]),
                 "p_dnf": float(self.p_dnf[i]), "exp_position": float(self.expected_position[i])}
                for i in order]


def simulate(entries: list[str], theta: np.ndarray, p_dnf: np.ndarray, tau: float,
             points_depth: int = 10, n_sims: int = 20_000, seed: int | None = None) -> Simulation:
    theta = np.asarray(theta, float)
    p_dnf = np.clip(np.asarray(p_dnf, float), 0.0, 0.95)
    d = theta.shape[0]
    if d == 0:
        raise ValueError("empty field")
    if tau <= 0:
        raise ValueError("tau must be positive")
    rng = np.random.default_rng(seed)
    gumbel = -np.log(-np.log(rng.random((n_sims, d))))
    util = theta[None, :] / tau + gumbel
    out = rng.random((n_sims, d)) < p_dnf[None, :]
    util = np.where(out, -1e9 + gumbel * 1e-3, util)
    order = np.argsort(-util, axis=1)
    pos = np.empty_like(order)
    pos[np.arange(n_sims)[:, None], order] = np.arange(1, d + 1)[None, :]
    finished = ~out
    pm = np.zeros((d, d))
    for j in range(d):
        pm[:, j] = ((pos == j + 1) & finished).mean(axis=0)
    return Simulation(
        entries=list(entries),
        p_win=((pos == 1) & finished).mean(axis=0),
        p_podium=((pos <= 3) & finished).mean(axis=0),
        p_points=((pos <= points_depth) & finished).mean(axis=0),
        p_dnf=out.mean(axis=0),
        expected_position=pos.mean(axis=0),
        position_matrix=pm, n_sims=n_sims,
    )


def win_probabilities(theta: np.ndarray, tau: float) -> np.ndarray:
    """Exact PL win probability (no DNF layer): softmax(theta / tau)."""
    x = np.asarray(theta, float) / tau
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


def pl_neg_loglik(strength_in_finish_order: list[np.ndarray], tau: float, top: int | None = None) -> float:
    """Negative Plackett-Luce log-likelihood of observed finishing orders (finishers
    only, best first; retirements are the simulator's separate DNF layer).

    top: score only the first `top` placings (top-k Plackett-Luce). The apps show
    wins, podiums and points; the order of a 40-car field's tail is mostly noise
    and, if scored, drags tau upward and flattens the front of the field.
    Exact, so calibration needs no Monte Carlo."""
    if tau <= 0:
        return np.inf
    total = 0.0
    for u in strength_in_finish_order:
        x = u / tau
        m = x.shape[0]
        if m < 2:
            continue
        # suffix log-sum-exp: lse[k] = log sum_{j>=k} exp(x_j)
        lse = np.logaddexp.accumulate(x[::-1])[::-1]
        k = m - 1 if top is None else min(top, m - 1)
        total += float((x[:k] - lse[:k]).sum())
    return -total
