"""
Monte Carlo race simulator.

The finishing order of a race is modelled as a sample from a Plackett-Luce (PL)
ranking distribution over per-driver latent "strength" parameters theta_d, with
mechanical retirements (DNF) handled by an independent Bernoulli layer.

Sampling method
---------------
A PL ranking is sampled exactly via the Gumbel-max trick: if g_d ~ Gumbel(0,1)
i.i.d. and we sort drivers by (theta_d / tau + g_d) in descending order, the
resulting permutation is an exact draw from PL(softmax(theta / tau)). See
METHODOLOGY.md for the derivation and citations.

tau (temperature) controls field spread:
    tau -> 0   : favourite wins almost deterministically
    tau -> inf : finishing order approaches uniform
tau is the single calibration knob exposed to backtesting.

All operations are vectorised over the N simulations for speed.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SimulationResult:
    """Aggregated output of an N-iteration Monte Carlo run."""
    drivers: list[str]
    p_win: np.ndarray          # P(classified 1st)
    p_podium: np.ndarray       # P(classified top 3)
    p_points: np.ndarray       # P(classified top 10)
    p_dnf: np.ndarray          # P(mechanical retirement), as supplied
    expected_position: np.ndarray
    position_matrix: np.ndarray  # shape (D, D): P(driver i finishes in position j+1)
    n_sims: int

    def as_table(self):
        """Return a list of per-driver dicts sorted by win probability."""
        order = np.argsort(-self.p_win)
        rows = []
        for rank, i in enumerate(order, start=1):
            rows.append({
                "rank": rank,
                "driver": self.drivers[i],
                "p_win": float(self.p_win[i]),
                "p_podium": float(self.p_podium[i]),
                "p_points": float(self.p_points[i]),
                "p_dnf": float(self.p_dnf[i]),
                "exp_position": float(self.expected_position[i]),
            })
        return rows


def simulate_race(
    drivers: list[str],
    theta: np.ndarray,
    p_dnf: np.ndarray,
    tau: float = 1.0,
    n_sims: int = 20_000,
    seed: int | None = None,
) -> SimulationResult:
    """
    Run a Monte Carlo race simulation.

    Parameters
    ----------
    drivers : ordered list of driver identifiers, length D
    theta   : (D,) latent strength in logit units (higher = stronger)
    p_dnf   : (D,) per-driver probability of mechanical retirement, in [0, 1)
    tau     : temperature (>0); larger => more random finishing order
    n_sims  : number of Monte Carlo iterations
    seed    : RNG seed for reproducibility

    Returns
    -------
    SimulationResult
    """
    theta = np.asarray(theta, dtype=float)
    p_dnf = np.asarray(p_dnf, dtype=float)
    D = theta.shape[0]
    if not (theta.shape == p_dnf.shape == (D,)):
        raise ValueError("theta and p_dnf must be 1-D arrays of equal length")
    if tau <= 0:
        raise ValueError("tau must be strictly positive")
    if np.any(p_dnf < 0) or np.any(p_dnf >= 1):
        raise ValueError("p_dnf entries must lie in [0, 1)")

    rng = np.random.default_rng(seed)

    # Gumbel(0,1) noise: -log(-log(U)), U ~ Uniform(0,1)
    u = rng.random((n_sims, D))
    gumbel = -np.log(-np.log(u))

    utility = theta[None, :] / tau + gumbel

    # Mechanical retirements: force DNF drivers below every finisher while
    # retaining a random order among themselves (small noise tie-break).
    dnf_draw = rng.random((n_sims, D)) < p_dnf[None, :]
    DNF_FLOOR = -1.0e9
    utility = np.where(dnf_draw, DNF_FLOOR + gumbel * 1e-3, utility)

    # Classified finishing position (1 = best). argsort twice -> rank.
    order = np.argsort(-utility, axis=1)            # indices best->worst
    positions = np.empty_like(order)
    rows = np.arange(n_sims)[:, None]
    positions[rows, order] = np.arange(1, D + 1)[None, :]  # 1-indexed positions

    p_win = (positions == 1).mean(axis=0)
    p_podium = (positions <= 3).mean(axis=0)
    p_points = (positions <= 10).mean(axis=0)
    expected_position = positions.mean(axis=0)

    # Full position distribution: P(driver i at position j)
    position_matrix = np.zeros((D, D))
    for j in range(1, D + 1):
        position_matrix[:, j - 1] = (positions == j).mean(axis=0)

    return SimulationResult(
        drivers=list(drivers),
        p_win=p_win,
        p_podium=p_podium,
        p_points=p_points,
        p_dnf=p_dnf.copy(),
        expected_position=expected_position,
        position_matrix=position_matrix,
        n_sims=n_sims,
    )
