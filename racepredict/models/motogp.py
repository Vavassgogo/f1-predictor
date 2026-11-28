"""MotoGP, Moto2, Moto3: one model each.

Bikes reward rider-track fit more than cars do, so track affinity weighs more.
Crashes are common and the API does not record the cause, so retirement is a single
rate with a higher prior. Sprints are half distance: fewer crashes, grid sticks more.
  * MotoGP: manufacturer matters (concessions, Ducati's depth of bikes).
  * Moto2: spec engine and tyres, the chassis maker matters less, the team more.
  * Moto3: slipstream racing, big lead groups, so the field is much more random.
"""
from ..model import SeriesModel

_B = {"form": (0, 0.9), "constructor": (0, 0.8), "team": (0, 0.6), "track": (0, 0.7), "grid": (0, 1.0)}

MOTOGP = SeriesModel(
    id="motogp", name="MotoGP", series=("motogp",),
    weights={"form": 0.40, "constructor": 0.35, "team": 0.15, "track": 0.30, "grid": 0.40},
    bounds=_B, tau=1.25, session_tau={"sprint": 0.85}, dnf_prior=0.15, session_dnf={"sprint": 0.6},
    group_col="constructor", reset_seasons=frozenset({2027}), points_depth=15, session_points={"sprint": 9},
    use_overtaking=True,
)
MOTO2 = SeriesModel(
    id="moto2", name="Moto2", series=("moto2",),
    weights={"form": 0.45, "constructor": 0.10, "team": 0.30, "track": 0.30, "grid": 0.40},
    bounds=_B, tau=1.35, dnf_prior=0.16, group_col="team", reset_seasons=frozenset({2019}),
    points_depth=15, use_overtaking=True,
)
MOTO3 = SeriesModel(
    id="moto3", name="Moto3", series=("moto3",),
    weights={"form": 0.45, "constructor": 0.15, "team": 0.25, "track": 0.25, "grid": 0.25},
    bounds=_B, tau=1.7, dnf_prior=0.17, group_col="team", points_depth=15, use_overtaking=True,
)

# MotoE: one bike for everyone (Ducati V21L), short sprint-length races, two a weekend.
MOTOE = SeriesModel(
    id="motoe", name="MotoE", series=("motoe",),
    weights={"form": 0.50, "team": 0.25, "track": 0.20, "grid": 0.30},
    bounds={k: v for k, v in _B.items() if k in ("form", "team", "track", "grid")},
    tau=1.5, dnf_prior=0.10, group_col="team", points_depth=15, use_overtaking=True,
)
