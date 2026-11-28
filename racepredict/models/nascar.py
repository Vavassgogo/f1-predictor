"""NASCAR Cup, O'Reilly and Truck: one model each.

Spec cars (Next Gen in Cup since 2022), so the team and its engineering is the
car-side signal. Track type matters a lot (superspeedways, short ovals, road
courses), and superspeedway pack racing is close to a lottery: the measured
grid-to-flag movement raises the temperature there. The feed records why cars
retire, so crashes and mechanical failures are modelled separately.
"""
from ..model import SeriesModel

_B = {"form": (0, 0.9), "team": (0, 0.9), "track": (0, 0.8), "grid": (0, 0.8)}

CUP = SeriesModel(
    id="nascar-cup", name="NASCAR Cup Series", series=("nascar-cup",),
    weights={"form": 0.30, "team": 0.40, "track": 0.35, "grid": 0.25}, bounds=_B,
    tau=1.8, dnf_prior=0.12, split_causes=True, group_col="team", reset_seasons=frozenset({2022}),
    points_depth=10, use_overtaking=True,
)
OREILLY = SeriesModel(
    id="nascar-oreilly", name="NASCAR O'Reilly Auto Parts Series", series=("nascar-oreilly",),
    weights={"form": 0.35, "team": 0.40, "track": 0.30, "grid": 0.25}, bounds=_B,
    tau=1.7, dnf_prior=0.13, split_causes=True, group_col="team", points_depth=10, use_overtaking=True,
)
TRUCK = SeriesModel(
    id="nascar-truck", name="NASCAR Truck Series", series=("nascar-truck",),
    weights={"form": 0.35, "team": 0.40, "track": 0.30, "grid": 0.25}, bounds=_B,
    tau=1.7, dnf_prior=0.14, split_causes=True, group_col="team", points_depth=10, use_overtaking=True,
)
