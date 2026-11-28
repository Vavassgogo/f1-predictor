"""Endurance racing: IMSA (two series), ELMS, WEC, Asian Le Mans. One model each.

Every class is predicted on its own, entries are crews (the car's strength is the
mean of its drivers' ratings) and the team is the strongest car-side signal.
Balance of Performance flattens manufacturers, so the constructor weighs little.
Grid matters less over hours of racing. Retirement causes aren't published.
"""
from ..model import SeriesModel

_B = {"form": (0, 0.9), "team": (0, 0.9), "constructor": (0, 0.5), "track": (0, 0.5), "grid": (0, 0.6)}


def _endurance(id_, name, tau=1.4, dnf=0.12, grid=True):
    w = {"form": 0.35, "team": 0.40, "constructor": 0.15, "track": 0.15}
    if grid:
        w["grid"] = 0.20
    return SeriesModel(id=id_, name=name, series=(id_,), weights=w, bounds={k: _B[k] for k in w},
                       tau=tau, dnf_prior=dnf, group_col="team", points_depth=10, use_overtaking=grid)


IMSA = _endurance("imsa", "IMSA WeatherTech SportsCar Championship")
IMSA_MPC = _endurance("imsa-mpc", "IMSA Michelin Pilot Challenge", tau=1.5)
ELMS = _endurance("elms", "European Le Mans Series", dnf=0.13, grid=False)
WEC = _endurance("wec", "FIA World Endurance Championship", dnf=0.11, grid=False)
ALMS = _endurance("alms", "Asian Le Mans Series", tau=1.5, dnf=0.12, grid=False)
