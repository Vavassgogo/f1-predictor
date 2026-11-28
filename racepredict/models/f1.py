"""Formula 1.

The car dominates, so the constructor carries real weight and the in-season
development trend matters (upgrades shift the order through a year). Grid position
is the strongest single predictor; passing difficulty varies hugely by circuit
(Monaco vs Bahrain), so the temperature follows measured grid-to-flag movement.
Retirement causes are split: crashes follow the driver, failures the constructor.
Regulation resets (2014, 2017, 2022, 2026) shake the order up.
"""
from ..model import SeriesModel

F1 = SeriesModel(
    id="f1", name="Formula 1", series=("f1",),
    weights={"form": 0.35, "constructor": 0.30, "track": 0.20, "dev": 0.20, "grid": 0.45},
    bounds={"form": (0, 0.9), "constructor": (0, 0.9), "track": (0, 0.6), "dev": (0, 0.6), "grid": (0, 1.0)},
    tau=1.3, session_tau={"sprint": 0.82}, dnf_prior=0.10, session_dnf={"sprint": 0.55},
    split_causes=True, group_col="constructor", reset_seasons=frozenset({2014, 2017, 2022, 2026}),
    points_depth=10, session_points={"sprint": 8}, use_overtaking=True,
)
