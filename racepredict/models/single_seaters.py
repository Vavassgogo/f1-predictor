"""Spec single-seater series: one model each.

Identical cars, so the team (set-up, engineering) is the car-side signal and
there's no constructor or development term.
  * F2 / F3: the sprint uses a reversed top-10 grid, so the sprint result tracks
    pace much less than the feature race: a higher sprint temperature.
  * F1 Academy, F4 Spain, Eurocup-3: young fields, more incidents.
  * IndyCar: one chassis, two engine makers (Honda, Chevrolet), ovals and road
    courses reward different drivers, so track affinity counts.
  * Super Formula: very close field, quali matters, few retirements.
  * Formula E: energy management and attack mode make races chaotic, and the
    powertrain (team) carries a lot of the strength. Gen3 (2023) and Gen4 (2027) resets.
Series that come from Wikipedia have no grid (pole only), so grid weighs little there.
"""
from ..model import SeriesModel

_B = {"form": (0, 0.9), "team": (0, 0.9), "constructor": (0, 0.5), "track": (0, 0.6), "grid": (0, 0.8)}


def _w(**kw):
    return {"weights": kw, "bounds": {k: _B[k] for k in kw}}


F2 = SeriesModel(id="f2", name="FIA Formula 2", series=("f2",), **_w(form=0.45, team=0.35, track=0.15, grid=0.10),
                 tau=1.3, session_tau={"sprint": 1.25}, dnf_prior=0.12, session_dnf={"sprint": 0.8},
                 reset_seasons=frozenset({2024}), points_depth=10, session_points={"sprint": 8})
F3 = SeriesModel(id="f3", name="FIA Formula 3", series=("f3",), **_w(form=0.45, team=0.35, track=0.10, grid=0.10),
                 tau=1.4, session_tau={"sprint": 1.25}, dnf_prior=0.12, session_dnf={"sprint": 0.8},
                 reset_seasons=frozenset({2025}), points_depth=10, session_points={"sprint": 10})
F1_ACADEMY = SeriesModel(id="f1-academy", name="F1 Academy", series=("f1-academy",),
                         **_w(form=0.50, team=0.25, track=0.10, grid=0.10), tau=1.2, dnf_prior=0.12)
F4_SPAIN = SeriesModel(id="f4-spain", name="F4 Spanish Championship", series=("f4-spain",),
                       **_w(form=0.45, team=0.30, track=0.15), tau=1.4, dnf_prior=0.12)
EUROCUP3 = SeriesModel(id="eurocup-3", name="Eurocup-3", series=("eurocup-3",),
                       **_w(form=0.45, team=0.30, track=0.15), tau=1.3, dnf_prior=0.12)
INDYCAR = SeriesModel(id="indycar", name="IndyCar Series", series=("indycar",),
                      **_w(form=0.35, team=0.35, track=0.30, grid=0.15), tau=1.6, dnf_prior=0.13,
                      reset_seasons=frozenset({2024}), reset_extra=0.05, points_depth=10)
SUPER_FORMULA = SeriesModel(id="super-formula", name="Super Formula", series=("super-formula",),
                            **_w(form=0.40, team=0.35, track=0.20, grid=0.15), tau=1.4, dnf_prior=0.08)
FORMULA_E = SeriesModel(id="formula-e", name="Formula E", series=("formula-e",),
                        **_w(form=0.35, team=0.45, track=0.15, grid=0.15), tau=1.8, dnf_prior=0.12,
                        reset_seasons=frozenset({2023, 2027}))
