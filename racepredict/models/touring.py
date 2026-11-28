"""Touring cars and GT3 sprint series. One model each; results come from Wikipedia
(no grid, pole only), so the grid weighs little.

  * Supercars: two homologated makes (Ford, Chevrolet) at parity; the team carries
    most of the car-side strength. Up to three races a weekend.
  * BTCC: success ballast and a reversed grid for race 3 keep winners rotating,
    so the race randomness is high.
  * DTM: GT3 cars under Balance of Performance, two races a weekend; teams and
    manufacturers both matter a little.
  * GT World Challenge Europe: GT3 crews by cup (Pro, Gold, Silver, Bronze), each
    class predicted on its own like the endurance series.
"""
from ..model import SeriesModel

_B = {"form": (0, 0.9), "team": (0, 0.9), "constructor": (0, 0.5), "track": (0, 0.6), "grid": (0, 0.6)}


def _w(**kw):
    return {"weights": kw, "bounds": {k: _B[k] for k in kw}}


SUPERCARS = SeriesModel(id="supercars", name="Supercars Championship", series=("supercars",),
                        **_w(form=0.45, team=0.40, constructor=0.05, track=0.15), tau=1.4, dnf_prior=0.08,
                        group_col="team")
BTCC = SeriesModel(id="btcc", name="British Touring Car Championship", series=("btcc",),
                   **_w(form=0.40, team=0.35, constructor=0.05, track=0.10), tau=1.9, dnf_prior=0.10,
                   group_col="team")
DTM = SeriesModel(id="dtm", name="DTM", series=("dtm",),
                  **_w(form=0.40, team=0.35, constructor=0.10, track=0.10), tau=1.7, dnf_prior=0.09,
                  group_col="team")
GTWC_EUROPE = SeriesModel(id="gtwc-europe", name="GT World Challenge Europe", series=("gtwc-europe",),
                          **_w(form=0.35, team=0.40, constructor=0.10, track=0.10), tau=1.6, dnf_prior=0.11,
                          group_col="team")
