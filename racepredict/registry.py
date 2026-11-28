"""Series id -> its own model."""
from __future__ import annotations

from .model import SeriesModel
from .models import endurance, f1, motogp, nascar, single_seaters as ss, touring

MODELS: dict[str, SeriesModel] = {m.id: m for m in [
    f1.F1,
    motogp.MOTOGP, motogp.MOTO2, motogp.MOTO3, motogp.MOTOE,
    nascar.CUP, nascar.OREILLY, nascar.TRUCK,
    endurance.IMSA, endurance.IMSA_MPC, endurance.ELMS, endurance.WEC, endurance.ALMS,
    ss.F2, ss.F3, ss.F1_ACADEMY, ss.F4_SPAIN, ss.EUROCUP3, ss.INDYCAR, ss.SUPER_FORMULA, ss.FORMULA_E,
    touring.SUPERCARS, touring.BTCC, touring.DTM, touring.GTWC_EUROPE,
]}
