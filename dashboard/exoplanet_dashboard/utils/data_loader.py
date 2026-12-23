"""Data loading and R-equivalent preparation.

`prepare()` reproduces the `prep` and `systems`/`logit`/`eras` mutate steps of the
R Markdown file so that every downstream calculation uses identical variables.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "NASA_Exoplanets_Cleaned_Complete_Dataset.csv"

# --- variable dictionary (mirrors `var_desc` in the R file; units added from the column notes) ---
_VARS = [
    ("pl_name", "Planet name", "Identifier", "", "A. Identification"),
    ("hostname", "Host star name", "Identifier", "", "A. Identification"),
    ("discoverymethod", "Detection method", "Categorical", "", "B. Discovery"),
    ("disc_year", "Year of discovery", "Discrete", "year", "B. Discovery"),
    ("disc_locale", "Ground / Space / Multiple", "Categorical", "", "B. Discovery"),
    ("disc_facility", "Discovery facility", "Categorical", "", "B. Discovery"),
    ("pl_rade", "Planet radius", "Continuous", "Earth radii", "C. Planet physical"),
    ("pl_bmasse", "Planet mass or M sin i", "Continuous", "Earth masses", "C. Planet physical"),
    ("pl_dens", "Planet bulk density", "Continuous", "g/cm³", "C. Planet physical"),
    ("pl_orbper", "Orbital period", "Continuous", "days", "D. Orbital"),
    ("pl_orbsmax", "Semi-major axis", "Continuous", "AU", "D. Orbital"),
    ("pl_orbeccen", "Orbital eccentricity", "Continuous", "dimensionless", "D. Orbital"),
    ("pl_eqt", "Equilibrium temperature", "Continuous", "K", "E. Temperature / flux"),
    ("pl_insol", "Insolation flux (Earth = 1)", "Continuous", "Earth flux", "E. Temperature / flux"),
    ("st_teff", "Stellar effective temperature", "Continuous", "K", "F. Host star"),
    ("st_mass", "Stellar mass", "Continuous", "solar masses", "F. Host star"),
    ("st_rad", "Stellar radius", "Continuous", "solar radii", "F. Host star"),
    ("st_age", "Stellar age", "Continuous", "Gyr", "F. Host star"),
    ("sy_snum", "Number of stars in system", "Count", "", "G. System"),
    ("sy_pnum", "Number of planets in system", "Count", "", "G. System"),
    ("sy_dist", "Distance to system", "Continuous", "pc", "H. Distance / status"),
    ("pl_controv_flag", "Controversial flag (1 = disputed status)", "Binary", "", "H. Distance / status"),
]
VAR_INFO = pd.DataFrame(_VARS, columns=["variable", "description", "type", "unit", "group"])

LABEL = {r.variable: r.description for r in VAR_INFO.itertuples()}
UNIT = {r.variable: r.unit for r in VAR_INFO.itertuples()}
LABEL.update({
    "pl_bmasse": "Planet mass", "pl_rade": "Planet radius", "st_teff": "Stellar Teff",
    "log_rade": "log10 planet radius", "log_mass": "log10 planet mass", "log_per": "log10 orbital period",
    "log_sma": "log10 semi-major axis", "log_dens": "log10 planet density", "log_insol": "log10 insolation",
    "log_teff": "log10 stellar Teff", "teff_k": "Stellar Teff (1000 K)", "year_c": "Discovery year",
})


def axis_label(v: str) -> str:
    u = UNIT.get(v, "")
    return f"{LABEL.get(v, v)} ({u})" if u else LABEL.get(v, v)


NUM_VARS = ["pl_rade", "pl_bmasse", "pl_dens", "pl_orbper", "pl_orbsmax", "pl_orbeccen", "pl_eqt",
            "pl_insol", "st_teff", "st_mass", "st_rad", "st_age", "sy_dist"]
CM_VARS = NUM_VARS[:12]  # correlation matrix variables (no sy_dist)
PLANET_VARS = ["pl_rade", "pl_bmasse", "pl_dens", "pl_orbper", "pl_orbsmax", "pl_orbeccen", "pl_eqt", "pl_insol"]
STELLAR_VARS = ["st_teff", "st_mass", "st_rad", "st_age"]
CAT_VARS = ["discoverymethod", "disc_locale", "controv", "disc_year", "sy_snum", "sy_pnum", "disc_facility"]

METHOD_PRIORITY = ["Transit", "Radial Velocity", "Microlensing", "Imaging"]
ERA_LABELS = ["1992-2013", "2014-2019", "2020-2026"]
ERA_BINS = [1991, 2013, 2019, 2026]


def load_raw(path: Path | str = DATA_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def _log10(s: pd.Series, offset: float = 0.0) -> pd.Series:
    """log10 applied only to strictly positive values (others become NaN, never 0)."""
    v = s + offset
    return np.log10(v.where(v > 0))


def prepare(raw: pd.DataFrame, min_method_n: int = 90) -> pd.DataFrame:
    """Reproduce the R `prep`, `systems`, `logit` and `eras` mutate steps."""
    d = raw.copy()
    d["disc_locale"] = d["disc_locale"].replace({"ground": "Ground"})
    d["controv"] = pd.Categorical(
        d["pl_controv_flag"].map({0.0: "Not controversial", 1.0: "Controversial"}),
        categories=["Not controversial", "Controversial"])

    # fct_lump_min(min = 90) then fct_relevel(Transit, RV, Microlensing, Imaging, Other methods)
    counts = d["discoverymethod"].value_counts()
    kept = [m for m in counts.index if counts[m] >= min_method_n]
    order = [m for m in METHOD_PRIORITY if m in kept] + [m for m in kept if m not in METHOD_PRIORITY]
    lumped = ~d["discoverymethod"].isin(kept)
    if lumped.any():
        order.append("Other methods")
    d["method_grp"] = pd.Categorical(np.where(lumped, "Other methods", d["discoverymethod"]), categories=order)

    d["log_rade"] = _log10(d["pl_rade"])
    d["log_mass"] = _log10(d["pl_bmasse"])
    d["log_dens"] = _log10(d["pl_dens"])
    d["log_per"] = _log10(d["pl_orbper"])
    d["log_sma"] = _log10(d["pl_orbsmax"])
    d["log_insol"] = _log10(d["pl_insol"], offset=1e-3)
    d["log_teff"] = _log10(d["st_teff"])

    d["pnum_grp"] = pd.Categorical(
        np.select([d.sy_pnum == 1, d.sy_pnum == 2, d.sy_pnum == 3], ["1", "2", "3"], "4+"),
        categories=["1", "2", "3", "4+"])
    d["snum_grp"] = pd.Categorical(np.where(d.sy_snum == 1, "Single star", "Multiple stars"),
                                   categories=["Single star", "Multiple stars"])
    d["method3"] = pd.Categorical(
        np.select([d.discoverymethod == "Transit", d.discoverymethod == "Radial Velocity"],
                  ["Transit", "Radial Velocity"], "Other methods"),
        categories=["Transit", "Radial Velocity", "Other methods"])
    d["teff_k"] = d["st_teff"] / 1000
    d["year_c"] = d["disc_year"]
    d["era"] = pd.cut(d["disc_year"], ERA_BINS, labels=ERA_LABELS)  # (1991,2013], (2013,2019], (2019,2026]
    return d
