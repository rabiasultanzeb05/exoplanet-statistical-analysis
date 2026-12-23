"""Sidebar filters and construction of the shared analysis Context."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import load_raw, prepare
from utils.preprocessing import Context, apply_filters

LOCALES = ["Space", "Ground", "Multiple Locales", "Missing"]


@st.cache_data(show_spinner="Loading NASA Exoplanet Archive extract…")
def load_prepared() -> pd.DataFrame:
    return prepare(load_raw())


def _defaults(d: pd.DataFrame) -> dict:
    return {"f_years": (int(d.disc_year.min()), int(d.disc_year.max())), "f_methods": sorted(d.discoverymethod.unique()),
            "f_locales": LOCALES, "f_apply": False}


def _reset(d: pd.DataFrame) -> None:
    for k, v in _defaults(d).items():
        st.session_state[k] = v


def build_context(d: pd.DataFrame) -> Context:
    dflt = _defaults(d)
    for k, v in dflt.items():
        st.session_state.setdefault(k, v)
    with st.sidebar:
        st.markdown("#### Filters")
        st.slider("Discovery year", dflt["f_years"][0], dflt["f_years"][1], key="f_years")
        st.multiselect("Discovery method", dflt["f_methods"], key="f_methods")
        st.multiselect("Discovery location", LOCALES, key="f_locales")
        st.toggle("Apply filters to inferential, regression, logistic, era and sensitivity pages", key="f_apply",
                  help="Off (default): those pages analyse all 6,473 records so results match the R analysis. On: they analyse the filtered records.")
        st.button("Reset filters", on_click=_reset, args=(d,), width="stretch")
    filt = apply_filters(d, st.session_state["f_years"], st.session_state["f_methods"], st.session_state["f_locales"])
    active = len(filt) != len(d) or st.session_state["f_years"] != dflt["f_years"]
    if filt.empty:
        st.error("No records match the current filters. Widen the filters or press Reset filters.")
        st.stop()
    stat = filt if st.session_state["f_apply"] else d
    with st.sidebar:
        st.caption(f"Matching records: {len(filt):,} of {len(d):,}")
    return Context(full=d, filtered=filt, stat=stat, filters_active=active, stat_uses_filters=bool(st.session_state["f_apply"]))
