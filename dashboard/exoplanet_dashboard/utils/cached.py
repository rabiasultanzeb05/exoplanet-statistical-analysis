"""Streamlit-cached wrappers around the pure statistics functions (keyed on the dataframe content)."""
from __future__ import annotations

import streamlit as st

from utils import statistics as S, models as M

_c = st.cache_data(show_spinner=False, max_entries=24)


@_c
def describe(df, variables): return S.describe(df, variables)
@_c
def log_skew(df): return S.log_skew_table(df)
@_c
def outliers(df, raw_vars): return S.outlier_table(df, raw_vars)
@_c
def correlations(df): return S.correlation_table(df)
@_c
def corr_matrix(df, variables): return S.spearman_matrix(df, variables)
@_c
def mr_by_method(df): return S.mass_radius_by_method(df)
@_c
def normality(df): return S.normality_checks(df)
@_c
def levene(df): return S.levene_table(df)
@_c
def associations(df): return S.association_tests(df)
@_c
def fisher22(df): return S.fisher_2x2_rv_transit(df)
@_c
def mw(df, variables, g, label): return S.mw_family(df, variables, g, label)
@_c
def kw(df, variables, g): return S.kruskal_family(df, variables, g)
@_c
def dunn(df, y, g): return S.dunn_test(df, y, g)
@_c
def sys_kw(df): return S.system_kruskal(df)
@_c
def era_kw(df): return S.era_kruskal(df)


@st.cache_resource(show_spinner=False, max_entries=8)
def _fits_cached(key, _df):
    f1, f1b = M.model_1(_df); return dict(m1=f1, m1b=f1b, m2=M.model_2(_df), m3=M.model_3(_df))


def fits(df):
    """Fitted OLS models for the sample (cached by content hash of the dataframe)."""
    import pandas as pd
    key = int(pd.util.hash_pandas_object(df[["pl_name", "log_mass", "log_rade"]], index=False).sum())
    return _fits_cached(key, df)


@st.cache_data(show_spinner="Fitting logistic model (profile-likelihood intervals, 10-fold CV)…", max_entries=4)
def logistic(df):
    r = M.logistic_analysis(df)
    if r is not None:     # drop fitted-model object (not hashable for the cache) -> keep tables only
        r = {k: v for k, v in r.items() if k != "model"}
    return r


@_c
def sens_flag(df): return M.sens_controversial(df)


@st.cache_data(show_spinner=False, max_entries=4)
def sens_extreme(df, cut=22.6):
    r = M.sens_extremes(df, cut)
    return {k: v for k, v in r.items() if k not in ("m1", "m1_nd")} | dict(m1_slope=float(r["m1"].res.params["log_rade"]), m1nd_slope=float(r["m1_nd"].res.params["log_rade"]),
                                                                        m1_n=int(r["m1"].res.nobs), m1nd_n=int(r["m1_nd"].res.nobs))
