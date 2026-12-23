"""A Statistical Investigation of Exoplanet Characteristics and Their Relationships with Host Stars.

Run with:  streamlit run app.py
"""
import importlib
import warnings

import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Exoplanet statistics", page_icon=None, layout="wide", initial_sidebar_state="expanded")

from utils.styling import inject_css  # noqa: E402
from utils.app_context import build_context, load_prepared  # noqa: E402

inject_css()
d = load_prepared()

PAGES = [  # (module, title, url path)
    ("overview", "Project overview", "overview"),
    ("data_quality", "Data exploration and quality", "data-quality"),
    ("descriptive_statistics", "Descriptive statistics", "descriptive"),
    ("inferential_statistics", "Inferential statistics", "inferential"),
    ("regression_models", "Regression models", "regression"),
    ("regression_diagnostics", "Regression diagnostics", "diagnostics"),
    ("logistic_regression", "Logistic regression", "logistic"),
    ("discovery_trends", "Discovery trends", "trends"),
    ("discovery_eras", "Discovery eras", "eras"),
    ("sensitivity_analysis", "Sensitivity and robustness", "sensitivity"),
    ("conclusions", "Findings and conclusions", "conclusions"),
]


def _make(module: str):
    def _run():
        try:
            importlib.import_module(f"views.{module}").render(CTX)
        except st.errors.StreamlitAPIException:
            raise
        except Exception as exc:  # keep the app usable when a filter leaves too little data for an analysis
            st.warning("This page could not be computed for the current sample (for example, too few records or only one group left after filtering). "
                       "Widen the filters or press Reset filters.")
            with st.expander("Technical detail"):
                st.exception(exc)
    return _run


with st.sidebar:
    st.markdown("### Exoplanet statistics")
    st.caption("Advanced Statistics project · NASA Exoplanet Archive")

pages = [st.Page(_make(m), title=t, url_path=u, default=(i == 0)) for i, (m, t, u) in enumerate(PAGES)]
pg = st.navigation(pages)
CTX = build_context(d)
pg.run()
