"""Page 1 - Project overview."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils import cached as C, findings as F, statistics as S
from utils.data_loader import VAR_INFO
from utils.styling import (ACCENT, ACCENT2, METHOD_COLORS, kpi_row, note, plot, sample_banner, show_table, style_fig)

RQ = [("RQ1", F.RQ_FOCUS["RQ1"]), ("RQ2", F.RQ_FOCUS["RQ2"]), ("RQ3", F.RQ_FOCUS["RQ3"]), ("RQ4", F.RQ_FOCUS["RQ4"]), ("RQ5", F.RQ_FOCUS["RQ5"]), ("RQ6", F.RQ_FOCUS["RQ6"])]


def render(ctx):
    d = ctx.filtered
    st.markdown('<div class="xp-kicker">Advanced Statistics project</div>', unsafe_allow_html=True)
    st.markdown('<div class="xp-title">A Statistical Investigation of Exoplanet Characteristics and Their Relationships with Host Stars</div>', unsafe_allow_html=True)
    st.markdown('<div class="xp-lede">This dashboard reproduces the full analysis of confirmed exoplanet records from the NASA Exoplanet Archive: '
                'descriptive statistics, correlation and group comparisons, regression and logistic models, discovery trends, and sensitivity checks. '
                'Every figure and table is calculated from the uploaded dataset when the page loads.</div>', unsafe_allow_html=True)
    st.write("")
    sample_banner(len(d), ctx.n_full, "Showing", ctx.filters_active, "Headline findings below use the "
                  + ("filtered" if ctx.stat_uses_filters else "complete") + " dataset")

    n_pl = d.pl_name.nunique(); n_h = d.hostname.nunique()
    kpi_row([("Records", f"{len(d):,}", f"{ctx.n_full:,} in full dataset"), ("Variables", f"{len(VAR_INFO)}", "22 original columns"),
             ("Unique planets", f"{n_pl:,}", "distinct planet names"), ("Host stars", f"{n_h:,}", "distinct host names"),
             ("Discovery years", f"{int(d.disc_year.min())}–{int(d.disc_year.max())}", f"{d.disc_year.nunique()} distinct years")])
    st.write("")
    kpi_row([("Discovery methods", f"{d.discoverymethod.nunique()}", "grouped into 5 for testing"), ("Facilities", f"{d.disc_facility.nunique()}", "distinct discovery facilities"),
             ("Multi-planet systems", f"{100 * (d.sy_pnum > 1).mean():.1f}%", "records with sy_pnum > 1"),
             ("Controversial flags", f"{int((d.pl_controv_flag == 1).sum())}", "records with disputed status"),
             ("Complete cases", f"{int(d[S.__dict__.get('DESC', ['pl_rade','pl_bmasse','pl_dens','pl_orbper','pl_orbsmax','pl_orbeccen','pl_eqt','pl_insol','st_teff','st_mass','st_rad','st_age','sy_dist'])].notna().all(axis=1).sum()):,}", "all 13 numeric variables observed")])

    st.markdown("## At a glance")
    c1, c2 = st.columns([3, 2])
    yr = S.annual_table(d)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=yr.disc_year, y=yr.n, name="Planets per year", marker_color=ACCENT, opacity=.9), secondary_y=False)
    fig.add_trace(go.Scatter(x=yr.disc_year, y=yr.cumulative, name="Cumulative", line=dict(color=ACCENT2, width=2)), secondary_y=True)
    fig.update_yaxes(title="Planets discovered", secondary_y=False); fig.update_yaxes(title="Cumulative planets", secondary_y=True, showgrid=False)
    with c1:
        plot(style_fig(fig, 360, "Discoveries by year"), key="ov_year")
    mt = d.discoverymethod.value_counts().rename_axis("m").reset_index(name="n").head(6)
    with c2:
        f2 = go.Figure(go.Bar(y=mt.m[::-1], x=mt.n[::-1], orientation="h", marker_color=ACCENT, text=[f"{v:,}" for v in mt.n[::-1]], textposition="outside", cliponaxis=False))
        f2.update_xaxes(range=[0, mt.n.max() * 1.25])
        plot(style_fig(f2, 360, "Records by discovery method", legend=False), key="ov_method")
    if d.disc_year.max() >= 2026:
        note("The final year in the data (2026) was still in progress when the extract was taken, so its count is incomplete.", "caution")

    st.markdown("## Research objectives and questions")
    st.write("The project asks how exoplanet properties are distributed, how they relate to one another and to their host stars, how they differ by discovery method, "
             "how discoveries have changed over time, and how they relate to system structure. Each research question is answered on the pages indicated.")
    pages = {"RQ1": "Descriptive statistics", "RQ2": "Inferential statistics, Regression models", "RQ3": "Inferential statistics, Regression models",
             "RQ4": "Inferential statistics, Logistic regression", "RQ5": "Discovery trends, Discovery eras", "RQ6": "Inferential statistics"}
    show_table(pd.DataFrame([dict(Question=k, Focus=v, Pages=pages[k]) for k, v in RQ]), key="ov_rq")

    st.markdown("## Statistical methods used")
    show_table(pd.DataFrame([
        ("Describing distributions", "N, mean, median, SD, quartiles, percentiles, skewness, excess kurtosis; IQR outlier screening", "Descriptive statistics"),
        ("Relationships between variables", "Spearman and log10-scale Pearson correlation, Fisher-z intervals, Holm correction", "Inferential statistics"),
        ("Group comparisons", "Mann-Whitney U, Kruskal-Wallis with Dunn post-hoc, rank-biserial and eta-squared effect sizes, Levene", "Inferential statistics, Discovery eras"),
        ("Categorical association", "Chi-square, Fisher exact / Monte-Carlo, Cramér's V", "Inferential statistics"),
        ("Linear regression", "OLS on log10 scales with HC3 robust errors, nested F-test, VIF, RESET, Breusch-Pagan, Shapiro-Wilk, Cook's distance", "Regression models and diagnostics"),
        ("Logistic regression", "Odds ratios with profile-likelihood intervals, ROC / DeLong AUC, 10-fold cross-validation, likelihood-ratio test", "Logistic regression"),
        ("Robustness", "Controversial-record and extreme-observation sensitivity analyses", "Sensitivity and robustness")],
        columns=["Purpose", "Methods", "Where"]), key="ov_methods")

    st.markdown("## Headline findings")
    sample_banner(len(ctx.stat), ctx.n_full, "Findings computed from", ctx.stat_uses_filters and len(ctx.stat) != ctx.n_full)
    try:
        with st.spinner("Computing findings…"):
            rows = F.rq_table(ctx.stat)
    except F.InsufficientData as e:
        st.info(str(e) + " Widen the filters or press Reset filters to see the headline findings."); rows = []
    for r in rows:
        with st.container(border=True):
            st.markdown(f"**{r['rq']}** · {r['conclusion']}")
            st.caption(r["evidence"])
    note("These are associations measured in a catalogue of detected planets. Differences between groups mostly reflect how planets were detected, "
         "and statistical significance in a sample of thousands does not by itself mean a relationship is large or causal. Full detail is on the Findings and conclusions page.")

    st.markdown("## Dataset description")
    st.write("Source: NASA Exoplanet Archive (Planetary Systems table), cleaned extract supplied with the project. Each row is one planet; system-level fields such as the number of planets "
             "are repeated for every planet in that system.")
    show_table(VAR_INFO.rename(columns={"variable": "Variable", "description": "Meaning", "type": "Type", "unit": "Unit", "group": "Group"}), height=360, key="ov_vars")
