"""Page 3 - Descriptive statistics."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils import cached as C, statistics as S
from utils.data_loader import NUM_VARS, LABEL, UNIT, axis_label
from utils.styling import ACCENT, ACCENT2, WARN, download_df, kpi_row, note, page_header, plot, sample_banner, show_table, style_fig
from utils.visualizations import bar_counts, boxplot, histogram

LOG_OK = [v for v in NUM_VARS if v not in ("pl_orbeccen",)]   # eccentricity has many exact zeros


def _opt(v): return f"{LABEL[v]} [{v}]"


def render(ctx):
    d = ctx.filtered
    page_header("Descriptive statistics", "Research question 1: how are radius, mass, density, orbital period and the other measured quantities distributed? "
                "Statistics use all non-missing values of each variable, so N differs between variables.")
    sample_banner(len(d), ctx.n_full, "Records in scope", ctx.filters_active)
    tabs = st.tabs(["A. Numerical summary", "B. Distributions", "C. Boxplots", "D. Categorical frequencies", "E. Outlier screening"])

    with tabs[0]:
        sel = st.multiselect("Variables", NUM_VARS, default=NUM_VARS, format_func=_opt, key="ds_vars")
        if sel:
            t = C.describe(d, sel); t.insert(1, "label", t.variable.map(LABEL)); t.insert(2, "unit", t.variable.map(UNIT))
            show_table(t, key="ds_tab", sig=4); download_df(t, "descriptive_statistics.csv", key="dl_ds")
            big = t[t.skewness > 1].variable.tolist()
            note(f"<b>Reading the table.</b> Skewness is moment-based and excess kurtosis is kurtosis minus 3 (0 for a normal distribution). "
                 f"{len(big)} of {len(t)} variables have skewness above 1 ({', '.join(big)}), and for these the mean exceeds the median, so the median describes a typical planet better.")
        st.markdown("### Skewness after log10 transformation")
        lt = C.log_skew(d); show_table(lt, key="ds_logskew")
        st.caption("Smaller absolute skewness after log10 is the reason the correlation and regression analyses work on log10 scales.")

    with tabs[1]:
        c1, c2, c3 = st.columns([3, 1, 1])
        v = c1.selectbox("Variable", NUM_VARS, format_func=_opt, key="ds_histvar")
        bins = c2.slider("Bins", 10, 150, 60, key="ds_bins")
        clip = c3.checkbox("Clip original scale at 99th percentile", value=False, key="ds_clip", help="Display only: statistics are unchanged.")
        x = d[v].dropna()
        xo = x[x <= x.quantile(.99)] if clip else x
        a, b = st.columns(2)
        with a:
            plot(histogram(xo, "Original scale", axis_label(v), bins, ACCENT), key="ds_h1")
        pos = x[x > 0] if v != "pl_insol" else (x + 1e-3)
        with b:
            if v == "pl_orbeccen":
                st.info("Eccentricity has many exact zeros, so a log10 scale is not meaningful. The original scale is shown.")
            else:
                lx = np.log10(pos[pos > 0])
                plot(histogram(lx, "log10 scale" + (" of (value + 0.001)" if v == "pl_insol" else ""), "log10 " + axis_label(v), bins, ACCENT2), key="ds_h2")
        kpi_row([("N", f"{len(x):,}", "non-missing"), ("Median", f"{x.median():.4g}", ""), ("Mean", f"{x.mean():.4g}", ""), ("Skewness", f"{S.skew(x):.2f}", "original scale"),
                 ("Log10 skewness", f"{S.skew(np.log10(pos[pos > 0])):.2f}" if v != "pl_orbeccen" else "NA", "")])
        st.caption("Radius, mass and orbital period are the three variables histogrammed in the R analysis; all other variables are available here for comparison.")

    with tabs[2]:
        mode = st.radio("View", ["Planetary variables (R Fig 2)", "Temperature, stellar mass and age (R Fig 2b)", "Custom variable and grouping"], horizontal=True, key="ds_boxmode")
        if mode.startswith("Planetary"):
            cols = st.columns(4)
            for c, v in zip(cols, ["pl_rade", "pl_bmasse", "pl_orbper", "pl_orbsmax"]):
                with c: plot(boxplot(d, v, log_y=True, height=360, title=LABEL[v]), key=f"ds_b_{v}")
            st.caption("Log10 axes; units differ by variable and are shown on each axis. Each box shows the median, quartiles and Tukey whiskers (1.5 × IQR); points beyond the whiskers are not necessarily errors.")
        elif mode.startswith("Temperature"):
            cols = st.columns(4)
            for c, v in zip(cols, ["pl_eqt", "st_teff", "st_mass", "st_age"]):
                with c: plot(boxplot(d[d[v] > 0] if v in d else d, v, log_y=True, height=360, title=LABEL[v]), key=f"ds_b2_{v}")
            st.caption("Only strictly positive values are shown on the log axis (as in the R figure).")
        else:
            c1, c2, c3 = st.columns(3)
            v = c1.selectbox("Variable", NUM_VARS, format_func=_opt, key="ds_bv")
            g = c2.selectbox("Group by", ["None", "method_grp", "disc_locale", "era", "pnum_grp", "snum_grp", "controv"], key="ds_bg")
            lg = c3.checkbox("Log10 axis", True, key="ds_blog")
            dd = d[d[v] > 0] if lg else d
            order = None if g == "None" else (list(dd[g].cat.categories) if isinstance(dd[g].dtype, pd.CategoricalDtype) else sorted(dd[g].dropna().unique()))
            plot(boxplot(dd, v, None if g == "None" else g, lg, f"{LABEL[v]}" + ("" if g == "None" else f" by {g}"), 460, order=order), key="ds_bcustom")
            if g != "None":
                show_table(S.group_summary(d, v, g), key="ds_bgtab")

    with tabs[3]:
        fv = st.selectbox("Categorical variable", ["discoverymethod", "disc_locale", "controv", "disc_year", "sy_snum", "sy_pnum", "disc_facility"],
                          format_func={"discoverymethod": "Discovery method", "disc_locale": "Discovery location", "controv": "Controversy status", "disc_year": "Discovery year",
                                       "sy_snum": "Stars per system", "sy_pnum": "Planets per system", "disc_facility": "Discovery facility"}.get, key="ds_catvar")
        ordered = fv in ("disc_year", "sy_snum", "sy_pnum")
        dd = d.assign(**{fv: d[fv].astype(object)}) if fv == "controv" else d
        ft = S.frequency(dd, fv, ordered_cum=ordered or fv == "disc_facility")
        if fv == "disc_facility":
            ft = ft.assign(CumFreq=ft.Frequency.cumsum(), CumPercent=ft.Percent.cumsum().round(2))
        ft[fv] = ft[fv].where(ft[fv].notna(), "Missing")
        n = st.slider("Categories to chart", 5, 40, 15, key="ds_nfac") if fv in ("disc_facility", "disc_year") else len(ft)
        ch = ft.head(n) if fv == "disc_facility" else ft
        c1, c2 = st.columns([3, 2])
        with c1:
            if fv == "disc_year":
                f = go.Figure(go.Bar(x=ft[fv], y=ft.Frequency, marker_color=ACCENT)); f.update_xaxes(title="Discovery year"); f.update_yaxes(title="Planets")
                plot(style_fig(f, 380, "Planets by discovery year", legend=False), key="ds_catfig")
            else:
                plot(bar_counts(ch.assign(**{fv: ch[fv].astype(str)}), fv, horizontal=not ordered, height=max(320, 26 * len(ch) + 100) if not ordered else 360, title=None), key="ds_catfig")
        with c2:
            show_table(ft, height=420, key="ds_cattab"); download_df(ft, f"frequency_{fv}.csv", key="dl_ds_cat")
        if fv == "disc_year" and d.disc_year.max() >= 2026:
            note("The final year is incomplete (the data were extracted during 2026).", "caution")
        if fv == "disc_locale":
            note("Locale 'Missing' records are shown as their own row so they are visible; they are excluded only from analyses that use locale.")

    with tabs[4]:
        ot = C.outliers(d, NUM_VARS)
        kpi_row([("Variables screened", f"{ot[ot.scale == 'raw'].shape[0]}", "raw scale"), ("Flagged (raw, total)", f"{int(ot[ot.scale == 'raw'].n_outliers.sum()):,}", "variable-wise counts"),
                 ("Flagged (log10, total)", f"{int(ot[ot.scale == 'log10'].n_outliers.sum()):,}", "6 variables")])
        st.write("")
        show_table(ot, key="ds_outtab"); download_df(ot, "iqr_outlier_screening.csv", key="dl_ds_out")
        note("<b>Statistical outliers are not errors.</b> A value outside the Tukey fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR) is only unusual relative to the rest of the sample. "
             "In strongly skewed astronomical data many genuine planets (hot Jupiters, very long periods) fall outside the fences on the raw scale, and far fewer do after log10. "
             "Records are flagged for scientific review, never deleted.", "caution")
        c1, c2 = st.columns([1, 3])
        v = c1.selectbox("Inspect variable", NUM_VARS, format_func=_opt, key="ds_outvar")
        scale = c1.radio("Scale", ["Original", "log10"], key="ds_outscale") if v != "pl_orbeccen" else "Original"
        x = d[v].dropna()
        if scale == "log10":
            x = np.log10((x + (1e-3 if v == "pl_insol" else 0)).where(lambda s: s > 0).dropna())
        r = S.iqr_row(v, x)
        with c2:
            plot(histogram(x, f"{v} ({scale})", axis_label(v) if scale == "Original" else "log10 " + axis_label(v), 70, ACCENT, 320, (r["lower_fence"], r["upper_fence"])), key="ds_outfig")
        kpi_row([("Lower fence", f"{r['lower_fence']:.4g}", ""), ("Upper fence", f"{r['upper_fence']:.4g}", ""), ("Flagged", f"{r['n_outliers']:,}", f"{r['pct_outliers']}% of {r['N']:,}")])
        st.markdown("#### Extreme observations for scientific review")
        c1, c2 = st.columns(2)
        cols = ["pl_name", "discoverymethod", v] + [c for c in ["pl_rade", "pl_bmasse", "pl_orbper"] if c != v]
        with c1:
            st.caption(f"Ten highest {v}"); show_table(d.nlargest(10, v)[cols], key="ds_hi", sig=6)
        with c2:
            st.caption(f"Ten lowest {v}"); show_table(d.nsmallest(10, v)[cols], key="ds_lo", sig=6)
        st.markdown("#### Records flagged in the R analysis (top three by period, density and equilibrium temperature)")
        show_table(S.extreme_records(d), key="ds_extreme", sig=6)
