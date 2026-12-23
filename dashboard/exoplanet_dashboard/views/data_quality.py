"""Page 2 - Dataset exploration and data quality."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import cached as C, statistics as S
from utils.data_loader import NUM_VARS, VAR_INFO, LABEL, load_raw, axis_label
from utils.styling import (ACCENT, ACCENT2, BG2, MUTED, TEXT, WARN, download_df, kpi_row, note, page_header, plot, sample_banner, show_table, style_fig)
from utils.visualizations import bar_counts

ORIG = list(VAR_INFO.variable)


def render(ctx):
    d = ctx.filtered
    page_header("Data exploration and quality", "Understand the records before any statistics are run. Nothing is removed, imputed or recoded here except the one recode inherited from the R analysis (see Observations).")
    sample_banner(len(d), ctx.n_full, "Records shown", ctx.filters_active)
    tabs = st.tabs(["Preview", "Structure", "Missing values", "Patterns and complete cases", "Duplicates and uniqueness", "Categorical variables", "Observations"])

    # ------------------------------------------------------------------ preview
    with tabs[0]:
        c1, c2 = st.columns([3, 2])
        q = c1.text_input("Search planet, host star, method or facility", "", key="dq_search")
        cols = c2.multiselect("Columns", ORIG, default=ORIG[:12], key="dq_cols")
        t = d[ORIG]
        if q:
            m = t[["pl_name", "hostname", "discoverymethod", "disc_facility"]].astype(str).apply(lambda s: s.str.contains(q, case=False, na=False)).any(axis=1)
            t = t[m]
        kpi_row([("Rows", f"{len(t):,}", "after search"), ("Columns", f"{len(cols)}", f"of {len(ORIG)}"), ("Missing cells", f"{int(t[cols].isna().sum().sum()):,}" if cols else "0", "in the selected columns")])
        st.write("")
        if cols:
            show_table(t[cols], height=420, key="dq_preview", sig=6)
            download_df(t[cols], "exoplanets_filtered.csv", "Download these rows (CSV)", key="dl_dq_prev")
        st.caption("Click a column header to sort. The table toolbar has a built-in search and column visibility control.")

    # ------------------------------------------------------------------ structure
    with tabs[1]:
        info = VAR_INFO.copy(); x = d[ORIG]
        info["dtype"] = [str(x[v].dtype) for v in info.variable]; info["n_missing"] = [int(x[v].isna().sum()) for v in info.variable]
        info["pct_missing"] = (100 * info.n_missing / len(x)).round(2); info["n_unique"] = [int(x[v].nunique()) for v in info.variable]
        kpi_row([("Records", f"{len(x):,}", ""), ("Variables", f"{x.shape[1]}", "original columns"), ("Numeric", f"{sum(pd.api.types.is_numeric_dtype(x[c]) for c in x)}", "stored as numbers"),
                 ("Text", f"{sum(not pd.api.types.is_numeric_dtype(x[c]) for c in x)}", "stored as text")])
        st.write("")
        show_table(info[["variable", "description", "type", "unit", "group", "dtype", "n_missing", "pct_missing", "n_unique"]], height=620, key="dq_struct")
        download_df(info, "variable_overview.csv", key="dl_dq_struct")
        st.caption("Descriptions and units follow the R file's variable table and the supplied column notes. pl_controv_flag is stored as a decimal (0.0 / 1.0) because it contains missing values.")

    # ------------------------------------------------------------------ missing values
    with tabs[2]:
        mt = pd.DataFrame({"variable": ORIG, "n_missing": [int(d[v].isna().sum()) for v in ORIG]})
        mt["pct_missing"] = 100 * mt.n_missing / len(d); mt = mt.sort_values("pct_missing", ascending=False)
        shown = mt[mt.n_missing > 0]
        fig = go.Figure(go.Bar(y=shown.variable[::-1], x=shown.pct_missing[::-1], orientation="h", marker_color=ACCENT,
                               text=[f"{p:.1f}% ({n:,})" for p, n in zip(shown.pct_missing[::-1], shown.n_missing[::-1])], textposition="outside", cliponaxis=False))
        fig.update_xaxes(title="Percent of records missing", range=[0, max(shown.pct_missing.max() * 1.25, 5)])
        plot(style_fig(fig, max(300, 28 * len(shown) + 90), "Missing values by variable", legend=False), key="dq_missbar")
        no_miss = list(mt[mt.n_missing == 0].variable)
        if no_miss:
            st.caption(f"No missing values in: {', '.join(no_miss)}.")
        show_table(mt.assign(label=mt.variable.map(LABEL))[["variable", "label", "n_missing", "pct_missing"]], key="dq_misstab"); download_df(mt, "missing_values.csv", key="dl_dq_miss")
        note("Missing values are never treated as zero. Each analysis uses the records that have every variable it needs (complete cases for that analysis), and its sample size is shown with the result.")

    # ------------------------------------------------------------------ patterns
    with tabs[3]:
        isn = d[NUM_VARS].isna()
        pat = isn.value_counts().reset_index(name="n").sort_values("n", ascending=False).reset_index(drop=True)
        n_complete = int((~isn.any(axis=1)).sum())
        kpi_row([("Distinct missingness patterns", f"{len(pat):,}", "across 13 numeric variables"), ("Complete cases", f"{n_complete:,}", "all 13 numeric observed"), ("Share complete", f"{100 * n_complete / len(d):.1f}%", "of shown records")])
        top = st.slider("Patterns to display", 4, 30, 12, key="dq_npat")
        p = pat.head(top)
        z = p[NUM_VARS].astype(int).to_numpy()
        fig = go.Figure(go.Heatmap(z=z, x=NUM_VARS, y=[f"#{i + 1}  (n = {n:,})" for i, n in enumerate(p.n)], colorscale=[[0, "#2A2A2A"], [1, "#C9CED6"]], showscale=False, xgap=2, ygap=2,
                                   hovertemplate="%{x}: %{customdata}<extra></extra>", customdata=np.where(z == 1, "missing", "observed")))
        fig.update_yaxes(autorange="reversed"); fig.update_xaxes(tickangle=-35)
        plot(style_fig(fig, max(320, 26 * top + 140), "Most common missing-data patterns (light = missing, dark = observed)", legend=False, margin=dict(l=130, r=20, t=56, b=90)), key="dq_patfig")
        out = p.copy()
        for v in NUM_VARS:
            out[v] = np.where(out[v], "missing", "observed")
        show_table(out, key="dq_pattab"); download_df(pat.assign(**{v: np.where(pat[v], "missing", "observed") for v in NUM_VARS}), "missingness_patterns.csv", key="dl_dq_pat")

        st.markdown("### Complete-case sample sizes for each analysis")
        def cc(cols): return int(d[cols].notna().all(axis=1).sum())
        l_cols = ["pl_controv_flag", "log_per", "teff_k", "year_c", "method3"]
        rows = [("Mass-radius (pl_bmasse, pl_rade)", cc(["pl_bmasse", "pl_rade"])), ("Period-semi-major axis", cc(["pl_orbper", "pl_orbsmax"])), ("Eq. temp vs stellar Teff", cc(["pl_eqt", "st_teff"])),
                ("Eq. temp vs insolation", cc(["pl_eqt", "pl_insol"])), ("Stellar mass-radius", cc(["st_mass", "st_rad"])), ("Stellar age vs planet radius", cc(["st_age", "pl_rade"])),
                ("Linear model 1 (log mass ~ log radius)", cc(["log_mass", "log_rade"])), ("Linear model 2 (log Teq ~ ...)", int(((d.pl_eqt > 0) & (d.st_rad > 0) & d[["log_teff", "log_sma"]].notna().all(axis=1)).sum())),
                ("Linear model 3 (log radius ~ period, Teff, age, method)", cc(["log_rade", "log_per", "teff_k", "st_age", "method_grp"])), ("Logistic model (controversy flag)", cc(l_cols))]
        cct = pd.DataFrame(rows, columns=["analysis", "n"]); cct["pct_of_records"] = (100 * cct.n / len(d)).round(1)
        show_table(cct, key="dq_cc"); download_df(cct, "complete_case_counts.csv", key="dl_dq_cc")
        st.markdown("### Custom complete-case counter")
        pick = st.multiselect("Choose variables that an analysis would need", ORIG[3:], default=["pl_rade", "pl_bmasse"], key="dq_ccpick")
        if pick:
            n = cc(pick); st.markdown(f"**{n:,}** of {len(d):,} records ({100 * n / len(d):.1f}%) have all {len(pick)} selected variables observed.")

    # ------------------------------------------------------------------ duplicates
    with tabs[4]:
        dup_rows = int(d[ORIG].duplicated().sum()); dup_name = int(d.pl_name.duplicated().sum()); dup_pair = int(d.duplicated(["pl_name", "hostname"]).sum())
        kpi_row([("Unique planet names", f"{d.pl_name.nunique():,}", f"{len(d):,} rows"), ("Unique host stars", f"{d.hostname.nunique():,}", ""), ("Fully duplicated rows", f"{dup_rows}", "all 22 columns identical"),
                 ("Repeated planet names", f"{dup_name}", "same pl_name more than once"), ("Repeated planet-host pairs", f"{dup_pair}", "")])
        st.write("")
        rows_per_host = d.groupby("hostname").size(); sp = d.groupby("hostname").sy_pnum.first()
        cmp_ = pd.DataFrame({"rows_in_data": rows_per_host, "sy_pnum": sp}); mism = cmp_[cmp_.rows_in_data != cmp_.sy_pnum]
        c1, c2 = st.columns(2)
        with c1:
            vc = rows_per_host.value_counts().sort_index().rename_axis("planets_in_data").reset_index(name="host_stars")
            f = go.Figure(go.Bar(x=vc.planets_in_data.astype(str), y=vc.host_stars, marker_color=ACCENT, text=vc.host_stars, textposition="outside"))
            f.update_xaxes(title="Planet rows per host star"); f.update_yaxes(title="Host stars")
            plot(style_fig(f, 340, "Rows per host star", legend=False), key="dq_rows_host")
        with c2:
            st.markdown("**Host stars whose row count differs from sy_pnum**")
            st.write(f"{len(mism):,} of {len(cmp_):,} host stars have a different number of rows than their `sy_pnum` value"
                     + (" (expected when the extract was filtered, e.g. to rows with complete cleaning criteria)." if len(mism) else "."))
            show_table(mism.reset_index().head(200), height=280, key="dq_mism")
        note("`sy_pnum` and `sy_snum` are system-level values repeated on every planet row. Rows from the same system are therefore not statistically independent, which matters for the p-values of tests that treat each row as one observation.", "caution")

    # ------------------------------------------------------------------ categorical
    with tabs[5]:
        cv = st.selectbox("Categorical variable", ["discoverymethod", "method_grp", "disc_locale", "controv", "disc_facility", "sy_snum", "sy_pnum", "disc_year"], key="dq_cat")
        ordered = cv in ("sy_snum", "sy_pnum", "disc_year")
        ft = S.frequency(d.assign(**{cv: d[cv].astype(object) if cv in ("method_grp", "controv") else d[cv]}), cv, ordered_cum=ordered)
        ft[cv] = ft[cv].where(ft[cv].notna(), "Missing")
        if cv == "disc_facility":
            topn = st.slider("Facilities to chart", 5, 30, 15, key="dq_topfac"); chart = ft.head(topn)
        else:
            chart = ft
        c1, c2 = st.columns([3, 2])
        with c1:
            plot(bar_counts(chart.assign(**{cv: chart[cv].astype(str)}), cv, horizontal=not ordered or cv == "disc_year" and False, height=max(320, 26 * len(chart) + 100) if not ordered else 360,
                            title=f"Distribution of {cv}"), key="dq_catfig")
        with c2:
            show_table(ft, height=400, key="dq_cattab")
            download_df(ft, f"frequency_{cv}.csv", key="dl_dq_cat")

    # ------------------------------------------------------------------ observations
    with tabs[6]:
        raw = load_raw()
        obs = []
        n_g = int((raw.disc_locale == "ground").sum())
        obs.append(("Recode", f"{n_g} records had the lower-case label 'ground' in disc_locale; they are recoded to 'Ground' (as in the R analysis) so they are not counted as a separate category."))
        miss_loc = d.disc_locale.isna(); miss_flag = d.pl_controv_flag.isna()
        obs.append(("Missing locale / flag", f"{int(miss_loc.sum())} records lack disc_locale and {int(miss_flag.sum())} lack pl_controv_flag; {int((miss_loc & miss_flag).sum())} are missing both. They are excluded only from analyses that need those fields."))
        ecc = d.pl_orbeccen.dropna()
        obs.append(("Zero eccentricity", f"{int((ecc == 0).sum()):,} of {len(ecc):,} non-missing eccentricities ({100 * (ecc == 0).mean():.1f}%) are exactly 0. Some surveys fix eccentricity at 0 by assumption rather than measuring it, so zeros are not always measured circular orbits."))
        obs.append(("Non-positive values", f"pl_insol = 0 in {int((d.pl_insol == 0).sum())} records and st_age = 0 in {int((d.st_age == 0).sum())}. Logarithms need positive values: log10(insolation + 0.001) is used for insolation, and non-positive values are left out of log-scale Pearson correlations, as in the R code."))
        obs.append(("Implausible density", f"{int((d.pl_dens > 22.6).sum())} records report density above 22.6 g/cm³, higher than osmium, the densest common element. They are kept and examined in the sensitivity analysis rather than deleted."))
        dm = d[d.discoverymethod.isin(["Imaging", "Microlensing"]) & d.pl_orbsmax.notna()]
        obs.append(("Projected separation", f"{len(dm):,} records with a semi-major axis come from Imaging or Microlensing, where NASA may report a projected separation rather than a fitted semi-major axis. Orbit-size results should be read with that in mind."))
        obs.append(("Mass definition", f"pl_bmasse is a true mass or M sin i depending on the method (e.g. {int((d.discoverymethod == 'Radial Velocity').sum()):,} Radial Velocity records usually give M sin i), so mass comparisons across methods mix definitions."))
        for v in ["pl_rade", "pl_bmasse", "pl_orbper", "pl_orbsmax"]:
            pass
        sk = {v: S.skew(d[v].dropna()) for v in ["pl_rade", "pl_bmasse", "pl_orbper", "pl_orbsmax"] if d[v].notna().sum() > 3}
        obs.append(("Skewness", "Raw-scale skewness: " + ", ".join(f"{k} {v:.1f}" for k, v in sk.items()) + ". Strong right skew is why medians, rank tests and log10 scales are used."))
        yr = int(d.disc_year.max()); n_y = int((d.disc_year == yr).sum())
        if yr >= 2026:
            obs.append(("Incomplete year", f"{yr} contains {n_y:,} records but was still in progress when the data were extracted, so its count is not comparable with a full year."))
        obs.append(("Non-independence", "Planets in the same system share a host star and system-level values, so rows are not independent observations."))
        for h, t in obs:
            st.markdown(f'<div class="xp-note"><b>{h}.</b> {t}</div>', unsafe_allow_html=True)
