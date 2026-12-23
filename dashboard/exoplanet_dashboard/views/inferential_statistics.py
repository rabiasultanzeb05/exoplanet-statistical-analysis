"""Page 4 - Inferential statistics."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from utils import cached as C, interpretation as I, statistics as S
from utils.data_loader import CM_VARS, LABEL, axis_label
from utils.styling import ACCENT, ACCENT2, METHOD_COLORS, WARN, download_df, kpi_row, note, page_header, plot, sample_banner, show_table, style_fig, fmt_p
from utils.visualizations import boxplot, forest, heatmap, scatter_fit


def render(ctx):
    d = ctx.stat
    page_header("Inferential statistics", "Hypothesis tests and association measures from the R analysis. Significance level α = 0.05 throughout; Holm adjustment is applied wherever the R code applies it.")
    sample_banner(len(d), ctx.n_full, "Records analysed", ctx.stat_uses_filters and len(d) != ctx.n_full,
                  "Sidebar filters " + ("are applied to this page" if ctx.stat_uses_filters else "do not change this page (switch on in the sidebar)"))
    tabs = st.tabs(["A. Correlation", "B. Mass-radius by method", "C. Group comparisons", "D. Categorical association", "E. Assumption checks", "F. Test interpretation"])
    cor = C.correlations(d)

    # ------------------------------------------------------------------ A
    with tabs[0]:
        st.markdown("### Correlation results (R Table 7)")
        t = cor.drop(columns=["x", "y"]).copy()
        t["linked"] = t.linked.map({True: "yes", False: ""})
        show_table(t, key="inf_cor", sig=4); download_df(cor, "correlation_results.csv", key="dl_inf_cor")
        note("<b>Linked variables.</b> Pairs marked * in the R file (period-semi-major axis, semi-major axis-temperature, temperature-insolation, stellar temperature-planet temperature) "
             "are tied together by definition or physical formula (Kepler's third law, energy balance), so strong correlations there are expected, not independent discoveries. "
             "Planet density is computed from mass and radius, so density-radius is flagged in the same way here. Pearson r is computed on log10 values where the R code does so, using only strictly positive values (N_pearson).")
        st.caption("Spearman 95% CI uses the Fisher z transform with standard error √((1 + ρ²/2)/(n − 3)); Pearson CI uses Fisher z with 1/√(n − 3). Holm adjustment is over the 16 pairs.")

        st.markdown("### Spearman correlation matrix (R Table 8 / Fig 6)")
        r, n, p = C.corr_matrix(d, CM_VARS)
        plot(heatmap(r, p, n, LABEL), key="inf_heat")
        st.caption("Lower triangle, pairwise-complete observations. Coefficients are shown only where p < 0.05 (unadjusted, as in R's corrplot). Hover for each pair's n and p.")
        with st.expander("Matrix tables (coefficients, pairwise N, p-values)"):
            sub = st.radio("Show", ["Spearman rho", "Pairwise N", "p-values"], horizontal=True, key="inf_mat")
            M = {"Spearman rho": r, "Pairwise N": n, "p-values": p}[sub].copy()
            show_table(M.reset_index(names="variable"), key="inf_mattab", sig=3)
            download_df(M.reset_index(names="variable"), "spearman_matrix.csv", key="dl_inf_mat")

        st.markdown("### Individual scatterplots")
        c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
        pair = c1.selectbox("Pair", list(cor.pair), key="inf_pair"); row = cor[cor.pair == pair].iloc[0]
        lx = c2.checkbox("log x", [q for q in S.COR_PAIRS if q[4] == pair][0][2], key="inf_lx"); ly = c3.checkbox("log y", [q for q in S.COR_PAIRS if q[4] == pair][0][3], key="inf_ly")
        col = c4.checkbox("Colour by method", True, key="inf_col")
        plot(scatter_fit(d, row.x, row.y, "method_grp" if col else None, lx, ly, True, f"{pair.rstrip('*')} (N = {int(row.N):,})", 480), key="inf_scatter")
        if pd.notna(row.spearman_rho):
            note(f"<b>{row['strength'].capitalize()} {'positive' if row.spearman_rho > 0 else 'negative'} monotonic association</b> (Spearman ρ = {row.spearman_rho:.3f}, 95% CI {row.rho_CI_low:.3f} to {row.rho_CI_high:.3f}; Holm p = {fmt_p(row.spearman_p_holm)}). "
                 + ("This pair is linked by definition or physics. " if row.linked else "") + "The line is an ordinary least-squares trend on the plotted scale; it describes association, not cause.", "result")

    # ------------------------------------------------------------------ B
    with tabs[1]:
        mr = C.mr_by_method(d)
        st.markdown("### Mass-radius association within each discovery method (R Table 7b)")
        st.caption("Methods with at least 5 planets that have both mass and radius.")
        c1, c2 = st.columns([2, 3])
        with c1:
            show_table(mr, key="inf_mr"); download_df(mr, "mass_radius_by_method.csv", key="dl_inf_mr")
        with c2:
            f = go.Figure()
            f.add_trace(go.Bar(x=mr.discoverymethod, y=mr.spearman_rho, name="Spearman ρ", marker_color=ACCENT))
            f.add_trace(go.Bar(x=mr.discoverymethod, y=mr.r2_log_log, name="R² (log-log)", marker_color=ACCENT2))
            f.update_layout(barmode="group"); f.update_yaxes(title="Value", range=[min(0, mr.spearman_rho.min() - .05), 1.05])
            plot(style_fig(f, 340, "Strength of mass-radius association by method"), key="inf_mrbar")
        meths = list(mr.discoverymethod)
        sel = st.multiselect("Methods to plot", meths, default=meths[:4], key="inf_mrsel")
        x = d[d.discoverymethod.isin(sel)].copy(); x["discoverymethod"] = x.discoverymethod.astype(str)
        plot(scatter_fit(x, "pl_rade", "pl_bmasse", "discoverymethod", True, True, False, "Mass versus radius by discovery method (log-log)", 470), key="inf_mrscat")
        note("Where a method shows a weak relationship (small N or a narrow range of radii, as for Microlensing and Imaging whose masses and radii come from models rather than direct measurements), "
             "the pooled mass-radius correlation should not be assumed to hold within that method. Within-method coefficients use few observations and carry wide uncertainty.", "caution")

    # ------------------------------------------------------------------ C
    with tabs[2]:
        sub = st.radio("Comparison", ["Controversial vs not (Mann-Whitney)", "Ground vs space (Mann-Whitney)", "Across discovery methods (Kruskal-Wallis)",
                                      "Across planets per system (Kruskal-Wallis)", "Single vs multiple star systems (Mann-Whitney)"], key="inf_sub")
        if sub.startswith("Controversial"):
            mw = C.mw(d, S.MW_VARS, "controv", "Controversial vs not")
            _mw_view(mw, d, "controv", "inf_mw1")
        elif sub.startswith("Ground"):
            dg = d[d.disc_locale.isin(["Ground", "Space"])].copy(); dg["disc_locale"] = dg.disc_locale.astype(str)
            mw = C.mw(dg, S.MW_VARS, "disc_locale", "Ground vs Space")
            _mw_view(mw, dg, "disc_locale", "inf_mw2")
        elif sub.startswith("Single"):
            mw = C.mw(d, ["pl_rade", "pl_orbper", "pl_orbsmax", "st_teff", "st_mass", "sy_dist"], "snum_grp", "Single vs multiple star systems")
            _mw_view(mw, d, "snum_grp", "inf_mw3")
        elif sub.startswith("Across discovery"):
            _kw_view(d, "method_grp", S.KW_VARS, "inf_kwm", "discovery method group")
        else:
            _kw_view(d, "pnum_grp", S.SYS_VARS, "inf_kwp", "planets-per-system group", spearman="sy_pnum")

    # ------------------------------------------------------------------ D
    with tabs[3]:
        res, tabs_ = C.associations(d)
        st.markdown("### Tests of independence (R Table 11)")
        show_table(res.drop(columns=["yates"]), key="inf_assoc", sig=4); download_df(res, "categorical_association.csv", key="dl_inf_assoc")
        st.caption("Chi-square uses Yates' correction only for 2×2 tables (as R's chisq.test). Monte-Carlo and simulated-Fisher p-values use 20,000 random tables with fixed margins and cannot go below 1/20,001. "
                   "Fisher is exact for tables of up to 6 cells and simulated for larger ones (the R rule). p_holm_primary adjusts the Fisher p-value where any expected count is below 5, otherwise the chi-square p-value.")
        if res.empty:
            st.warning("Each table needs at least two categories in both variables; the current filters leave fewer. Widen the filters or press Reset filters.")
            st.stop()
        key = st.selectbox("Contingency table", list(res.test), key="inf_ct")
        tab = tabs_[key]
        chi, pp, dof, exp = stats.chi2_contingency(tab.to_numpy(float), correction=(tab.shape == (2, 2)))
        a, b = st.columns(2)
        with a:
            st.markdown("**Observed counts (with totals)**")
            o = tab.copy(); o["Total"] = o.sum(axis=1); o.loc["Total"] = o.sum(); show_table(o.reset_index(names=" "), key="inf_obs", index=False)
        with b:
            st.markdown("**Expected counts under independence**")
            e = pd.DataFrame(exp, index=tab.index, columns=tab.columns).round(2); show_table(e.reset_index(names=" "), key="inf_exp", index=False)
        prop = tab.div(tab.sum(axis=1), axis=0) * 100
        f = go.Figure()
        for i, c in enumerate(prop.columns):
            f.add_trace(go.Bar(x=prop.index.astype(str), y=prop[c], name=str(c), marker_color=[ACCENT, ACCENT2, "#5E6F82", WARN][i % 4]))
        f.update_layout(barmode="stack"); f.update_yaxes(title="Percent of row"); f.update_xaxes(title=tab.index.name)
        plot(style_fig(f, 340, f"Row percentages: {key}"), key="inf_ctfig")
        r_ = res[res.test == key].iloc[0]
        note(f"<b>Result.</b> χ² = {r_.chi_sq:,.2f} (df = {r_.df}), Cramér's V = {r_.cramers_V:.3f} ({r_.V_magnitude}). {r_.cells_expected_lt5} of {exp.size} cells have expected counts below 5. "
             "Cramér's V measures strength of association from 0 (none) to 1 (perfect); it is the figure to read alongside the p-value because large samples make small associations significant.", "result")
        f22 = C.fisher22(d)
        if f22:
            st.markdown("### 2×2 Fisher exact test: Radial Velocity vs Transit and controversy flag (R Table 11f)")
            c1, c2 = st.columns([2, 3])
            with c1: show_table(f22["table"].reset_index(names="method"), key="inf_f22")
            with c2:
                st.markdown(f"Odds ratio **{f22['odds_ratio']:.2f}** (95% CI {f22['ci_low']:.2f} to {f22['ci_high']:.2f}), p = {fmt_p(f22['p'])}. "
                            "The odds ratio is the conditional maximum-likelihood estimate used by R's fisher.test, and is oriented as (Transit not flagged × RV flagged) ÷ (Transit flagged × RV not flagged), i.e. odds of a flag for RV relative to Transit.")

    # ------------------------------------------------------------------ E
    with tabs[4]:
        st.markdown("### Normality: Shapiro-Wilk (R Table 9)")
        nt = C.normality(d); show_table(nt, key="inf_norm")
        st.caption("A random subsample of up to 5,000 values is tested (Shapiro-Wilk's limit). The R code uses set.seed(2026) with R's generator; Python uses its own generator with seed 2026, so the subsample, and hence W and p, differ slightly from R.")
        st.markdown("### Equal variances: Levene / Brown-Forsythe across method groups (R Table 10)")
        lv = C.levene(d); show_table(lv, key="inf_lev")
        note("Heavily skewed variables and unequal group spread are the reason rank-based tests (Mann-Whitney, Kruskal-Wallis) were chosen. Shapiro-Wilk is extremely sensitive at large N, "
             "so skewness and plots should be read with it; a significant result does not by itself say how non-normal the data are.")

    # ------------------------------------------------------------------ F
    with tabs[5]:
        cat = _catalog(d, cor)
        st.markdown("### Every hypothesis test in one table")
        fam = st.multiselect("Test family", sorted(cat.family.unique()), default=sorted(cat.family.unique()), key="inf_fam")
        rqf = st.multiselect("Research question", sorted(cat.rq.unique()), default=sorted(cat.rq.unique()), key="inf_rqf")
        view = cat[cat.family.isin(fam) & cat.rq.isin(rqf)]
        show_table(view[["rq", "family", "comparison", "test", "statistic", "df", "p", "p_adj", "adj", "alpha", "effect", "n", "decision"]], height=360, key="inf_cat", sig=4)
        download_df(cat, "hypothesis_tests_full.csv", key="dl_inf_cat")
        if len(view):
            pick = st.selectbox("Open a test for the full write-up", list(view.comparison + "  |  " + view.family), key="inf_pick")
            r_ = view.iloc[list((view.comparison + "  |  " + view.family)).index(pick)]
            with st.container(border=True):
                st.markdown(f"#### {r_.comparison}")
                st.markdown(f"**Question.** {r_.question}")
                c1, c2 = st.columns(2)
                c1.markdown(f"**Null hypothesis (H0).** {r_.H0}"); c2.markdown(f"**Alternative (H1).** {r_.H1}")
                kpi_row([("Test", r_.test.split(" (")[0], ""), ("Statistic", r_.statistic, f"df = {r_.df}"), ("p-value", fmt_p(r_.p), "unadjusted"),
                         ("Adjusted p", fmt_p(r_.p_adj) if pd.notna(r_.p_adj) else "NA", r_.adj), ("Effect size", r_.effect, "")])
                st.write("")
                st.markdown(f"**Significance level.** α = {r_.alpha}.  **Decision.** {r_.decision} (based on the adjusted p-value where one exists).  **Sample size.** {r_.n:,}.")
                note(r_.interpretation, "result")


def _catalog(d, cor):
    rows = I.correlation_rows(cor, "spearman") + I.correlation_rows(cor, "pearson")
    mf = C.mw(d, S.MW_VARS, "controv", "Controversial vs not"); dg = d[d.disc_locale.isin(["Ground", "Space"])].copy(); dg["disc_locale"] = dg.disc_locale.astype(str)
    mg = C.mw(dg, S.MW_VARS, "disc_locale", "Ground vs Space"); ms = C.mw(d, ["pl_rade", "pl_orbper", "pl_orbsmax", "st_teff", "st_mass", "sy_dist"], "snum_grp", "Single vs multiple star systems")
    rows += I.mw_rows(mf, "RQ4", "Holm (8 variables)") + I.mw_rows(mg, "RQ5", "Holm (8 variables)") + I.mw_rows(ms, "RQ6", "Holm (6 variables)")
    rows += I.kw_rows(C.kw(d, S.KW_VARS, "method_grp"), "RQ4", "discovery method", "Holm (5 variables)")
    rows += I.kw_rows(C.kw(d, S.SYS_VARS, "pnum_grp"), "RQ6", "planets per system", "Holm (7 variables)")
    rows += I.kw_rows(C.era_kw(d), "RQ5", "discovery era", "Holm (5 variables)")
    res, _ = C.associations(d); rows += I.assoc_rows(res)
    f22 = C.fisher22(d)
    if f22: rows.append(I.fisher_row(f22))
    rows += I.assumption_rows(C.levene(d), C.normality(d))
    return I.to_frame(rows)


def _mw_view(mw, data, g, key):
    if mw.empty:
        st.warning("Not enough records in both groups for this comparison with the current filters."); return
    st.markdown(f"### Mann-Whitney U tests ({mw.comparison.iloc[0]}; R Table 12/14c)")
    show_table(mw.drop(columns=["comparison"]), key=key + "t", sig=4); download_df(mw, f"mann_whitney_{key}.csv", key="dl_" + key)
    st.caption("Normal approximation with continuity correction (R's wilcox.test exact = FALSE). Rank-biserial r = (U1 − U2)/(n1·n2); positive means group 1 tends to be larger. "
               "Its interval uses a Fisher-z approximation with SE = √(2(n1+n2+1)/(3·n1·n2)), reimplemented in Python and not checked against R's effectsize package. Holm adjustment across the variables listed.")
    v = st.selectbox("Variable to plot", list(mw.variable), key=key + "v")
    order = list(data[g].cat.categories) if isinstance(data[g].dtype, pd.CategoricalDtype) else sorted(data[g].dropna().unique())
    plot(boxplot(data[data[v] > 0], v, g, True, f"{LABEL.get(v, v)} by {g}", 380, order=[o for o in order if o in set(data[g].dropna())]), key=key + "f")
    forest_ = mw.dropna(subset=["rb_low"])
    plot(forest(list(forest_.variable), forest_.rank_biserial, forest_.rb_low, forest_.rb_high, 0, False, "Rank-biserial correlation (95% CI)", 320), key=key + "forest")


def _kw_view(d, g, variables, key, label, spearman=None):
    kw = C.kw(d, variables, g)
    if kw.empty:
        st.warning("Not enough records for this comparison with the current filters."); return
    st.markdown(f"### Kruskal-Wallis tests across {label}s")
    show_table(kw, key=key + "t"); download_df(kw, f"kruskal_{key}.csv", key="dl_" + key)
    st.caption("η²[H] = (H − k + 1)/(N − k), the effect size reported by rstatix::kruskal_effsize. The R code names this column epsilon2_H, but rstatix returns eta-squared based on H; the dashboard uses the accurate name. "
               "Magnitude: < 0.01 negligible, < 0.06 small, < 0.14 moderate, otherwise large.")
    v = st.selectbox("Variable for descriptives, post-hoc and plot", variables, format_func=lambda x: f"{LABEL.get(x, x)} [{x}]", key=key + "v")
    order = [o for o in d[g].cat.categories if (d[g] == o).any()]
    c1, c2 = st.columns([3, 2])
    with c1:
        plot(boxplot(d[d[v] > 0], v, g, True, f"{LABEL.get(v, v)} by {g}", 400, order=order), key=key + "f")
    with c2:
        st.markdown("**Group sizes, medians and quartiles**"); show_table(S.group_summary(d, v, g), key=key + "g")
    dn = C.dunn(d, v, g)
    st.markdown("**Dunn post-hoc comparisons (Holm-adjusted)**"); show_table(dn, key=key + "d"); download_df(dn, f"dunn_{key}_{v}.csv", key="dl_dunn" + key)
    st.caption("Statistic = (mean rank of group 2 − mean rank of group 1)/σ with tie correction, as rstatix::dunn_test; positive means group 2 ranks higher. p.adj uses Holm over all pairs.")
    if spearman:
        st.markdown("**Spearman ρ between the number of planets in the system and each variable**")
        show_table(kw[["variable", "N"]].assign(spearman_rho=[S.spearman_with(d, spearman, x)[0] for x in kw.variable]), key=key + "sp")
        sy = C.sys_kw(d)
        note("Because <code>sy_pnum</code> is repeated on every planet in a system, the rows are not independent and these p-values are likely too small.", "caution")
