"""Page 10 - Sensitivity analysis and robustness."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import cached as C, models as M
from utils.data_loader import LABEL
from utils.styling import ACCENT, ACCENT2, TEXT, WARN, download_df, kpi_row, note, page_header, plot, sample_banner, show_table, style_fig
from utils.visualizations import scatter_fit


def render(ctx):
    d = ctx.stat
    page_header("Sensitivity and robustness", "Do the main conclusions survive removal of controversial records or extreme observations? Each analysis runs on a separate filtered copy; the original data are never altered.")
    sample_banner(len(d), ctx.n_full, "Records analysed", ctx.stat_uses_filters and len(d) != ctx.n_full)
    tabs = st.tabs(["A. Controversial records", "B. Extreme observations", "Summary"])
    sf = C.sens_flag(d)

    with tabs[0]:
        c = sf["counts"]
        kpi_row([("All records", f"{c['all']:,}", ""), ("Flag = 0 (kept)", f"{c['flag0']:,}", "not controversial"), ("Flag = 1 (removed)", f"{c['flag1']:,}", "controversial"), ("Flag missing (removed)", f"{c['flag_missing']:,}", "NA is not 0")])
        st.caption("Excluding controversial records means keeping rows with flag = 0; rows with a missing flag also drop out, as in the R filter.")
        med = sf["medians"]
        st.markdown("#### Medians")
        show_table(med, key="se_med", sig=5); download_df(med, "sensitivity_medians.csv", key="dl_se_med")
        f = go.Figure(go.Bar(x=[LABEL.get(v, v) for v in med.variable], y=med.pct_change_median, marker_color=ACCENT, text=[f"{v:+.2f}%" for v in med.pct_change_median], textposition="outside"))
        f.update_yaxes(title="Change in median (%)", zeroline=True); plot(style_fig(f, 320, "Percentage change in median after removing controversial records", legend=False), key="se_medbar")
        st.markdown("#### Spearman correlations")
        cr = sf["correlations"]; show_table(cr, key="se_cor", sig=4)
        f = go.Figure()
        f.add_trace(go.Scatter(x=cr.rho_all, y=cr.pair, mode="markers", name="All records", marker=dict(color=ACCENT2, size=10)))
        f.add_trace(go.Scatter(x=cr.rho_flag0, y=cr.pair, mode="markers", name="Flag = 0", marker=dict(color=WARN, size=8, symbol="diamond")))
        f.update_yaxes(autorange="reversed"); f.update_xaxes(title="Spearman ρ"); plot(style_fig(f, 340, "Correlations with and without controversial records"), key="se_corfig")
        st.markdown("#### Kruskal-Wallis effect sizes across methods (η²[H])")
        kw = sf["kruskal"]; show_table(kw, key="se_kw", sig=4)
        f = go.Figure([go.Bar(x=[LABEL.get(v, v) for v in kw.variable], y=kw.eta2_all, name="All records", marker_color=ACCENT2), go.Bar(x=[LABEL.get(v, v) for v in kw.variable], y=kw.eta2_flag0, name="Flag = 0", marker_color=ACCENT)])
        f.update_layout(barmode="group"); f.update_yaxes(title="η²[H]"); plot(style_fig(f, 320, "Effect size with and without controversial records"), key="se_kwfig")
        st.markdown("#### Model 1 slope"); show_table(sf["slope"], key="se_slope", sig=5)
        mxm = med.pct_change_median.abs().max(); mxr = cr.difference.abs().max(); mxe = kw.difference.abs().max(); sl = abs(sf["slope"].difference.iloc[0])
        note(f"<b>Result.</b> Removing the {c['flag1']} controversial records changes medians by at most {mxm:.2f}%, Spearman correlations by at most {mxr:.4f}, method effect sizes by at most {mxe:.4f}, and the Model 1 slope by {sl:.4f}. "
             + ("All of these changes are small relative to the sizes of the effects themselves, so the conclusions do not depend on the controversial records." if mxm < 5 and mxr < .02 and mxe < .02 else "At least one change is not small; inspect the relevant table before relying on the full-sample conclusion."), "result")

    with tabs[1]:
        cut = st.number_input("Density threshold (g/cm³)", 5.0, 100.0, 22.6, 0.1, key="se_cut", help="22.6 g/cm³ is the R threshold: approximately the density of osmium, the densest common element.")
        se = C.sens_extreme(d, float(cut))
        kpi_row([("Records above threshold", f"{se['n_dens']}", f"density > {cut} g/cm³"), ("Model 1 n (full)", f"{se['m1_n']:,}", ""), ("Model 1 n (excluding)", f"{se['m1nd_n']:,}", ""),
                 ("Slope (full)", f"{se['m1_slope']:.4f}", ""), ("Slope (excluding)", f"{se['m1nd_slope']:.4f}", "")])
        st.write("")
        if se["n_dens"]:
            rec = se["dens_records"][["pl_name", "discoverymethod", "pl_dens", "pl_rade", "pl_bmasse"]]
            with st.expander(f"The {se['n_dens']} flagged records (kept in the main data, listed for scientific review)"):
                show_table(rec, key="se_densrec", sig=5); download_df(rec, "high_density_records.csv", key="dl_se_dens")
        base = d.assign(hi=np.where(d.pl_dens > cut, f"Density > {cut}", "Other")); base = base.dropna(subset=["log_mass", "log_rade"])
        fg = go.Figure()
        for lv, col, sz in [("Other", ACCENT, 4), (f"Density > {cut}", WARN, 7)]:
            s_ = base[base.hi == lv]; fg.add_trace(go.Scattergl(x=s_.log_rade, y=s_.log_mass, mode="markers", name=lv, text=s_.pl_name, marker=dict(size=sz, color=col, opacity=.55 if lv == "Other" else .9)))
        gx = np.array([base.log_rade.min(), base.log_rade.max()]); b0 = C.fits(d)["m1"].res.params
        fg.add_trace(go.Scatter(x=gx, y=b0["const"] + b0["log_rade"] * gx, mode="lines", name="Fit, full data", line=dict(color=TEXT, width=2)))
        nd = base[base.hi == "Other"]; sl = np.polyfit(nd.log_rade, nd.log_mass, 1)
        fg.add_trace(go.Scatter(x=gx, y=sl[1] + sl[0] * gx, mode="lines", name="Fit, excluding flagged", line=dict(color=ACCENT2, dash="dash", width=2)))
        fg.update_xaxes(title="log10 planet radius (Earth radii)"); fg.update_yaxes(title="log10 planet mass (Earth masses)")
        plot(style_fig(fg, 460, "Mass-radius regression with and without very dense records"), key="se_scat")
        st.markdown("#### Effect of excluding extremes (R Table 25)")
        tb = se["table"]; show_table(tb, key="se_ext", sig=4); download_df(tb, "sensitivity_extremes.csv", key="dl_se_ext")
        st.caption("excluding_extremes follows the R code, where the second fence is computed on the data left after the first trim (sequential). excl_single_pass applies both fences computed once on the full data. "
                   "The difference matters: the R rule removes more records, and conclusions about raw-scale Pearson correlations depend on the rule.")
        lab = [a.replace(", raw scale, IQR-fence trimmed", " (raw)").replace(", IQR-fence trimmed (raw scale)", "").replace(" (log mass ~ log radius), excluding density > 22.6", " (density cut)") for a in tb.analysis]
        f = go.Figure([go.Bar(x=lab, y=tb.full_data, name="Full data", marker_color=ACCENT2), go.Bar(x=lab, y=tb.excluding_extremes, name="Excluding extremes (R, sequential)", marker_color=ACCENT),
                       go.Bar(x=lab, y=tb.excl_single_pass, name="Excluding extremes (single pass)", marker_color=WARN)])
        f.update_layout(barmode="group"); f.update_yaxes(title="Estimate"); plot(style_fig(f, 400, "Statistic before and after exclusion"), key="se_extfig")
        ss = tb[["analysis", "n_full", "n_excl", "n_single_pass", "records_removed"]]; show_table(ss, key="se_n")
        rank_ = tb[~tb.analysis.str.startswith("Pearson")]; pear = tb[tb.analysis.str.startswith("Pearson")]
        dr = max(rank_.difference.abs().max(), rank_.difference_single_pass.abs().max()); dp = max(pear.difference.abs().max(), pear.difference_single_pass.abs().max())
        note(f"<b>Result.</b> The log-log mass-radius slope moves by {abs(se['m1nd_slope'] - se['m1_slope']):.4f} when the {se['n_dens']} very dense records are excluded. Rank-based and log-scale statistics change by at most {dr:.3f} under IQR trimming. "
             f"Raw-scale Pearson correlations change by up to {dp:.3f}, and by how much depends on the trimming rule, so they are the least reliable summaries of these skewed variables. "
             + ("The main conclusions based on ranks and log scales therefore remain consistent." if dr < .05 else "Some rank-based results change noticeably; interpret with care."), "result")
        st.caption("Trimming discards genuine planets (Section 3E): it is a test of robustness, not a recommendation to remove them.")

    with tabs[2]:
        mxm = sf["medians"].pct_change_median.abs().max(); mxr = sf["correlations"].difference.abs().max()
        show_table(pd.DataFrame([("Controversial records removed", "Medians, Spearman ρ, Kruskal-Wallis effect size, Model 1 slope", f"max |median change| {mxm:.2f}%, max |Δρ| {mxr:.4f}", "Stable" if mxm < 5 and mxr < .02 else "Check"),
                                 ("Density above threshold removed", "Model 1 slope", f"Δ slope = {_ds(d):+.4f}", "Stable" if abs(_ds(d)) < .05 else "Check")],
                                columns=["Scenario", "Quantities compared", "Largest change", "Verdict"]), key="se_summ")
        st.markdown("Verdicts are rule-of-thumb summaries (stable if medians move < 5% and correlations < 0.02) and should be read with the tables, not as formal tests.")


def _ds(d):
    r = C.sens_extreme(d, 22.6)
    return r["m1nd_slope"] - r["m1_slope"]
