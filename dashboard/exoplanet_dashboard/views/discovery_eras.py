"""Page 9 - Discovery era analysis."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import cached as C, statistics as S
from utils.data_loader import ERA_LABELS, LABEL
from utils.styling import ACCENT, ACCENT2, ERA_COLORS, download_df, kpi_row, note, page_header, plot, sample_banner, show_table, style_fig
from utils.visualizations import boxplot


def render(ctx):
    d = ctx.stat
    page_header("Discovery era analysis", "Do planet characteristics differ between discovery eras (1992–2013, 2014–2019, 2020–2026)? Eras are right-closed year intervals, as in the R code.")
    sample_banner(len(d), ctx.n_full, "Records analysed", ctx.stat_uses_filters and len(d) != ctx.n_full)
    en = d.era.value_counts().reindex(ERA_LABELS).fillna(0).astype(int)
    kpi_row([(e, f"{n:,}", f"{100 * n / max(len(d), 1):.1f}% of records") for e, n in en.items()])
    if d.disc_year.max() >= 2026:
        note("The last era includes 2026, a year still in progress when the data were extracted, so it is shorter than a full period.", "caution")
    if (en > 0).sum() < 2 or C.era_kw(d).empty:
        st.warning("Fewer than two discovery eras have records under the current filters, so the era comparisons cannot be computed. Widen the year range or press Reset filters."); return
    tabs = st.tabs(["Descriptives by era", "Kruskal-Wallis and correlation with year", "Post-hoc (Dunn)", "Interpretation"])
    ekw = C.era_kw(d)
    vlab = lambda v: f"{LABEL.get(v, v)} [{v}]"

    with tabs[0]:
        desc = pd.concat([S.group_summary(d, v, "era") for v in S.ERA_VARS], ignore_index=True).rename(columns={"group": "era"})
        show_table(desc, key="era_desc"); download_df(desc, "era_descriptives.csv", key="dl_era_desc")
        v = st.selectbox("Variable", S.ERA_VARS, format_func=vlab, key="era_var")
        c1, c2 = st.columns([3, 2])
        with c1:
            plot(boxplot(d[d[v] > 0], v, "era", True, f"{LABEL.get(v, v)} by discovery era (log axis)", 420, order=ERA_LABELS), key="era_box")
        with c2:
            g = S.group_summary(d, v, "era"); f = go.Figure(go.Bar(x=g.group, y=g["median"], marker_color=[ERA_COLORS[x] for x in g.group], text=[f"{m:.3g}" for m in g["median"]], textposition="outside"))
            f.update_yaxes(title="Median", type="log"); plot(style_fig(f, 420, "Median by era", legend=False), key="era_med")
        pct = g.set_index("group")["median"]
        if len(pct) == 3:
            st.caption(f"Median change: {pct.iloc[0]:.3g} → {pct.iloc[1]:.3g} → {pct.iloc[2]:.3g} ({100 * (pct.iloc[1] / pct.iloc[0] - 1):+.0f}% then {100 * (pct.iloc[2] / pct.iloc[1] - 1):+.0f}%).")

    with tabs[1]:
        show_table(ekw, key="era_kw", sig=4); download_df(ekw, "era_kruskal_wallis.csv", key="dl_era_kw")
        st.caption("Holm adjustment across the 5 variables. η²[H] is the rstatix effect size (labelled epsilon2_H in the R file). Spearman ρ with discovery year measures a monotonic trend, whereas Kruskal-Wallis detects any difference between eras, so a variable can differ strongly between eras with little linear-in-year trend.")
        f = go.Figure(go.Bar(x=[LABEL.get(v, v) for v in ekw.variable], y=ekw.eta2_H, marker_color=ACCENT, text=[f"{m}" for m in ekw.magnitude], textposition="outside"))
        f.add_hline(y=.06, line=dict(dash="dot", color="#777"), annotation_text="moderate ≥ 0.06"); f.add_hline(y=.14, line=dict(dash="dot", color="#777"), annotation_text="large ≥ 0.14")
        f.update_yaxes(title="η²[H]"); plot(style_fig(f, 340, "Effect size of era differences", legend=False), key="era_eff")

    with tabs[2]:
        v = st.selectbox("Variable", S.ERA_VARS, format_func=vlab, key="era_dvar", index=0)
        dn = C.dunn(d, v, "era"); show_table(dn, key="era_dunn"); download_df(dn, f"era_dunn_{v}.csv", key="dl_era_dunn")
        st.caption("Dunn's z uses tie-corrected rank sums; p.adj is Holm-adjusted over the three pairs. Positive z = the later era (group 2) has higher mean rank. The R file reports this test for planet radius only; other variables are added here.")
        if len(dn):
            sig = dn[dn.p_adj < .05]
            note(f"{len(sig)} of {len(dn)} era pairs differ for {LABEL.get(v, v).lower()} after Holm adjustment" + (": " + "; ".join(f"{r.group1} vs {r.group2} (z = {r.statistic:.1f}, {'higher' if r.statistic > 0 else 'lower'} in {r.group2})" for r in sig.itertuples()) if len(sig) else "") + ".", "result")

    with tabs[3]:
        sig = ekw[ekw.p_holm < .05]
        st.markdown(f"**{len(sig)} of {len(ekw)}** examined variables differ across eras after Holm adjustment.")
        for r in ekw.itertuples():
            st.markdown(f"- **{LABEL.get(r.variable, r.variable)}**: H = {r.H:,.1f}, η²[H] = {r.eta2_H:.3f} ({r.magnitude}); Spearman ρ with year = {r.spearman_rho_year:.3f}.")
        note("Differences between eras largely track changing discovery methods and survey strategies (see Discovery trends), so they describe what was being found at different times rather than a change in the planets themselves. "
             "With thousands of planets in each era, even a small difference is statistically significant; use the effect size to judge importance.")
