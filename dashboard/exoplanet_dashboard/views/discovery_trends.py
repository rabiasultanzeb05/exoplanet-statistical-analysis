"""Page 8 - Discovery trends and patterns."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils import statistics as S
from utils.styling import ACCENT, ACCENT2, METHOD_COLORS, COLORWAY, WARN, download_df, kpi_row, note, page_header, plot, sample_banner, show_table, style_fig
from utils.visualizations import bar_counts


def render(ctx):
    d = ctx.filtered
    page_header("Discovery trends and patterns", "Research question 5: how have discoveries changed over time, by method and by ground or space location? These charts follow the sidebar filters.")
    sample_banner(len(d), ctx.n_full, "Records shown", ctx.filters_active)
    yr = S.annual_table(d); pk = yr.loc[yr.n.idxmax()]; last = int(d.disc_year.max()); incomplete = last >= 2026
    kpi_row([("Peak year", f"{int(pk.disc_year)}", f"{int(pk.n):,} planets ({pk.pct:.1f}%)"), ("First year", f"{int(yr.disc_year.min())}", ""), ("Latest year", f"{last}", f"{int(yr.n.iloc[-1]):,} planets" + (" (partial)" if incomplete else "")),
             ("Years with discoveries", f"{len(yr)}", ""), ("Top 3 years share", f"{100 * yr.nlargest(3, 'n').n.sum() / yr.n.sum():.1f}%", ", ".join(str(int(v)) for v in yr.nlargest(3, 'n').disc_year))])
    if incomplete:
        note(f"{last} was still in progress when the data were extracted, so its bar and any trend ending in {last} understate a full year. It is shown with a lighter bar.", "caution")
    tabs = st.tabs(["Annual and cumulative", "By method", "Ground versus space", "Facilities", "Method over time"])

    with tabs[0]:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        colors = [ACCENT if not (incomplete and y == last) else "#4A5663" for y in yr.disc_year]
        fig.add_trace(go.Bar(x=yr.disc_year, y=yr.n, name="Planets per year", marker_color=colors, hovertemplate="%{x}: %{y:,}<extra></extra>"), secondary_y=False)
        fig.add_trace(go.Scatter(x=yr.disc_year, y=yr.cumulative, name="Cumulative planets", line=dict(color=ACCENT2, width=2.5), mode="lines+markers", marker=dict(size=4)), secondary_y=True)
        fig.update_yaxes(title="Planets per year", secondary_y=False); fig.update_yaxes(title="Cumulative planets", secondary_y=True, showgrid=False); fig.update_xaxes(title="Discovery year")
        plot(style_fig(fig, 430, "Annual and cumulative discoveries"), key="tr_annual")
        pct = go.Figure(go.Bar(x=yr.disc_year, y=yr.pct, marker_color=ACCENT, hovertemplate="%{x}: %{y:.1f}%<extra></extra>")); pct.update_yaxes(title="Percent of all records"); pct.update_xaxes(title="Discovery year")
        plot(style_fig(pct, 300, "Percentage of all discoveries by year", legend=False), key="tr_pct")
        tbl = yr.rename(columns={"n": "planets", "pct": "percent", "cum_pct": "cumulative_percent"}); show_table(tbl, height=300, key="tr_tab", sig=5); download_df(tbl, "annual_discoveries.csv", key="dl_tr_ann")

    with tabs[1]:
        c1, c2 = st.columns(2)
        grp = c1.radio("Method grouping", ["Grouped (as in the R analysis)", "All individual methods"], horizontal=True, key="tr_grp")
        norm = c2.radio("Display", ["Counts", "Share of the year (100%)"], horizontal=True, key="tr_norm")
        col = "method_grp" if grp.startswith("Grouped") else "discoverymethod"
        ym = d.groupby(["disc_year", col], observed=True).size().rename("n").reset_index(); ym[col] = ym[col].astype(str)
        if norm.startswith("Share"):
            ym["n"] = 100 * ym.n / ym.groupby("disc_year").n.transform("sum")
        fig = go.Figure()
        for i, m in enumerate(ym[col].unique()):
            s_ = ym[ym[col] == m]; fig.add_trace(go.Bar(x=s_.disc_year, y=s_.n, name=m, marker_color=METHOD_COLORS.get(m, COLORWAY[i % len(COLORWAY)])))
        fig.update_layout(barmode="stack"); fig.update_xaxes(title="Discovery year"); fig.update_yaxes(title="Percent of the year's discoveries" if norm.startswith("Share") else "Planets")
        plot(style_fig(fig, 460, "Discoveries per year by method"), key="tr_method")
        tot = d[col].astype(str).value_counts().rename_axis(col).reset_index(name="Frequency"); tot["Percent"] = (100 * tot.Frequency / tot.Frequency.sum()).round(2)
        show_table(tot, key="tr_mtab"); download_df(tot, "discoveries_by_method.csv", key="dl_tr_m")

    with tabs[2]:
        g = d[d.disc_locale.isin(["Ground", "Space"])]
        st.caption(f"{len(g):,} records with a Ground or Space location are used; {int((~d.disc_locale.isin(['Ground', 'Space'])).sum())} records with 'Multiple Locales' or a missing location are excluded here (as in the R figure).")
        if len(g):
            cnt = g.groupby(["disc_year", "disc_locale"]).size().rename("n").reset_index(); cnt["share"] = 100 * cnt.n / cnt.groupby("disc_year").n.transform("sum")
            f1 = go.Figure(); f2 = go.Figure()
            for loc, c in [("Ground", ACCENT2), ("Space", ACCENT)]:
                s_ = cnt[cnt.disc_locale == loc]
                f1.add_trace(go.Scatter(x=s_.disc_year, y=s_.share, name=loc, mode="lines+markers", line=dict(color=c, width=2.5)))
                f2.add_trace(go.Bar(x=s_.disc_year, y=s_.n, name=loc, marker_color=c))
            f1.update_yaxes(title="Share of the year's discoveries (%)", range=[0, 100]); f1.update_xaxes(title="Discovery year"); f2.update_layout(barmode="stack"); f2.update_yaxes(title="Planets"); f2.update_xaxes(title="Discovery year")
            plot(style_fig(f1, 380, "Ground- versus space-based share by year"), key="tr_loc1"); plot(style_fig(f2, 340, "Planets per year by location"), key="tr_loc2")
            note("Shares in years with few discoveries (the earliest years) are based on very small counts and swing widely. Compare shares with the counts chart.")
            cross = pd.crosstab(g.method_grp, g.disc_locale); show_table(cross.reset_index(), key="tr_loc3")

    with tabs[3]:
        topn = st.slider("Facilities to rank", 5, 40, 10, key="tr_topn")
        fac = d.disc_facility.value_counts(dropna=False).rename_axis("disc_facility").reset_index(name="Frequency"); fac["disc_facility"] = fac.disc_facility.fillna("Missing")
        fac["Percent"] = (100 * fac.Frequency / len(d)).round(2); fac["CumFreq"] = fac.Frequency.cumsum(); fac["CumPercent"] = (100 * fac.CumFreq / len(d)).round(2)
        plot(bar_counts(fac.head(topn), "disc_facility", height=max(320, 28 * topn + 110), title=f"Top {topn} discovery facilities"), key="tr_fac")
        st.caption(f"{d.disc_facility.nunique()} facilities appear in the filtered data. The top {min(topn, len(fac))} account for {fac.CumPercent.iloc[min(topn, len(fac)) - 1]:.1f}% of records.")
        show_table(fac, height=320, key="tr_factab"); download_df(fac, "facility_ranking.csv", key="dl_tr_fac")
        top = list(fac.head(min(topn, 15)).disc_facility); fy = d[d.disc_facility.isin(top)].groupby(["disc_facility", "disc_year"]).size().unstack(fill_value=0).reindex(top)
        hm = go.Figure(go.Heatmap(z=fy.values, x=fy.columns, y=fy.index, colorscale=[[0, "#1B1B1B"], [1, "#E4E7EB"]], colorbar=dict(title="Planets"), xgap=1, ygap=1))
        hm.update_yaxes(autorange="reversed"); plot(style_fig(hm, max(320, 26 * len(top) + 120), "Planets discovered by facility and year", legend=False, margin=dict(l=240, r=20, t=56, b=50)), key="tr_facheat")

    with tabs[4]:
        pv = d.groupby(["disc_year", "method_grp"], observed=True).size().unstack(fill_value=0)
        pv.columns = [str(c) for c in pv.columns]; pv = pv.reset_index()
        show_table(pv, height=420, key="tr_pivot"); download_df(pv, "year_by_method.csv", key="dl_tr_piv")
        cum = d.groupby(["disc_year", "method_grp"], observed=True).size().unstack(fill_value=0).cumsum()
        fig = go.Figure()
        for i, c in enumerate(cum.columns):
            fig.add_trace(go.Scatter(x=cum.index, y=cum[c], name=str(c), mode="lines", stackgroup="one", line=dict(width=.5, color=METHOD_COLORS.get(str(c), COLORWAY[i])), fillcolor=METHOD_COLORS.get(str(c), COLORWAY[i])))
        fig.update_xaxes(title="Discovery year"); fig.update_yaxes(title="Cumulative planets")
        plot(style_fig(fig, 400, "Cumulative discoveries by method"), key="tr_cum")
