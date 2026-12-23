"""Visual system: palette, CSS, small HTML components and table helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

BG, BG2, CARD, TEXT, MUTED, BORDER = "#111111", "#1B1B1B", "#242424", "#F2F2F2", "#A6A6A6", "#383838"
ACCENT, ACCENT2, ACCENT3 = "#8FA3B8", "#C9CED6", "#5E6F82"
WARN = "#B8A58F"   # muted sand for cautions (kept desaturated on purpose)
COLORWAY = ["#8FA3B8", "#C9CED6", "#5E6F82", "#A89F91", "#7F9C9C", "#9A8CA3", "#6C7A89", "#B9B2A6", "#4F6070", "#8C9A8C", "#756D82"]
METHOD_COLORS = {"Transit": "#8FA3B8", "Radial Velocity": "#C9CED6", "Microlensing": "#5E6F82", "Imaging": "#A89F91", "Other methods": "#7F9C9C"}
ERA_COLORS = {"1992-2013": "#5E6F82", "2014-2019": "#8FA3B8", "2020-2026": "#C9CED6"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif; }}
.stApp {{ background: {BG}; color: {TEXT}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }}
h1, h2, h3, h4 {{ font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important; font-weight: 500 !important; letter-spacing: -0.01em; color: {TEXT}; }}
h1 {{ font-size: 2.35rem !important; line-height: 1.15 !important; }}
h2 {{ font-size: 1.6rem !important; margin-top: 1.6rem !important; }}
h3 {{ font-size: 1.25rem !important; }}
p, li {{ line-height: 1.6; }}
[data-testid="stSidebar"] {{ background: {BG2}; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
[data-testid="stSidebarNav"] a {{ border-radius: 6px; }}
hr {{ border-color: {BORDER} !important; }}
.xp-kicker {{ color: {MUTED}; font-size: 0.86rem; margin-bottom: .35rem; }}
.xp-title {{ font-family: 'Newsreader', Georgia, serif; font-size: 2.5rem; line-height: 1.12; font-weight: 500; margin: 0 0 .6rem 0; color: {TEXT}; max-width: 880px; }}
.xp-lede {{ color: {ACCENT2}; font-size: 1.05rem; max-width: 820px; line-height: 1.65; }}
.xp-page-title {{ font-family: 'Newsreader', Georgia, serif; font-size: 2rem; font-weight: 500; margin: 0; }}
.xp-page-sub {{ color: {MUTED}; max-width: 860px; margin: .25rem 0 1.1rem 0; line-height: 1.6; }}
.xp-kpi {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 16px 18px; height: 100%; }}
.xp-kpi-value {{ font-family: 'Newsreader', Georgia, serif; font-size: 2rem; line-height: 1.1; color: {TEXT}; font-variant-numeric: tabular-nums; }}
.xp-kpi-label {{ color: {ACCENT2}; font-size: .9rem; margin-top: 6px; }}
.xp-kpi-sub {{ color: {MUTED}; font-size: .8rem; margin-top: 2px; }}
.xp-card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 18px 20px; margin-bottom: 12px; }}
.xp-card h4 {{ margin: 0 0 .4rem 0; font-size: 1.1rem; }}
.xp-card p {{ color: {ACCENT2}; margin: .2rem 0; }}
.xp-card .xp-meta {{ color: {MUTED}; font-size: .84rem; }}
.xp-note {{ border: 1px solid {BORDER}; border-left: 3px solid {ACCENT}; background: {BG2}; border-radius: 6px; padding: 12px 16px; margin: 10px 0 14px 0; color: {ACCENT2}; font-size: .93rem; line-height: 1.6; }}
.xp-note b {{ color: {TEXT}; font-weight: 600; }}
.xp-note-caution {{ border-left-color: {WARN}; }}
.xp-note-result {{ border-left-color: {TEXT}; }}
.xp-banner {{ display: flex; flex-wrap: wrap; gap: 8px 22px; align-items: center; background: {BG2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 9px 14px; margin: 0 0 16px 0; color: {MUTED}; font-size: .86rem; }}
.xp-banner b {{ color: {TEXT}; font-weight: 500; font-variant-numeric: tabular-nums; }}
.xp-pill {{ display: inline-block; border: 1px solid {BORDER}; border-radius: 999px; padding: 1px 10px; font-size: .78rem; color: {ACCENT2}; margin-right: 6px; }}
.xp-pill-warn {{ border-color: {WARN}; color: {WARN}; }}
.xp-eq {{ background: {BG2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 12px 16px; font-family: 'Newsreader', Georgia, serif; font-size: 1.12rem; color: {TEXT}; margin: 8px 0 14px 0; overflow-x: auto; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ color: {MUTED}; padding: 8px 14px; }}
.stTabs [aria-selected="true"] {{ color: {TEXT}; }}
[data-testid="stExpander"] {{ border: 1px solid {BORDER}; border-radius: 8px; background: {BG2}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 8px; }}
.stDownloadButton button, .stButton button {{ background: transparent; border: 1px solid {BORDER}; color: {ACCENT2}; border-radius: 6px; }}
.stDownloadButton button:hover, .stButton button:hover {{ border-color: {ACCENT}; color: {TEXT}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="xp-page-title">{title}</div><div class="xp-page-sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="xp-kpi"><div class="xp-kpi-value">{value}</div><div class="xp-kpi-label">{label}</div>'
            f'<div class="xp-kpi-sub">{sub}</div></div>')


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for c, (lab, val, sub) in zip(cols, items):
        c.markdown(kpi(lab, val, sub), unsafe_allow_html=True)


def note(text: str, kind: str = "info") -> None:
    cls = {"info": "xp-note", "caution": "xp-note xp-note-caution", "result": "xp-note xp-note-result"}[kind]
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def equation(text: str) -> None:
    st.markdown(f'<div class="xp-eq">{text}</div>', unsafe_allow_html=True)


def sample_banner(n_used: int, n_total: int, label: str = "Records used", filtered: bool = False, extra: str = "") -> None:
    state = '<span class="xp-pill xp-pill-warn">filters applied</span>' if filtered else '<span class="xp-pill">full dataset</span>'
    st.markdown(f'<div class="xp-banner">{state}<span>{label}: <b>{n_used:,}</b> of <b>{n_total:,}</b> records</span>'
                f'<span>{extra}</span></div>', unsafe_allow_html=True)


def card(title: str, body: str, meta: str = "") -> None:
    m = f'<div class="xp-meta">{meta}</div>' if meta else ""
    st.markdown(f'<div class="xp-card"><h4>{title}</h4><p>{body}</p>{m}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- tables
def _is_p(c: str) -> bool:
    c = c.lower()
    return c == "p" or c.startswith("p_") or c.endswith("_p") or c.startswith("pr(") or "_p_" in c


def fmt_p(p) -> str:
    if p is None or pd.isna(p):
        return "NA"
    return "< 2.2e-16" if p < 2.2e-16 else f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def show_table(df: pd.DataFrame, height: int | None = None, key: str | None = None, index: bool = False, sig: int = 4) -> None:
    """Sortable dataframe; p-value columns shown as exact strings, other floats to `sig` significant digits."""
    t = df.copy()
    cfg = {}
    for c in t.columns:
        if pd.api.types.is_float_dtype(t[c]):
            if _is_p(str(c)):
                t[c] = t[c].map(fmt_p)
            else:
                cfg[c] = st.column_config.NumberColumn(format=f"%.{sig}g")
    kw = {"height": height} if height else {}
    if key:
        kw["key"] = key
    st.dataframe(t, hide_index=not index, column_config=cfg, width="stretch", **kw)


def download_df(df: pd.DataFrame, filename: str, label: str = "Download CSV", key: str | None = None) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv",
                       key=key or f"dl_{filename}")


# ----------------------------------------------------------------------------- plotly styling
def style_fig(fig, height: int = 420, title: str | None = None, legend: bool = True, margin=None):
    fig.update_layout(
        height=height, title=dict(text=title, font=dict(family="Newsreader, Georgia, serif", size=17, color=TEXT), x=0.0) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=BG2, colorway=COLORWAY,
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=12, color=ACCENT2),
        margin=margin or dict(l=60, r=24, t=56 if title else 24, b=52),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=ACCENT2), orientation="h", y=-0.2) if legend else None,
        showlegend=legend, hoverlabel=dict(bgcolor=CARD, bordercolor=BORDER, font=dict(color=TEXT)),
    )
    fig.update_xaxes(gridcolor="#2C2C2C", zerolinecolor="#3A3A3A", linecolor=BORDER, tickfont=dict(color=MUTED), title_font=dict(color=ACCENT2))
    fig.update_yaxes(gridcolor="#2C2C2C", zerolinecolor="#3A3A3A", linecolor=BORDER, tickfont=dict(color=MUTED), title_font=dict(color=ACCENT2))
    return fig


def plot(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}})
