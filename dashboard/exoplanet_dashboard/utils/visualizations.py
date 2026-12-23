"""Plotly chart builders in the dashboard's dark, muted scientific style."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from scipy import stats
from plotly.subplots import make_subplots

from utils.styling import (ACCENT, ACCENT2, ACCENT3, BG2, BORDER, COLORWAY, ERA_COLORS, METHOD_COLORS, MUTED, TEXT, WARN, style_fig)
from utils.data_loader import axis_label


def _color_for(g: str, idx: int = 0) -> str:
    return METHOD_COLORS.get(g) or ERA_COLORS.get(g) or COLORWAY[idx % len(COLORWAY)]


def histogram(x: pd.Series, title: str, xlabel: str, bins: int = 60, color: str = ACCENT, height: int = 340, fences: tuple | None = None):
    x = x.dropna()
    fig = go.Figure(go.Histogram(x=x, nbinsx=bins, marker=dict(color=color, line=dict(color=BG2, width=.5)), hovertemplate="%{x}<br>%{y} planets<extra></extra>"))
    if fences:
        for v, nm in zip(fences, ["lower fence", "upper fence"]):
            fig.add_vline(x=v, line=dict(color=WARN, dash="dash", width=1), annotation_text=nm, annotation_font_color=WARN, annotation_position="top")
    fig.update_xaxes(title=xlabel); fig.update_yaxes(title="Number of planets")
    return style_fig(fig, height, title, legend=False)


def boxplot(df: pd.DataFrame, y: str, g: str | None = None, log_y: bool = False, title: str | None = None, height: int = 400, horizontal: bool = False, order: list | None = None):
    fig = go.Figure()
    if g is None:
        fig.add_trace(go.Box(y=df[y].dropna(), name=y, marker_color=ACCENT, line_color=ACCENT2, boxmean=False, marker_size=3, marker_opacity=.45))
    else:
        for i, lv in enumerate(order or sorted(df[g].dropna().unique())):
            v = df.loc[df[g] == lv, y].dropna()
            if len(v):
                kw = dict(x=v) if horizontal else dict(y=v)
                fig.add_trace(go.Box(name=str(lv), marker_color=_color_for(str(lv), i), line_color=ACCENT2, marker_size=3, marker_opacity=.4, **kw))
    axis = "x" if horizontal else "y"
    getattr(fig, f"update_{axis}axes")(title=axis_label(y) if not y.startswith("log") else y, type="log" if log_y else "linear")
    return style_fig(fig, height, title, legend=False)


def bar_counts(t: pd.DataFrame, cat: str, val: str = "Frequency", pct: str | None = "Percent", horizontal: bool = True, title: str | None = None,
               height: int = 380, color=ACCENT, colors: dict | None = None):
    t = t.copy(); labels = t[cat].astype(str)
    text = [f"{v:,} ({p}%)" if pct else f"{v:,}" for v, p in zip(t[val], t[pct])] if pct else [f"{v:,}" for v in t[val]]
    mc = [colors.get(l, color) for l in labels] if colors else color
    if horizontal:
        t = t.iloc[::-1]; labels = labels.iloc[::-1]; text = text[::-1]; mc = mc[::-1] if isinstance(mc, list) else mc
        fig = go.Figure(go.Bar(y=labels, x=t[val], orientation="h", marker_color=mc, text=text, textposition="outside", cliponaxis=False, textfont=dict(color=ACCENT2)))
        fig.update_xaxes(title="Number of planets", range=[0, t[val].max() * 1.28])
    else:
        fig = go.Figure(go.Bar(x=labels, y=t[val], marker_color=mc, text=text, textposition="outside", textfont=dict(color=ACCENT2), cliponaxis=False))
        fig.update_yaxes(title="Number of planets", range=[0, t[val].max() * 1.15])
    return style_fig(fig, height, title, legend=False)


def scatter_fit(df: pd.DataFrame, x: str, y: str, color: str | None = None, logx: bool = False, logy: bool = False, fit: bool = True,
                title: str | None = None, height: int = 460, xlabel: str | None = None, ylabel: str | None = None, hover: str = "pl_name"):
    d = df.dropna(subset=[x, y] + ([color] if color else [])).copy()
    if logx: d = d[d[x] > 0]
    if logy: d = d[d[y] > 0]
    fig = go.Figure()
    groups = [(None, d)] if not color else [(lv, d[d[color] == lv]) for lv in (d[color].cat.categories if isinstance(d[color].dtype, pd.CategoricalDtype) else sorted(d[color].unique())) if (d[color] == lv).any()]
    for i, (lv, g) in enumerate(groups):
        fig.add_trace(go.Scattergl(x=g[x], y=g[y], mode="markers", name=str(lv) if lv is not None else "Planets", text=g[hover] if hover in g else None,
                                   marker=dict(size=4.5, opacity=.5, color=_color_for(str(lv), i) if lv is not None else ACCENT),
                                   hovertemplate="%{text}<br>x=%{x:.4g}<br>y=%{y:.4g}<extra></extra>"))
    if fit and len(d) > 5:
        xx = np.log10(d[x]) if logx else d[x]; yy = np.log10(d[y]) if logy else d[y]
        X = sm.add_constant(xx); m = sm.OLS(yy, X).fit()
        gx = np.linspace(xx.min(), xx.max(), 100); pr = m.get_prediction(sm.add_constant(gx)).summary_frame(alpha=.05)
        px = 10 ** gx if logx else gx; tr = (lambda v: 10 ** v) if logy else (lambda v: v)
        fig.add_trace(go.Scatter(x=np.concatenate([px, px[::-1]]), y=np.concatenate([tr(pr.mean_ci_upper), tr(pr.mean_ci_lower)[::-1]]), fill="toself",
                                 fillcolor="rgba(242,242,242,.12)", line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=px, y=tr(pr["mean"]), mode="lines", line=dict(color=TEXT, width=2), name="OLS fit (95% CI band)"))
    fig.update_xaxes(title=xlabel or axis_label(x), type="log" if logx else "linear")
    fig.update_yaxes(title=ylabel or axis_label(y), type="log" if logy else "linear")
    return style_fig(fig, height, title, legend=bool(color or fit))


def heatmap(r: pd.DataFrame, p: pd.DataFrame, n: pd.DataFrame, labels: dict | None = None, alpha: float = .05, lower_only: bool = True, height: int = 640):
    names = list(r.columns); lab = [labels.get(v, v) if labels else v for v in names]
    z = r.to_numpy().copy(); txt = np.empty(z.shape, dtype=object); hov = np.empty(z.shape, dtype=object)
    for i in range(len(names)):
        for j in range(len(names)):
            sig = (i == j) or (p.iloc[i, j] < alpha)
            txt[i, j] = f"{z[i, j]:.2f}" if sig else ""
            hov[i, j] = f"{lab[i]} vs {lab[j]}<br>Spearman rho = {z[i, j]:.3f}<br>n = {int(n.iloc[i, j]):,}<br>p = {p.iloc[i, j]:.3g}" if i != j else lab[i]
            if lower_only and j > i:
                z[i, j] = np.nan; txt[i, j] = ""
    fig = go.Figure(go.Heatmap(z=z, x=lab, y=lab, text=txt, texttemplate="%{text}", hovertext=hov, hoverinfo="text", zmin=-1, zmax=1,
                               colorscale=[[0, "#5E6F82"], [.5, "#1B1B1B"], [1, "#E4E7EB"]], colorbar=dict(title="rho", tickfont=dict(color=MUTED)), xgap=1, ygap=1))
    fig.update_yaxes(autorange="reversed"); fig.update_xaxes(tickangle=-40)
    return style_fig(fig, height, None, legend=False, margin=dict(l=130, r=20, t=20, b=130))


def forest(labels, est, lo, hi, ref: float = 0.0, log_x: bool = False, xtitle: str = "Estimate", height: int = 360, texts=None, color=ACCENT, extra=None):
    """Point-and-interval plot. `extra` = dict(x=[...], y=[...], name=...) adds reference markers (e.g. theoretical values)."""
    est, lo, hi = np.asarray(est, float), np.asarray(lo, float), np.asarray(hi, float)
    fig = go.Figure()
    fig.add_vline(x=ref, line=dict(color=MUTED, dash="dash", width=1))
    fig.add_trace(go.Scatter(
        x=est, y=labels, mode="markers+text" if texts else "markers", name="Estimate (95% CI)",
        marker=dict(color=color, size=9, symbol="diamond"),
        error_x=dict(type="data", symmetric=False, array=hi - est, arrayminus=est - lo, color=ACCENT2, thickness=1.6, width=5),
        text=texts, textposition="top center", textfont=dict(color=ACCENT2, size=11)))
    if extra is not None:
        fig.add_trace(go.Scatter(x=extra["x"], y=extra["y"], mode="markers", name=extra["name"],
                                 marker=dict(color=WARN, size=12, symbol="line-ns-open", line=dict(width=2.5))))
    fig.update_xaxes(title=xtitle, type="log" if log_x else "linear"); fig.update_yaxes(autorange="reversed")
    return style_fig(fig, height, None, legend=extra is not None)


def roc_figure(fpr, tpr, auc: float, cv_auc: float | None = None, height: int = 420):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dash"), name="No discrimination (AUC 0.5)"))
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=ACCENT, width=2.5), fill="tozeroy", fillcolor="rgba(143,163,184,.12)",
                             name=f"Apparent ROC (AUC = {auc:.3f})"))
    fig.update_xaxes(title="1 - Specificity (false-positive rate)", range=[0, 1]); fig.update_yaxes(title="Sensitivity (true-positive rate)", range=[0, 1.02], scaleanchor="x", scaleratio=1)
    return style_fig(fig, height, None, legend=True)


def diagnostic_figs(dd: pd.DataFrame, label: str) -> dict:
    """The four R plot(m, which=1:4) panels plus residuals-vs-leverage."""
    out = {}
    hover = dd["pl_name"] if "pl_name" in dd else None
    lx, ly = lowess_xy(dd["fitted"], dd["resid"])
    f = go.Figure(go.Scattergl(x=dd.fitted, y=dd.resid, mode="markers", marker=dict(size=4, opacity=.45, color=ACCENT), text=hover, hovertemplate="%{text}<br>fitted %{x:.3f}<br>resid %{y:.3f}<extra></extra>"))
    f.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=TEXT, width=2), name="LOWESS")); f.add_hline(y=0, line=dict(color=MUTED, dash="dash", width=1))
    f.update_xaxes(title="Fitted values"); f.update_yaxes(title="Residuals"); out["resid_fitted"] = style_fig(f, 380, "Residuals vs fitted", legend=False)

    n = len(dd); order = np.argsort(dd.std_resid.to_numpy()); th = stats.norm.ppf((np.arange(1, n + 1) - .5) / n)
    f = go.Figure(go.Scattergl(x=th, y=dd.std_resid.to_numpy()[order], mode="markers", marker=dict(size=4, opacity=.5, color=ACCENT),
                               text=(hover.to_numpy()[order] if hover is not None else None), hovertemplate="%{text}<br>theoretical %{x:.2f}<br>sample %{y:.2f}<extra></extra>"))
    q1, q3 = np.quantile(dd.std_resid, [.25, .75]); t1, t3 = stats.norm.ppf([.25, .75]); sl = (q3 - q1) / (t3 - t1); ic = q1 - sl * t1
    f.add_trace(go.Scatter(x=[th.min(), th.max()], y=[ic + sl * th.min(), ic + sl * th.max()], mode="lines", line=dict(color=TEXT, dash="dash", width=1.5)))
    f.update_xaxes(title="Theoretical quantiles"); f.update_yaxes(title="Standardised residuals"); out["qq"] = style_fig(f, 380, "Normal Q-Q", legend=False)

    sq = np.sqrt(np.abs(dd.std_resid)); lx, ly = lowess_xy(dd.fitted, sq)
    f = go.Figure(go.Scattergl(x=dd.fitted, y=sq, mode="markers", marker=dict(size=4, opacity=.45, color=ACCENT), text=hover))
    f.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=TEXT, width=2)))
    f.update_xaxes(title="Fitted values"); f.update_yaxes(title="sqrt |standardised residual|"); out["scale_location"] = style_fig(f, 380, "Scale-location", legend=False)

    f = go.Figure(go.Bar(x=np.arange(1, n + 1), y=dd.cooks, marker_color=ACCENT, hovertext=hover))
    f.add_hline(y=4 / n, line=dict(color=WARN, dash="dash", width=1), annotation_text="4/n", annotation_font_color=WARN)
    f.update_xaxes(title="Observation index"); f.update_yaxes(title="Cook's distance"); out["cooks"] = style_fig(f, 380, "Cook's distance (R: plot which = 4)", legend=False)

    lx, ly = lowess_xy(dd.leverage, dd.std_resid)
    f = go.Figure(go.Scattergl(x=dd.leverage, y=dd.std_resid, mode="markers", marker=dict(size=4, opacity=.5, color=dd.cooks, colorscale=[[0, "#5E6F82"], [1, "#E4E7EB"]], showscale=True, colorbar=dict(title="Cook's D")), text=hover))
    f.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=TEXT, width=2))); f.add_hline(y=0, line=dict(color=MUTED, dash="dash", width=1))
    f.update_xaxes(title="Leverage"); f.update_yaxes(title="Standardised residuals"); out["leverage"] = style_fig(f, 380, "Residuals vs leverage", legend=False)
    return out


def lowess_xy(x, y):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    z = lowess(np.asarray(y), np.asarray(x), frac=2 / 3, it=2, delta=0.01 * (np.ptp(x) or 1), return_sorted=True)
    return z[:, 0], z[:, 1]
