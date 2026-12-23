"""Page 5 - Linear regression models 1, 1b, 2 and 3."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import cached as C, models as M, statistics as S
from utils.styling import ACCENT, ACCENT2, TEXT, WARN, download_df, kpi_row, note, equation, page_header, plot, sample_banner, show_table, style_fig, fmt_p
from utils.visualizations import forest, scatter_fit

NAMES = {"(Intercept)": "Intercept", "log_rade": "log10 radius", "log_teff": "log10 stellar Teff", "log_sma": "log10 semi-major axis", "log_srad": "log10 stellar radius",
         "log_per": "log10 orbital period", "teff_k": "Stellar Teff (per 1000 K)", "st_age": "Stellar age (per Gyr)"}


def _nm(t):
    return NAMES.get(t, t.replace("method_grp", "Method: ") + (" (vs Transit)" if t.startswith("method_grp") else ""))


def _equation(fit, y_name, x_names):
    b = fit.res.params; s = f"{y_name} = {b['const']:.3f}"
    for k, nm in x_names.items():
        if k in b:
            s += f" {'+' if b[k] >= 0 else '−'} {abs(b[k]):.3f}·{nm}"
    extra = [c for c in b.index if c.startswith("method_grp")]
    if extra:
        s += " + (method effects)"
    return s + " + ε"


def _block(fit, key, show_robust=True):
    ms = M.model_stats(fit); ct = M.coef_table(fit)
    kpi_row([("Sample size", f"{ms['n']:,}", "complete cases"), ("R²", f"{ms['r2']:.4f}", "share of variance explained"), ("Adjusted R²", f"{ms['adj_r2']:.4f}", "penalised for predictors"),
             ("F-statistic", f"{ms['F']:,.1f}", f"df = {ms['F_df1']}, {ms['F_df2']:,}"), ("Model p-value", fmt_p(ms["model_p"]), "overall F-test"), ("Residual SE", f"{ms['sigma']:.4f}", "log10 units")])
    st.write("")
    t = ct.copy(); t.insert(1, "label", t.term.map(_nm))
    show_table(t, key=key + "_coef", sig=4); download_df(ct.assign(model=fit.label, **{k: v for k, v in ms.items() if k != "model"}), f"{key}_coefficients.csv", key="dl_" + key)
    st.caption("std_error is the classical OLS error; robust_se / robust_p use the HC3 heteroscedasticity-consistent covariance with t-reference (as lmtest::coeftest + car::hccm in R). conf_low / conf_high are classical 95% intervals.")
    return ms, ct


def _pct(b):  # multiplicative effect of +1 unit in a log10-outcome model
    return (10 ** b - 1) * 100


def render(ctx):
    d = ctx.stat
    page_header("Regression models", "Three linear models from the R analysis, all fitted by ordinary least squares on log10 scales. Each model uses only the records that have every variable it needs.")
    sample_banner(len(d), ctx.n_full, "Records available", ctx.stat_uses_filters and len(d) != ctx.n_full)
    F = C.fits(d); m1, m1b, m2, m3 = F["m1"], F["m1b"], F["m2"], F["m3"]
    tabs = st.tabs(["Model 1: mass ~ radius", "Model 1b: add method", "Model 2: equilibrium temperature", "Model 3: radius", "Coefficient overview"])

    # ---------------------------------------------------------------- M1
    with tabs[0]:
        st.markdown("### Model 1: planet mass and planet radius")
        equation("log10(Planet mass) = β0 + β1 · log10(Planet radius) + ε")
        equation(_equation(m1, "log10(M)", {"log_rade": "log10(R)"}))
        ms, ct = _block(m1, "m1")
        b0, b1 = ct.estimate[0], ct.estimate[1]; lo0, hi0 = ct.conf_low[0], ct.conf_high[0]; lo1, hi1 = ct.conf_low[1], ct.conf_high[1]
        r_dis = (ct.p_value[1] < .05) == (ct.robust_p[1] < .05)
        with st.expander("What the coefficients mean", expanded=True):
            st.markdown(f"- **Intercept ({b0:.3f}).** The expected log10 mass of a planet with radius 1 Earth radius (log10 radius = 0), i.e. about {10 ** b0:.2f} Earth masses (95% CI {10 ** lo0:.2f} to {10 ** hi0:.2f}). "
                        "It sits at the edge of the data for large planets and has little scientific meaning on its own.\n"
                        f"- **Slope ({b1:.3f}, 95% CI {lo1:.3f} to {hi1:.3f}).** Each 10-fold increase in radius is associated with a {10 ** b1:,.0f}-fold increase in mass; doubling radius multiplies expected mass by {2 ** b1:.2f}. "
                        "In a power law M ∝ R^k the slope is k.\n"
                        f"- **Fit.** R² = {ms['r2']:.3f}: radius alone accounts for {100 * ms['r2']:.1f}% of the variance in log10 mass; the typical residual is {ms['sigma']:.2f} in log10 units (a factor of {10 ** ms['sigma']:.1f}).\n"
                        f"- **Robustness.** Classical and HC3-robust tests {'agree' if r_dis else 'disagree'} on the slope's significance (robust SE {ct.robust_se[1]:.4f} vs classical {ct.std_error[1]:.4f}).")
        color = st.checkbox("Colour by discovery method", True, key="rm_m1col")
        dd = m1.data.join(d[["pl_name", "method_grp"]])
        plot(scatter_fit(dd, "log_rade", "log_mass", "method_grp" if color else None, False, False, True, f"log10 mass versus log10 radius (n = {len(dd):,})", 480,
                         "log10 planet radius (Earth radii)", "log10 planet mass (Earth masses)"), key="rm_m1scat")
        note("A single straight line is imposed across planets of very different kinds (rocky, ice giant, gas giant), so the slope is an average. Residual patterns in the diagnostics page show where it fails. Association does not mean larger radius causes larger mass.")

    # ---------------------------------------------------------------- M1b
    with tabs[1]:
        st.markdown("### Model 1b: adds discovery method (reference = Transit)")
        equation("log10(Planet mass) = β0 + β1 · log10(Planet radius) + Σ γk · Method(k) + ε")
        ms, ct = _block(m1b, "m1b")
        nf = M.nested_f(m1, m1b); show_table(nf, key="rm_nested", sig=5); download_df(nf, "model1_nested_f_test.csv", key="dl_nested")
        row = nf.iloc[1]; dr2 = m1b.res.rsquared - m1.res.rsquared
        note(f"<b>Nested F-test.</b> Adding {int(row.df_diff)} method indicators raises R² from {m1.res.rsquared:.4f} to {m1b.res.rsquared:.4f} (Δ = {dr2:.4f}); F = {row.F:,.1f}, p = {fmt_p(row['Pr(>F)'])}. "
             + ("Method has statistically significant additional explanatory power beyond radius, " if row["Pr(>F)"] < .05 else "There is no evidence that method adds explanatory power, ")
             + f"but the practical gain is {'small' if dr2 < .05 else 'noticeable'} ({100 * dr2:.1f} percentage points of variance). Method coefficients are on the log10-mass scale: a coefficient c means mass is 10^c times that of a Transit planet of the same radius.", "result")
        meth = ct[ct.term.str.startswith("method_grp")].copy(); meth["mass_factor_vs_transit"] = 10 ** meth.estimate
        show_table(meth.assign(term=meth.term.map(_nm))[["term", "estimate", "conf_low", "conf_high", "mass_factor_vs_transit"]], key="rm_methfac")

    # ---------------------------------------------------------------- M2
    with tabs[2]:
        st.markdown("### Model 2: planet equilibrium temperature")
        st.markdown("The equilibrium temperature of a planet in energy balance with its star is proportional to the stellar effective temperature times the square root of (stellar radius ÷ orbital distance):")
        equation("Teq ∝ Teff · √(R★ / a)  ⇒  log10 Teq = c + 1·log10 Teff + 0.5·log10 R★ − 0.5·log10 a")
        equation(_equation(m2, "log10(Teq)", {"log_teff": "log10(Teff)", "log_sma": "log10(a)", "log_srad": "log10(R★)"}))
        ms, ct = _block(m2, "m2")
        th = ct[ct.term.isin(M.THEORY_M2)].copy(); th["theory"] = th.term.map(M.THEORY_M2); th["difference"] = th.estimate - th.theory
        th["theory_in_95CI"] = (th.conf_low <= th.theory) & (th.theory <= th.conf_high)
        th["robust_low"] = th.estimate - np.array([__import__("scipy").stats.t.ppf(.975, m2.res.df_resid)] * len(th)) * th.robust_se
        th["robust_high"] = th.estimate + np.array([__import__("scipy").stats.t.ppf(.975, m2.res.df_resid)] * len(th)) * th.robust_se
        th["theory_in_robust_CI"] = (th.robust_low <= th.theory) & (th.theory <= th.robust_high)
        st.markdown("#### Fitted coefficients versus theory")
        show_table(th.assign(term=th.term.map(_nm))[["term", "theory", "estimate", "difference", "conf_low", "conf_high", "theory_in_95CI", "robust_low", "robust_high", "theory_in_robust_CI"]], key="rm_theory", sig=4)
        lab = [_nm(t) for t in th.term]
        plot(forest(lab, th.estimate, th.conf_low, th.conf_high, 0, False, "Coefficient (95% classical CI) and theoretical value", 280,
                    extra=dict(x=list(th.theory), y=lab, name="Theoretical value")), key="rm_m2forest")
        smaller = (th.estimate.abs() < th.theory.abs()).all()
        note(f"<b>Reading the comparison.</b> {int(th.theory_in_95CI.sum())} of 3 classical intervals contain the theoretical exponent ({int(th.theory_in_robust_CI.sum())} of 3 using HC3 robust intervals). "
             + ("All three fitted exponents are smaller in magnitude than theory. " if smaller else "")
             + f"R² = {ms['r2']:.3f}, so the energy-balance variables explain most but not all of the variation in catalogued Teq. With thousands of observations even small departures exclude the exact theoretical value, "
             "so interpret the size of the departure, not only whether the interval contains it. Candidate reasons (not tested here): measurement error in the predictors, catalogue values of Teq computed under assumed albedo and heat redistribution, and "
             "records where one star's parameters feed several planets. The diagnostics page shows the strongly non-normal, heavy-tailed residuals of this model.", "result")
        dd = m2.data.assign(fitted=m2.res.fittedvalues).join(d[["pl_name", "method_grp"]])
        lo, hi = float(min(dd.log_eqt.min(), dd.fitted.min())), float(max(dd.log_eqt.max(), dd.fitted.max()))
        f = go.Figure(go.Scattergl(x=dd.fitted, y=dd.log_eqt, mode="markers", marker=dict(size=4, opacity=.45, color=ACCENT), text=dd.pl_name))
        f.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=TEXT, dash="dash"), name="y = x"))
        f.update_xaxes(title="Fitted log10 Teq (model)"); f.update_yaxes(title="Observed log10 Teq (catalogue)")
        plot(style_fig(f, 440, f"Observed versus fitted log10 equilibrium temperature (n = {len(dd):,})", legend=False), key="rm_m2fit")

    # ---------------------------------------------------------------- M3
    with tabs[3]:
        st.markdown("### Model 3: planet radius, orbital period, host-star temperature, age and method")
        equation("log10(Radius) = β0 + β1·log10(Period) + β2·Teff(1000 K) + β3·Age(Gyr) + Σ γk · Method(k) + ε")
        equation(_equation(m3, "log10(R)", {"log_per": "log10(P)", "teff_k": "Teff/1000", "st_age": "Age"}))
        ms, ct = _block(m3, "m3")
        absent = [c for c in d.method_grp.cat.categories if c not in m3.data["method_grp"].astype(str).unique()]
        if absent:
            note(f"No complete cases exist for: <b>{', '.join(absent)}</b> (these records lack period, stellar age or both), so no coefficient is estimated for them and they do not contribute to this model. The reference category is {m3.ref}.", "caution")
        x = ct.set_index("term")
        with st.expander("What the coefficients mean", expanded=True):
            lines = []
            if "log_per" in x.index: lines.append(f"- **log10 period ({x.estimate['log_per']:.3f}).** Each 10-fold increase in period is associated with a {_pct(x.estimate['log_per']):+.1f}% change in radius, holding the other terms fixed.")
            if "teff_k" in x.index: lines.append(f"- **Stellar Teff ({x.estimate['teff_k']:.3f} per 1000 K).** Planets around hotter stars are on average {_pct(x.estimate['teff_k']):+.1f}% larger per 1000 K, holding the others fixed (HC3 p = {fmt_p(x.robust_p['teff_k'])}).")
            if "st_age" in x.index: lines.append(f"- **Stellar age ({x.estimate['st_age']:.4f} per Gyr).** {'No reliable association' if x.robust_p['st_age'] >= .05 else 'A small association'} with radius (HC3 p = {fmt_p(x.robust_p['st_age'])}; 95% CI {x.conf_low['st_age']:.4f} to {x.conf_high['st_age']:.4f}).")
            lines.append(f"- **Method terms.** Relative to Transit planets, other methods find planets whose radius is larger by the factors shown in the table below, after adjusting for the other predictors. These reflect detection sensitivity as much as true differences.")
            lines.append(f"- **Fit.** R² = {ms['r2']:.3f}: the model explains {100 * ms['r2']:.1f}% of variance in log10 radius, leaving most variation unexplained.")
            st.markdown("\n".join(lines))
        meth = ct[ct.term.str.startswith("method_grp")].copy(); meth["radius_factor_vs_transit"] = 10 ** meth.estimate
        show_table(meth.assign(term=meth.term.map(_nm))[["term", "estimate", "conf_low", "conf_high", "radius_factor_vs_transit"]], key="rm_m3meth")
        nz = ct[ct.term != "(Intercept)"]
        plot(forest([_nm(t) for t in nz.term], nz.estimate, nz.conf_low, nz.conf_high, 0, False, "Coefficient (95% CI)", 120 + 42 * len(nz)), key="rm_m3forest")
        dd = m3.data.assign(fitted=m3.res.fittedvalues).join(d[["pl_name"]])
        f = go.Figure(go.Scattergl(x=dd.fitted, y=dd.log_rade, mode="markers", marker=dict(size=4, opacity=.45, color=ACCENT), text=dd.pl_name))
        lo, hi = float(min(dd.log_rade.min(), dd.fitted.min())), float(max(dd.log_rade.max(), dd.fitted.max()))
        f.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=TEXT, dash="dash")))
        f.update_xaxes(title="Fitted log10 radius"); f.update_yaxes(title="Observed log10 radius")
        plot(style_fig(f, 420, f"Observed versus fitted log10 radius (n = {len(dd):,})", legend=False), key="rm_m3fit")

    # ---------------------------------------------------------------- overview
    with tabs[4]:
        st.markdown("### Coefficient plot (R Fig 14)")
        for fit, ttl in [(m1, "Model 1"), (m2, "Model 2"), (m3, "Model 3")]:
            ct = M.coef_table(fit); nz = ct[ct.term != "(Intercept)"]
            plot(forest([_nm(t) for t in nz.term], nz.estimate, nz.conf_low, nz.conf_high, 0, False, "Coefficient (log10 scale for log predictors) with 95% CI", 120 + 46 * len(nz)), key=f"rm_ov_{ttl}")
            st.caption(f"{ttl}: {fit.label}")
        allm = pd.DataFrame([M.model_stats(f) for f in (m1, m1b, m2, m3)]); show_table(allm, key="rm_allm"); download_df(allm, "regression_model_summaries.csv", key="dl_allm")
        note("Models with different outcomes and samples are not directly comparable by R²; AIC and BIC are comparable only for models fitted to the same observations (Model 1 and 1b).")
