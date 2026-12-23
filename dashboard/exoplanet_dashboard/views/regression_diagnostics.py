"""Page 6 - Regression diagnostics."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import cached as C, models as M
from utils.styling import download_df, kpi_row, note, page_header, plot, sample_banner, show_table, fmt_p
from utils.visualizations import diagnostic_figs

TESTS = {
    "Residuals versus fitted": "Checks linearity and constant spread. A flat, structureless band around zero is ideal; curvature suggests a missing non-linear term and a funnel suggests unequal variance.",
    "Normal Q-Q": "Compares standardised residuals with a normal distribution. Points along the line mean normal errors; curved ends mean heavy or light tails. Inference on means is fairly robust to this with large samples.",
    "Scale-location": "Plots the square root of absolute standardised residuals against fitted values. A flat line indicates constant variance; a trend indicates heteroscedasticity.",
    "Residuals versus leverage / Cook's distance": "Finds observations with unusual predictor values (leverage) or that move the fit when removed (Cook's distance). The 4/n line is a screening rule, not a limit; large values need scientific review, not automatic removal.",
    "Breusch-Pagan": "Tests H0: residual variance is constant. Studentised (Koenker) version, as R's bptest. With thousands of rows it detects tiny departures, so look at the scale-location plot too. HC3 errors on the coefficients page guard against this.",
    "Shapiro-Wilk": "Tests H0: residuals are normal, on a random subsample of up to 5,000. Extremely sensitive at this size; read it with skewness, kurtosis and the Q-Q plot.",
    "Residual skewness / excess kurtosis": "Moment measures of asymmetry (0 = symmetric) and tail weight (0 = normal). Values far from 0 describe how non-normal the errors are.",
    "VIF (GVIF)": "Variance inflation measures how much multicollinearity inflates a coefficient's variance. For multi-level factors the generalised VIF is scaled as GVIF^(1/(2·df)); the R code reports the largest squared value. Roughly, below 5 is unproblematic.",
    "Cook's distance": "Count of observations with Cook's D above 4/n and the maximum value. Values above 1 mark very influential points.",
    "RESET": "Ramsey's test adds the squared fitted values to the model; a significant result suggests the linear specification misses a non-linear pattern.",
}


def _flag(name, r):
    if name == "Breusch-Pagan": return ("Evidence of non-constant variance", r["breusch_pagan_p"] < .05)
    if name == "Shapiro-Wilk": return ("Residuals depart from normality", r["shapiro_p"] < .05)
    if name == "RESET": return ("Possible non-linearity / misspecification", r["RESET_p"] < .05)
    if name == "VIF (GVIF)": return ("Multicollinearity concern (> 5)" if r["max_vif"] > 5 else "No multicollinearity concern", r["max_vif"] > 5) if pd.notna(r["max_vif"]) else ("Not applicable (single predictor)", False)
    if name == "Cook's distance": return ("At least one very influential point (> 1)" if r["max_cooks"] > 1 else "No point with Cook's D > 1", r["max_cooks"] > 1)
    return ("", False)


def render(ctx):
    d = ctx.stat
    page_header("Regression diagnostics", "Assumption checks for each linear model. No single test decides whether a model is adequate: each result is a piece of evidence to read with the plots.")
    sample_banner(len(d), ctx.n_full, "Records available", ctx.stat_uses_filters and len(d) != ctx.n_full)
    F = C.fits(d); fits = {"Model 1": F["m1"], "Model 1b": F["m1b"], "Model 2": F["m2"], "Model 3": F["m3"]}
    diag = pd.DataFrame([M.reg_diag(f) for f in fits.values()]); diag.insert(0, "name", list(fits))
    st.markdown("### All models at a glance (R Table 18)")
    show_table(diag.drop(columns=["model"]), key="dg_all", sig=4); download_df(diag, "regression_diagnostics.csv", key="dl_dg")
    st.caption("Breusch-Pagan and RESET p-values below 2.2e-16 are shown as such. Shapiro-Wilk uses a random 5,000-residual subsample (Python generator, seed 2026; R's differs, so W is close to but not identical with the R output). max_vif for Model 1 is NA because VIF needs at least two predictors.")
    pick = st.radio("Model", list(fits), horizontal=True, key="dg_model")
    fit = fits[pick]; r = diag[diag.name == pick].iloc[0]
    st.markdown(f"## {fit.label}")
    kpi_row([("n", f"{int(r.n):,}", ""), ("Breusch-Pagan p", fmt_p(r.breusch_pagan_p), f"LM = {r.breusch_pagan_stat:,.1f}, df = {r.breusch_pagan_df}"), ("Shapiro-Wilk W", f"{r.shapiro_W_resid:.4f}", f"p {fmt_p(r.shapiro_p)}"),
             ("Skew / ex. kurtosis", f"{r.resid_skew:.2f} / {r.resid_kurt:.2f}", "residuals"), ("RESET p", fmt_p(r.RESET_p), f"F = {r.RESET_F:,.1f}"), ("Max Cook's D", f"{r.max_cooks:.3f}", f"{int(r.n_cooks_gt_4n)} above 4/n")])
    st.write("")
    dd = M.diag_frame(fit).join(ctx.full[["pl_name"]], rsuffix="_x") if "pl_name" not in fit.data else M.diag_frame(fit)
    if "pl_name" not in dd:
        dd["pl_name"] = ctx.full.loc[dd.index, "pl_name"]
    figs = diagnostic_figs(dd, fit.label)
    c1, c2 = st.columns(2)
    with c1: plot(figs["resid_fitted"], key="dg_f1"); plot(figs["scale_location"], key="dg_f3")
    with c2: plot(figs["qq"], key="dg_f2"); plot(figs["leverage"], key="dg_f5")
    plot(figs["cooks"], key="dg_f4")

    st.markdown("### Interpretation of each diagnostic")
    for name, text in TESTS.items():
        res, flag = _flag(name, r) if name in ("Breusch-Pagan", "Shapiro-Wilk", "RESET", "VIF (GVIF)", "Cook's distance") else ("", False)
        with st.expander(name + (f"  —  {res}" if res else "")):
            st.markdown(f"**What it checks.** {text}")
            if name == "Breusch-Pagan": st.markdown(f"**Result.** LM = {r.breusch_pagan_stat:,.2f}, df = {r.breusch_pagan_df}, p = {fmt_p(r.breusch_pagan_p)}. {'Variance changes with the predictors; classical standard errors are unreliable here, so prefer the HC3 robust errors.' if r.breusch_pagan_p < .05 else 'No evidence of unequal variance.'}")
            if name == "Shapiro-Wilk": st.markdown(f"**Result.** W = {r.shapiro_W_resid:.4f}, p = {fmt_p(r.shapiro_p)}. {'Residuals are not normal; point estimates remain unbiased but exact small-sample intervals are not guaranteed.' if r.shapiro_p < .05 else 'No departure from normality detected.'}")
            if name == "Residual skewness / excess kurtosis": st.markdown(f"**Result.** Skewness {r.resid_skew:.2f}, excess kurtosis {r.resid_kurt:.2f}: {'heavy-tailed' if r.resid_kurt > 1 else 'light-tailed' if r.resid_kurt < -1 else 'tails close to normal'} and {'right' if r.resid_skew > .5 else 'left' if r.resid_skew < -.5 else 'roughly symmetric'}.")
            if name == "RESET": st.markdown(f"**Result.** F = {r.RESET_F:,.2f}, p = {fmt_p(r.RESET_p)}. {'The linear form may miss curvature; see the residual plot for where.' if r.RESET_p < .05 else 'No evidence of misspecification of this kind.'}")
            if name == "VIF (GVIF)":
                g = M.gvif(fit.res, fit.terms)
                if g.empty: st.markdown("**Result.** Not applicable: Model 1 has a single predictor.")
                else: show_table(g, key=f"dg_vif_{pick}"); st.markdown(f"Largest squared adjusted GVIF (as in R): **{r.max_vif:.3f}**.")
            if name == "Cook's distance":
                st.markdown(f"**Result.** {int(r.n_cooks_gt_4n)} of {int(r.n):,} observations exceed 4/n ({100 * r.n_cooks_gt_4n / r.n:.1f}%); the largest Cook's D is {r.max_cooks:.3f}.")
                top = dd.nlargest(10, "cooks")[["pl_name", "fitted", "resid", "std_resid", "leverage", "cooks"]]; show_table(top, key=f"dg_cooks_{pick}", sig=4)
    summ = []
    if r.breusch_pagan_p < .05: summ.append("non-constant variance (use the HC3 errors)")
    if r.shapiro_p < .05: summ.append("non-normal residuals")
    if r.RESET_p < .05: summ.append("possible non-linearity")
    if pd.notna(r.max_vif) and r.max_vif > 5: summ.append("multicollinearity")
    if r.max_cooks > 1: summ.append("highly influential observations")
    note(f"<b>Overall reading for {pick}.</b> " + (("Flagged: " + ", ".join(summ) + ". ") if summ else "No diagnostic flags a problem. ")
         + "Large samples make formal tests flag small departures, so judge their size from the plots. These checks describe assumption quality; they do not turn an association into a causal effect.", "result" if not summ else "caution")
