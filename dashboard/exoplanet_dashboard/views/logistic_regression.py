"""Page 7 - Logistic regression for controversy status."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import cached as C, models as M
from utils.styling import ACCENT, ACCENT2, WARN, download_df, kpi_row, note, equation, page_header, plot, sample_banner, show_table, style_fig, fmt_p
from utils.visualizations import forest, roc_figure

LAB = M.LOGIT_TERMS


def _sentence(term, o, lo, hi):
    ci = f"95% CI {lo:.2f} to {hi:.2f}"
    cross = lo <= 1 <= hi
    if term == "log_per": s = f"each 10-fold increase in orbital period multiplies the odds of a controversial flag by {o:.2f}"
    elif term == "teff_k": s = f"each additional 1000 K of host-star temperature multiplies the odds by {o:.2f}"
    elif term == "year_c": s = f"each later discovery year multiplies the odds by {o:.3f}"
    else: s = f"the odds are {o:.1f} times those of the Transit reference group"
    return f"{s} ({ci}); " + ("the interval includes 1, so the data are compatible with no association." if cross else "the interval excludes 1.")


def render(ctx):
    d = ctx.stat
    page_header("Logistic regression: controversy status", "Which record characteristics are associated with a planet's confirmation status having been questioned? Outcome: 0 = not controversial, 1 = controversial.")
    sample_banner(len(d), ctx.n_full, "Records available", ctx.stat_uses_filters and len(d) != ctx.n_full)
    L = C.logistic(d)
    if L is None:
        st.warning("Too few controversial or non-controversial records in the current sample to fit the model (at least 5 of each are needed)."); return
    P = L["perf"]
    equation("logit P(controversial) = β0 + β1·log10(Period) + β2·Teff(1000 K) + β3·Discovery year + β4·[Radial Velocity] + β5·[Other methods]")
    st.markdown("Reference category for discovery method: **Transit**. Predictors and coding follow the R file: log10 orbital period (per 10-fold increase), stellar effective temperature (per 1000 K), discovery year (per year), and method (Transit, Radial Velocity, Other methods).")
    kpi_row([("Model sample", f"{P['n']:,}", "complete cases"), ("Events", f"{P['events']}", "controversial"), ("Non-events", f"{P['non_events']:,}", "not controversial"), ("Events per parameter", f"{P['events_per_param']:.1f}", "5 parameters; > 10 is the usual guide")])
    tot_flag = int((d.pl_controv_flag == 1).sum())
    if tot_flag > P["events"]:
        st.caption(f"{tot_flag - P['events']} of {tot_flag} controversial records lack a predictor value (period or stellar temperature) and are excluded from the model.")
    st.write("")
    tabs = st.tabs(["Odds ratios", "Coefficients", "Discrimination (ROC / AUC)", "Model fit", "How to read this"])

    with tabs[0]:
        orr = L["or_table"].copy(); orr.insert(1, "label", orr.term.map(LAB))
        show_table(orr, key="lg_or", sig=4); download_df(orr, "logistic_odds_ratios.csv", key="dl_lg_or")
        st.caption("Crude = one predictor at a time; adjusted = all predictors together. Confidence intervals are profile-likelihood (the R/broom default), p-values are Wald z-tests. Odds ratios above 1 mean higher odds of a controversial flag.")
        adj = L["or_table"]; labs = [LAB[t] for t in adj.term]
        c1, c2 = st.columns(2)
        with c1:
            plot(forest(labs, adj.adj_OR, adj.adj_low, adj.adj_high, 1, True, "Adjusted odds ratio (log scale) with 95% CI", 340, texts=[f"{o:.2f} ({a:.2f}–{b:.2f})" for o, a, b in zip(adj.adj_OR, adj.adj_low, adj.adj_high)]), key="lg_forest")
        with c2:
            fg = go.Figure()
            fg.add_vline(x=1, line=dict(color="#777", dash="dash"))
            for nm, o, a, b, col, off in [("Crude", adj.crude_OR, adj.crude_low, adj.crude_high, ACCENT2, -.12), ("Adjusted", adj.adj_OR, adj.adj_low, adj.adj_high, ACCENT, .12)]:
                fg.add_trace(go.Scatter(x=o, y=[i + off for i in range(len(labs))], mode="markers", name=nm, marker=dict(color=col, size=8),
                                        error_x=dict(type="data", symmetric=False, array=np.array(b) - np.array(o), arrayminus=np.array(o) - np.array(a), color=col, thickness=1.4)))
            fg.update_xaxes(type="log", title="Odds ratio (log scale)"); fg.update_yaxes(tickvals=list(range(len(labs))), ticktext=labs, autorange="reversed")
            plot(style_fig(fg, 340, "Crude versus adjusted"), key="lg_crudeadj")
        st.markdown("#### What each adjusted odds ratio says")
        for r in adj.itertuples():
            st.markdown(f"- **{LAB[r.term]}**: {_sentence(r.term, r.adj_OR, r.adj_low, r.adj_high)}")
        big = adj[(adj.adj_high / adj.adj_low) > 10]
        if len(big):
            note("Very wide intervals (upper limit more than 10 times the lower) for " + ", ".join(LAB[t] for t in big.term) + " reflect how few controversial records exist in those groups: the size of those odds ratios is poorly determined even though their direction is clear.", "caution")
        st.markdown("#### Records by method and outcome"); tb = L["table_method"].reset_index(); tb.columns = ["method", "not controversial", "controversial"]
        tb["% controversial"] = (100 * tb.controversial / (tb["not controversial"] + tb.controversial)).round(2); show_table(tb, key="lg_tm")

    with tabs[1]:
        co = L["adj"].copy(); co.insert(1, "label", co.term.map(LAB))
        show_table(co, key="lg_coef", sig=4); download_df(co, "logistic_coefficients.csv", key="dl_lg_coef")
        st.caption("Coefficients are log-odds. coef_low / coef_high are the profile-likelihood limits; OR columns are exp(coefficient). The intercept is omitted from the odds-ratio table as in R.")

    with tabs[2]:
        c1, c2 = st.columns([3, 2])
        with c1:
            plot(roc_figure(L["fpr"], L["tpr"], P["apparent_AUC"]), key="lg_roc")
        with c2:
            show_table(pd.DataFrame([("Apparent AUC (fitted on all data)", P["apparent_AUC"], f"{P['AUC_low']:.3f} to {P['AUC_high']:.3f} (DeLong 95% CI)"),
                                     ("10-fold cross-validated AUC", P["cv10_AUC"], "pooled out-of-fold predictions"),
                                     ("Optimism (apparent − CV)", P["apparent_AUC"] - P["cv10_AUC"], "how much the in-sample AUC flatters the model")],
                                    columns=["measure", "value", "note"]), key="lg_auc")
            reps = L["cv_repeats"]; fa = L["cv"]["fold_auc"]
            st.markdown(f"**CV stability.** With {len(reps)} other random fold assignments the pooled CV AUC ranges from {min(reps):.3f} to {max(reps):.3f}. "
                        f"Per-fold AUCs in the main run range from {min(fa):.2f} to {max(fa):.2f}, because each fold holds out only about {P['events'] // 10} events.")
        cv = P["cv10_AUC"]; ap = P["apparent_AUC"]
        quality = "excellent" if cv >= .9 else "good" if cv >= .8 else "moderate" if cv >= .7 else "poor" if cv >= .6 else "negligible"
        note(f"<b>Reading the AUC.</b> The AUC is the probability that a randomly chosen controversial record receives a higher predicted probability than a randomly chosen non-controversial one (0.5 = chance, 1 = perfect). "
             f"The apparent AUC of {ap:.3f} comes from the same data used to fit the model and is optimistic. The out-of-sample estimate is {cv:.3f}, which is {quality} discrimination by conventional benchmarks. "
             f"The interval {P['AUC_low']:.3f} to {P['AUC_high']:.3f} is wide because there are only {P['events']} events. "
             "Good discrimination of how records are flagged does not make this a validated predictor of whether a planet is real: the model largely rediscovers that some methods have more flagged records.", "result")
        pr = pd.DataFrame({"predicted": L["cv"]["pred"], "status": np.where(L["data"].y.to_numpy() == 1, "Controversial", "Not controversial")})
        fb = go.Figure()
        for s_, c_ in [("Not controversial", ACCENT), ("Controversial", WARN)]:
            fb.add_trace(go.Box(y=pr[pr.status == s_].predicted, name=s_, marker_color=c_, line_color=ACCENT2))
        fb.update_yaxes(title="Cross-validated predicted probability", type="log")
        plot(style_fig(fb, 340, "Out-of-fold predicted probability by actual status (log axis)", legend=False), key="lg_pred")

    with tabs[3]:
        kpi_row([("Null deviance", f"{P['null_deviance']:.2f}", "intercept only"), ("Residual deviance", f"{P['residual_deviance']:.2f}", "fitted model"), ("Likelihood-ratio χ²", f"{P['LR_chisq']:.2f}", f"df = {P['LR_df']}"),
                 ("LR p-value", fmt_p(P["LR_p"]), "vs null model"), ("McFadden pseudo-R²", f"{P['McFadden_R2']:.3f}", "1 − dev/null dev"), ("AIC", f"{P['AIC']:.1f}", "")])
        st.write("")
        st.markdown("#### Variance inflation factors"); show_table(L["vif"], key="lg_vif")
        st.caption(f"Largest squared adjusted GVIF (as reported in R): {P['max_vif']:.3f}. Values below about 5 indicate that collinearity among predictors is not a concern.")
        note(f"The likelihood-ratio test asks whether the predictors together improve on a model with no predictors (χ² = {P['LR_chisq']:.1f}, df = {P['LR_df']}, p {fmt_p(P['LR_p'])}). "
             f"McFadden's R² of {P['McFadden_R2']:.2f} is {'in the range often described as a good fit (0.2 to 0.4)' if .2 <= P['McFadden_R2'] <= .4 else 'outside 0.2 to 0.4'}; it is not comparable with the R² of a linear model.")

    with tabs[4]:
        st.markdown("**Odds and odds ratios.** If 1 in 5 records were flagged, the odds are 1 to 4 (0.25). An odds ratio compares the odds in two situations: 2.0 means the odds double, 0.5 means they halve, and 1 means no difference. "
                    "For a numeric predictor the ratio is per unit change; the interval shows the range of values compatible with the data.")
        st.markdown("**Odds are not probabilities.** When the outcome is rare (here " + f"{100 * P['events'] / P['n']:.1f}% of model records" + "), odds ratios are close to risk ratios, but they can still look large when the baseline is tiny.")
        st.markdown("**Apparent versus cross-validated performance.** Apparent performance measures how well the model describes the data it was fitted to. Cross-validation repeatedly hides a tenth of the records, fits on the rest and predicts the hidden part, which estimates performance on new data. "
                    "The difference between them is the optimism.")
        st.markdown("**Limits.** Only a handful of events support five parameters, planets in the same system are not independent, and the model relates flags to record characteristics, not to the underlying reality of any planet. "
                    "Python's 10 folds are assigned with a different random generator from R's, so the CV AUC matches R's closely but not exactly.")
