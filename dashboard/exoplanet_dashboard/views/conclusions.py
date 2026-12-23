"""Page 11 - Research findings and conclusion."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import cached as C, findings as F, statistics as S
from utils.data_loader import NUM_VARS
from utils.mapping import MAP_DF
from utils.styling import download_df, kpi_row, note, page_header, sample_banner, show_table


def render(ctx):
    d = ctx.stat
    page_header("Research findings and conclusion", "Findings are organised by research question. Every number is computed from the data on this page's sample; the wording adapts to the results.")
    sample_banner(len(d), ctx.n_full, "Findings computed from", ctx.stat_uses_filters and len(d) != ctx.n_full)
    try:
        with st.spinner("Computing all analyses…"):
            rows = F.rq_table(d); overall = F.overall(d)
    except F.InsufficientData as e:
        st.info(str(e) + " Widen the filters or press Reset filters to see the findings. The limitations below still apply."); rows, overall = [], ""
    for r in rows:
        title = f"{r['rq']}: {F.RQ_FOCUS.get(r['rq'], r['investigated'])}"
        with st.expander(title, expanded=r["rq"] in ("RQ1", "RQ2")):
            st.markdown(f"**What was investigated.** {r['investigated']}")
            st.markdown(f"**Method.** {r['method']}")
            st.markdown(f"**Main numerical evidence.** {r['evidence']}")
            st.markdown(f"**Interpretation.** {r['interpretation']}")
            note(f"<b>Conclusion.</b> {r['conclusion']}", "result")
    if rows:
        st.markdown("## Overall conclusion")
        note(overall, "result")
        out = pd.DataFrame(rows)[["rq", "investigated", "method", "evidence", "interpretation", "conclusion"]]
        download_df(out, "research_findings.csv", "Download findings table (CSV)", key="dl_concl")

    st.markdown("## Limitations and caveats")
    miss = {v: 100 * d[v].isna().mean() for v in NUM_VARS}; worst = sorted(miss.items(), key=lambda kv: -kv[1])[:3]
    cc = int(d[NUM_VARS].notna().all(axis=1).sum()); L = C.logistic(d)
    items = [
        ("Association, not causation", "All results describe associations in a catalogue. Strong relationships between linked quantities (period and orbit size, temperature and flux, density and mass or radius) hold by definition or physics."),
        ("Selection and detection bias", "Which planets are found depends on the method, instrument and survey. Group, era and system differences are confounded with these, so they should not be read as properties of the planet population."),
        ("Missing data and changing sample sizes", f"No values were imputed. The most incomplete variables are {', '.join(f'{k} ({v:.0f}% missing)' for k, v in worst)}; only {cc:,} of {len(d):,} records ({100 * cc / len(d):.1f}%) have all 13 numeric variables. Every analysis uses its own complete cases, so N differs between tests, and results from different samples are not strictly comparable."),
        ("Non-independence", f"{d.hostname.nunique():,} host stars supply {len(d):,} rows, and system-level fields repeat. Tests that treat rows as independent give p-values that are too small; effect sizes and intervals are more trustworthy than p-values."),
        ("Large-sample significance", "With thousands of rows, tiny effects are significant. Effect sizes (ρ, η²[H], rank-biserial, Cramér's V, R²) are reported with each test; significance alone is never taken as importance."),
        ("Multiple testing", "Holm adjustment is applied within each family of tests as in the R analysis (for example across the 16 correlations); results across families are not further adjusted."),
        ("Regression assumptions", "Diagnostics show heteroscedasticity and non-normal residuals in several models; HC3 robust errors protect the coefficient inference, but prediction intervals from these models would not be reliable."),
        ("Logistic model", (f"Only {L['perf']['events']} controversial records support the model ({L['perf']['events_per_param']:.1f} events per parameter), intervals for the method effects are wide, and the cross-validated AUC ({L['perf']['cv10_AUC']:.3f}) is lower than the apparent AUC ({L['perf']['apparent_AUC']:.3f}). It describes flagging patterns and should not be used to judge individual planets." if L else "Not enough events to fit the model.")),
        ("Measurement definitions", "Mass is a true mass or M sin i depending on method; equilibrium temperature and insolation are model-based; semi-major axis may be a projected separation for imaging and microlensing; zero eccentricities may be assumed rather than measured."),
        ("Incomplete final year", f"{int(d.disc_year.max())} was in progress at extraction, so the last era and the last year in the trend are partial." if d.disc_year.max() >= 2026 else "All years in the data are complete."),
    ]
    for h, t in items:
        st.markdown(f'<div class="xp-note"><b>{h}.</b> {t}</div>', unsafe_allow_html=True)

    st.markdown("## From R to Python: reproducibility map")
    st.write("Every table and figure in the R Markdown file, the Python function that reproduces it, and the dashboard page where it appears.")
    flt = st.radio("Show", ["All", "Reproduced", "Reproduced; documented difference", "Added"], horizontal=True, key="cl_map")
    m = MAP_DF if flt == "All" else MAP_DF[MAP_DF.Status == flt]
    show_table(m, height=420, key="cl_mapt"); download_df(MAP_DF, "r_to_python_map.csv", key="dl_map")
    st.markdown("### Differences from the R output")
    diffs = [
        ("Random numbers", "R's set.seed(2026) streams cannot be reproduced in Python. Affected: the Shapiro-Wilk subsample, the cross-validation fold assignment, and Monte-Carlo p-values for chi-square and Fisher tests. Methods are identical; values are close but not identical."),
        ("Effect-size label", "The R column epsilon2_H comes from rstatix::kruskal_effsize, which returns eta-squared based on H, (H − k + 1)/(N − k). The dashboard uses that formula and calls it η²[H]."),
        ("Rank-biserial interval", "effectsize::rank_biserial's interval was reimplemented from the documented Fisher-z approach; it was not compared against R output."),
        ("Profile-likelihood intervals", "Computed by root-finding on the deviance. R's confint.glm uses an interpolated profile, so limits agree to several digits but are not guaranteed identical."),
        ("Fisher exact odds-ratio interval", "The dashboard reports exact roots of the conditional likelihood (scipy). R's fisher.test finds them with uniroot at a loose default tolerance, so its printed limits can differ slightly, by up to roughly 1% in the upper limit (checked on R's documented tea-tasting example: exact upper limit 626.2 against R's printed 621.9). The point estimate agrees."),
        ("Dunn test sign", "z is (mean rank of group 2 − mean rank of group 1)/σ with tie correction; verify sign convention against rstatix if comparing row by row."),
        ("Sequential trimming", "The R code's IQR trimming recomputes the second fence after the first trim. This is reproduced, and a single-pass alternative is shown beside it."),
        ("Diagnostic plots", "R's 2x2 diagnostic figure uses Cook's distance as its fourth panel; the dashboard shows that panel and also residuals-versus-leverage."),
        ("R not run here", "R was not available in the build environment, so the Python results were checked for internal consistency and against the formulas, not by running the Rmd. Knit the Rmd and compare its tables with the CSV downloads to confirm."),
    ]
    show_table(pd.DataFrame(diffs, columns=["Item", "Difference"]), key="cl_diffs")
