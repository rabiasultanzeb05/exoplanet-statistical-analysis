# A Statistical Investigation of Exoplanet Characteristics and Their Relationships with Host Stars

An interactive Streamlit dashboard that reproduces the full Advanced Statistics analysis in `data/reference_analysis.Rmd`
on the cleaned NASA Exoplanet Archive extract (`data/NASA_Exoplanets_Cleaned_Complete_Dataset.csv`, 6,473 rows × 22 columns).
Every number, table and chart is computed from the CSV when a page loads. Nothing is hard-coded, imputed or deleted.

## Run it

```bash
cd exoplanet_dashboard
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Opens at http://localhost:8501. Python 3.10+ (built and tested with Python 3.12, Streamlit 1.68, pandas 3.0, SciPy 1.18, statsmodels 0.15, scikit-learn 1.9, Plotly 7.2).
No paid services or external APIs are used. The page fonts load from Google Fonts when online and fall back to system fonts offline.

The first visit to the Logistic regression and Findings pages takes a few seconds (profile-likelihood intervals, 10-fold cross-validation). Results are cached afterwards.

## Pages

| # | Page | Content |
|---|------|---------|
| 1 | Project overview | KPIs, research questions, methods, headline findings generated from the data |
| 2 | Data exploration and quality | Searchable preview, variable table, missingness (bars, patterns, complete cases), duplicates, categorical distributions, data-quality observations |
| 3 | Descriptive statistics | 16-statistic summary, raw and log10 histograms, boxplots, frequency tables, IQR outlier screening |
| 4 | Inferential statistics | 16 correlations (Spearman, log Pearson, CIs, Holm), matrix and heatmap, mass-radius by method, Mann-Whitney, Kruskal-Wallis + Dunn, χ²/Fisher/Cramér's V, Levene, Shapiro-Wilk, and a write-up for every test (H0, H1, statistic, df, p, α, effect size, conclusion) |
| 5 | Regression models | Models 1, 1b (nested F-test), 2 (physics comparison) and 3 with HC3 errors and CIs |
| 6 | Regression diagnostics | Four R diagnostic plots plus leverage, Breusch-Pagan, Shapiro-Wilk, skew/kurtosis, GVIF, Cook's distance, RESET |
| 7 | Logistic regression | Crude/adjusted odds ratios (profile-likelihood CIs), forest plot, ROC, DeLong AUC CI, 10-fold CV AUC, deviance, LR test, McFadden R², VIF |
| 8 | Discovery trends | Annual/cumulative, by method, ground vs space, facility ranking |
| 9 | Discovery eras | 1992–2013, 2014–2019, 2020–2026: descriptives, Kruskal-Wallis, Holm, Dunn, Spearman with year |
| 10 | Sensitivity and robustness | Controversial records and extreme observations (density threshold adjustable) |
| 11 | Findings and conclusion | Per-research-question findings, overall conclusion, limitations, R-to-Python map |

## Filters and sample sizes

The sidebar filters (year range, method, location) drive pages 1–3 and 8. By default, pages 4–7 and 9–10 analyse **all** records so their results match the R analysis.
Switch on *Apply filters to inferential… pages* to run them on the filtered records. A banner at the top of every page states how many records are used and whether filters are active.
*Reset filters* restores the defaults. Tables have CSV download buttons, and the Findings page downloads the whole findings table.
If filters leave too little data (for example one discovery era), pages say so instead of failing.

## Structure

```
app.py                      navigation, sidebar filters, error safety net
views/                      one module per page (named views/ so Streamlit does not auto-create a second menu)
utils/data_loader.py        loading + R-equivalent preparation (recodes, method grouping, logs, eras)
utils/statistics.py         descriptives, correlation, MW/KW/Dunn, chi-square/Fisher, trends
utils/models.py            OLS models + diagnostics, logistic model, sensitivity analyses
utils/interpretation.py     hypothesis catalogue and plain-language conclusions
utils/findings.py           research-question findings generated from results
utils/cached.py             st.cache_data wrappers
utils/visualizations.py     Plotly charts; utils/styling.py theme, CSS, tables
utils/mapping.py            R table/figure -> Python function -> page
tests_harness.py, tests_sweep.py   headless page tests
```

## Testing

```bash
python tests_harness.py          # renders every page, reports exceptions
python tests_sweep.py            # every radio/select option, default / filtered / tiny-sample filters
```

## What could not be reproduced exactly

R was not available when this was built, so results were validated against independent Python implementations and known R reference values, not by knitting the Rmd. Knit the Rmd and compare with the CSV downloads to confirm.

1. **Random numbers.** R's `set.seed(2026)` streams cannot be reproduced. This affects the Shapiro-Wilk subsample, the cross-validation fold assignment (so the CV AUC is close to, not identical with, R's) and Monte-Carlo p-values for χ²/Fisher on larger tables. The methods are identical.
2. **Effect-size label.** R's `epsilon2_H` column comes from `rstatix::kruskal_effsize`, which computes η²[H] = (H − k + 1)/(N − k). The dashboard uses that formula and the accurate name.
3. **Rank-biserial confidence interval.** Reimplemented from the documented Fisher-z approach (SE = √(2(n₁+n₂+1)/(3n₁n₂))); not checked against R's `effectsize`. The point estimate matches pingouin exactly.
4. **Profile-likelihood intervals** (logistic model) use root-finding on the deviance (verified: deviance at each limit equals the χ² cut-off); R interpolates a profile, so limits agree closely but not necessarily to every digit.
5. **Fisher 2×2 odds-ratio interval.** Exact roots; R's `uniroot` tolerance can shift the printed upper limit by up to ~1%.
6. **Dunn sign convention.** z = (mean rank of group 2 − group 1)/σ with tie correction. p-values and Holm adjustment match `scikit-posthocs` exactly.
7. **Sequential IQR trimming.** The R code evaluates the second `fence()` on already-trimmed data. This is reproduced, and a single-pass alternative is shown beside it, because the conclusion about raw-scale Pearson correlations depends on which rule is used.
8. **Diagnostic figure.** R's 2×2 figure uses Cook's distance as the fourth panel; the dashboard shows that and residuals-versus-leverage.

## Observations about the R analysis

- Planet density is computed from mass and radius, so density–radius is physically linked like the four pairs the R file marks with `*`; the dashboard flags it too.
- `sy_pnum`/`sy_snum` repeat across rows of a system, so tests treating rows as independent give optimistic p-values (stated on the relevant pages).
- The logistic model has 54 events (4 of the 58 controversial records lack a predictor), about 10.8 events per parameter.

## Validation checklist

Checked in the build environment (see `tests_*.py` and the validation notes above):

- [x] All 11 pages render with default, filtered and very small samples (0 app exceptions across 313 radio/select states plus all default views; also passes on pandas 2.2.3)
- [x] Dunn–Holm p-values equal `scikit-posthocs`; Kruskal-Wallis H equals pingouin/scipy; Mann-Whitney p and rank-biserial equal pingouin
- [x] HC3 standard errors equal statsmodels `cov_type="HC3"`; GVIF equals classical VIF for numeric models
- [x] Logistic coefficients equal scikit-learn; AUC equals scikit-learn; profile-CI limits satisfy the likelihood-ratio criterion
- [x] Exact 3×2 Fisher p equals a 400,000-draw Monte-Carlo estimate; Holm adjustment equals R's documented example; Fisher conditional-MLE odds ratio equals R's documented value
- [x] Every R table (T01–T26) and figure (Fig 1–20) is mapped on the *Findings and conclusions* page (and `utils/mapping.py`)
- [x] No fabricated data, hard-coded results or silent deletion/imputation
