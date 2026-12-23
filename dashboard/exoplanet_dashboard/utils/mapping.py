"""Map of every analysis in the R Markdown file to its Python implementation and dashboard page."""
import pandas as pd

R = "Reproduced"
D = "Reproduced; documented difference"
MAP = [
    ("import / prep (recode 'ground', method_grp, logs, eras)", "data_loader.prepare", "All pages", R, "fct_lump_min(min = 90) re-implemented; log10 of non-positive values becomes NaN (R gives -Inf/NaN, never used)"),
    ("T01 Dataset overview and missing values", "views.data_quality, data_loader.VAR_INFO", "2 Data exploration", R, ""),
    ("T02 Missingness patterns", "views.data_quality (patterns tab)", "2 Data exploration", R, ""),
    ("T03 Complete-case counts", "views.data_quality", "2 Data exploration", R, "Adds Model 3 and logistic sample sizes"),
    ("T04 Descriptive statistics", "statistics.describe", "3A Numerical summary", R, "Moment-based skewness / kurtosis as in the R helpers"),
    ("T05 Skewness after log10", "statistics.log_skew_table", "3A", R, ""),
    ("T06 Frequency tables (a-g)", "statistics.frequency", "3D Categorical frequencies", R, ""),
    ("Fig 1 histograms (raw and log10)", "views.descriptive_statistics", "3B Distributions", R, "Any variable can be selected"),
    ("Fig 2 / 5 boxplots", "visualizations.boxplot", "3C Boxplots", R, ""),
    ("Fig 3-4 bar charts (method, locale)", "visualizations.bar_counts", "3D, 2", R, ""),
    ("T20 IQR outliers; T21 extreme records", "statistics.outlier_table / extreme_records", "3E Outlier screening", R, ""),
    ("T07 Spearman + Pearson (log) correlations, Fisher-z CIs, Holm", "statistics.correlation_table", "4A Correlation", R, "Same 16 pairs"),
    ("T07b Mass-radius by method", "statistics.mass_radius_by_method", "4B", R, ""),
    ("T08 Spearman matrix, Fig 6 heatmap", "statistics.spearman_matrix", "4A", R, "p-values by the t approximation, as Hmisc::rcorr"),
    ("Fig 7 scatterplots", "visualizations.scatter_fit", "4A", R, "Interactive; any of the 16 pairs"),
    ("T09 Shapiro-Wilk on subsample", "statistics.normality_checks", "4E Assumption checks", D, "Random subsample differs from R's set.seed(2026)"),
    ("T10 Levene", "statistics.levene_table", "4E", R, "Median-centred, as car::leveneTest"),
    ("T11 chi-square / Monte-Carlo / Fisher / Cramér's V; 2x2 Fisher", "statistics.association_tests, fisher_2x2_rv_transit", "4D Categorical association", D, "Simulated p-values use Python's generator (same method, B = 20,000); exact 2x3/3x2 Fisher by enumeration; 2x2 odds-ratio CI is the exact root (R uses a loose uniroot tolerance)"),
    ("T12 Mann-Whitney (flag; ground vs space)", "statistics.mw_family", "4C Group comparisons", D, "Rank-biserial CI reimplemented (effectsize not available in Python)"),
    ("T13 Kruskal-Wallis, effect size, Dunn", "statistics.kruskal_family, dunn_test", "4C", D, "R label epsilon2_H is rstatix's eta2[H]; named accurately here"),
    ("Fig 8-9 boxplots by method / flag", "visualizations.boxplot", "4C", R, ""),
    ("T14 System multiplicity (KW, MW, Spearman); Fig 10", "statistics.system_kruskal, mw_family", "4C", R, ""),
    ("Hypothesis / effect-size write-ups", "interpretation.py", "4F Test interpretation", "Added", "Not in R; generated from the computed results"),
    ("T15 Model 1 and 1b, HC3, nested F", "models.model_1, coef_table, nested_f", "5 Regression models", R, "HC3 via statsmodels with t reference (as coeftest)"),
    ("T16 Model 2 and theory comparison", "models.model_2", "5", R, ""),
    ("T17 Model 3", "models.model_3", "5", R, "Unused factor levels dropped as in lm"),
    ("Fig 14 coefficient plot", "visualizations.forest", "5 Coefficient overview", R, ""),
    ("T18 / T18b regression diagnostics, GVIF; Fig 11-13", "models.reg_diag, gvif, diag_frame", "6 Regression diagnostics", D, "Shapiro subsample RNG; R's figures show Cook's distance as 4th panel, dashboard also adds residuals-vs-leverage"),
    ("T19 / T19b logistic odds ratios, performance", "models.logistic_analysis", "7 Logistic regression", D, "Profile-likelihood CIs by root finding; DeLong CI; CV folds from Python RNG so CV AUC is close to, not identical with, R"),
    ("Fig 15-16 forest and ROC", "visualizations.forest, roc_figure", "7", R, ""),
    ("Fig 17 annual and cumulative; peak year", "statistics.annual_table", "8 Discovery trends", R, ""),
    ("Fig 18-19, T22 trend by method, locale, facilities", "views.discovery_trends", "8", R, ""),
    ("T23 Era descriptives, KW, Spearman, Dunn (radius); Fig 20", "statistics.era_kruskal, dunn_test", "9 Discovery eras", R, "Dunn extended to every era variable"),
    ("T24a-d Sensitivity to controversial records", "models.sens_controversial", "10A", R, ""),
    ("T25 / T25b Extremes: density > 22.6, IQR trimming", "models.sens_extremes", "10B", D, "R's trimming is sequential; single-pass variant added alongside"),
    ("T26 Key findings", "findings.rq_table", "1 Overview, 11 Findings", D, "Findings text is generated from values with conditional wording rather than copied"),
]
MAP_DF = pd.DataFrame(MAP, columns=["R analysis", "Python implementation", "Dashboard page", "Status", "Note"])
