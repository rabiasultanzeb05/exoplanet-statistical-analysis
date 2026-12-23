"""Builds the hypothesis-test catalogue (page 4E): H0/H1, statistic, p, effect size, conclusion, plain language."""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.data_loader import LABEL
from utils.statistics import ALPHA, strength, fmt_p, COR_PAIRS


def rb_label(r: float) -> str:
    a = abs(r)
    return "negligible" if a < .1 else "small" if a < .3 else "medium" if a < .5 else "large"


def decision(p: float, alpha: float = ALPHA) -> str:
    if pd.isna(p):
        return "Not computed"
    return "Reject H0" if p < alpha else "Fail to reject H0"


def _lab(v: str) -> str:
    return LABEL.get(v, v).lower()


def _rq_for_pair(x: str, y: str) -> str:
    return "RQ3" if any(v.startswith("st_") or v == "sy_dist" for v in (x, y)) else "RQ2"


def correlation_rows(cor: pd.DataFrame, kind: str = "spearman") -> list[dict]:
    rows = []
    for r in cor.itertuples():
        if kind == "spearman":
            rho, n, p, padj = r.spearman_rho, r.N, r.spearman_p, r.spearman_p_holm
            lo, hi = r.rho_CI_low, r.rho_CI_high; name = "Spearman rank correlation"; sym = "ρ"; scale = "ranks (monotonic association)"
        else:
            rho, n, p, padj = r.pearson_r_log, r.N_pearson, r.pearson_p, r.pearson_p_holm
            lo, hi = r.r_CI_low, r.r_CI_high; name = "Pearson correlation (log10 scale where used in R)"; sym = "r"; scale = "log10 values"
        if pd.isna(rho):
            continue
        t = rho * np.sqrt((n - 2) / (1 - rho ** 2)) if abs(rho) < 1 else np.nan
        sig = padj < ALPHA
        d_ = "positive" if rho > 0 else "negative"
        txt = (f"{strength(rho).capitalize()} {d_} association on {scale} ({sym} = {rho:.3f}, 95% CI {lo:.3f} to {hi:.3f}, N = {n:,}). "
               + ("The association is statistically distinguishable from zero after Holm adjustment. " if sig else "There is no reliable evidence of an association after Holm adjustment. ")
               + ("With samples this large, very small coefficients can reach significance, so judge practical importance by the size of the coefficient. " if sig and abs(rho) < .3 else "")
               + ("This pair is linked by definition or by a physical formula, so a strong relationship is expected rather than a new discovery. " if r.linked else "")
               + "Correlation does not imply causation.")
        rows.append(dict(family=f"Correlation ({kind})", rq=_rq_for_pair(r.x, r.y), comparison=r.pair.rstrip("*"),
                         question=f"Is {_lab(r.x)} monotonically associated with {_lab(r.y)}?" if kind == "spearman" else f"Is there a linear association between {_lab(r.x)} and {_lab(r.y)} (log10 scale where applicable)?",
                         H0=f"{sym} = 0: no {'monotonic' if kind == 'spearman' else 'linear'} association between {_lab(r.x)} and {_lab(r.y)}.",
                         H1=f"{sym} ≠ 0.", test=name, statistic=f"t = {t:.2f}", df=f"{n - 2}", p=p, p_adj=padj, adj="Holm (16 pairs)",
                         effect=f"{sym} = {rho:.3f} ({strength(rho)})", n=int(n), interpretation=txt))
    return rows


def mw_rows(t: pd.DataFrame, rq: str, adj_note: str) -> list[dict]:
    rows = []
    for r in t.itertuples():
        hi_g = r.group2 if r.median2 > r.median1 else r.group1
        txt = (f"{r.group1} (n = {r.n1:,}, median {r.median1:.3g}) versus {r.group2} (n = {r.n2:,}, median {r.median2:.3g}). "
               + (f"Distributions differ after Holm adjustment; {hi_g} tends to have the higher values. " if r.p_holm < ALPHA else "No reliable evidence that the distributions differ after Holm adjustment. ")
               + f"Rank-biserial r = {r.rank_biserial:.2f} ({rb_label(r.rank_biserial)} effect; positive = {r.group1} larger). Statistical significance is not the same as practical importance.")
        rows.append(dict(family="Mann-Whitney U", rq=rq, comparison=f"{r.comparison}: {_lab(r.variable)}",
                         question=f"Do {_lab(r.variable)} values differ between {r.group1} and {r.group2} records?",
                         H0="The two groups have the same distribution (no stochastic dominance).", H1="The distributions differ (two-sided).",
                         test="Mann-Whitney U (normal approximation, continuity corrected)", statistic=f"U = {r.U:,.0f}", df="NA", p=r.p, p_adj=r.p_holm, adj=adj_note,
                         effect=f"rank-biserial = {r.rank_biserial:.2f} ({rb_label(r.rank_biserial)})", n=int(r.n1 + r.n2), interpretation=txt))
    return rows


def kw_rows(t: pd.DataFrame, rq: str, grouping: str, adj_note: str) -> list[dict]:
    rows = []
    for r in t.itertuples():
        txt = (f"{'At least one group differs in distribution' if r.p_holm < ALPHA else 'No reliable evidence that the groups differ'} "
               f"(H = {r.H:,.1f}, df = {r.df}, N = {r.N:,}). Effect size η²[H] = {r.eta2_H:.3f} ({r.magnitude}). "
               "A significant Kruskal-Wallis test does not say which groups differ; see the Dunn post-hoc comparisons.")
        rows.append(dict(family="Kruskal-Wallis", rq=rq, comparison=f"{_lab(r.variable)} by {grouping}",
                         question=f"Does {_lab(r.variable)} differ across {grouping} groups?",
                         H0="All groups come from the same distribution.", H1="At least one group differs (stochastically).",
                         test="Kruskal-Wallis rank-sum test", statistic=f"H = {r.H:,.2f}", df=str(r.df), p=r.p, p_adj=r.p_holm, adj=adj_note,
                         effect=f"η²[H] = {r.eta2_H:.3f} ({r.magnitude})", n=int(r.N), interpretation=txt))
    return rows


def assoc_rows(res: pd.DataFrame) -> list[dict]:
    rows = []
    for r in res.itertuples():
        a, b = r.test.split(" x ")
        use_f = r.cells_expected_lt5 > 0 and pd.notna(r.p_fisher)
        txt = (f"{'The two variables are associated' if r.p_holm_primary < ALPHA else 'No reliable evidence of association'} (N = {r.N:,}, table {r.table_dim}). "
               f"Cramér's V = {r.cramers_V:.3f} ({r.V_magnitude}). "
               + (f"{r.cells_expected_lt5} cell(s) ({r.pct_cells_lt5}%) have expected counts below 5, so the {r.fisher_method} Fisher p-value is the primary result. " if use_f else "Expected counts are adequate, so the chi-square p-value is primary. ")
               + "A large N makes small departures from independence significant, so read V alongside p.")
        rows.append(dict(family="Chi-square / Fisher", rq="RQ4", comparison=r.test, question=f"Are {a} and {b} independent?",
                         H0=f"{a} and {b} are independent.", H1=f"{a} and {b} are associated.",
                         test="Pearson chi-square with Fisher exact / Monte-Carlo Fisher check", statistic=f"χ² = {r.chi_sq:,.2f}", df=str(r.df),
                         p=(r.p_fisher if use_f else r.p_asymptotic), p_adj=r.p_holm_primary, adj="Holm (3 tests)", effect=f"V = {r.cramers_V:.3f} ({r.V_magnitude})",
                         n=int(r.N), interpretation=txt))
    return rows


def assumption_rows(lev: pd.DataFrame, norm: pd.DataFrame) -> list[dict]:
    rows = []
    for r in lev.itertuples():
        rows.append(dict(family="Levene (Brown-Forsythe)", rq="RQ4", comparison=f"Variance of {r.variable} across method groups", question=f"Is the spread of {_lab(r.variable)} equal across discovery-method groups?",
                         H0="Group variances are equal.", H1="At least one group variance differs.", test="Levene test (median-centred)", statistic=f"F = {r.F:.2f}", df=f"{r.df1}, {r.df2}",
                         p=r.p, p_adj=np.nan, adj="none", effect="NA", n=int(r.df2 + r.df1 + 1),
                         interpretation=("Unequal spread across groups, which supports using rank-based tests rather than ANOVA. " if r.p < ALPHA else "No reliable evidence of unequal spread.")))
    for r in norm.itertuples():
        rows.append(dict(family="Shapiro-Wilk", rq="RQ1", comparison=f"Normality of {r.variable}", question=f"Is {r.variable} approximately normal?",
                         H0="The values come from a normal distribution.", H1="The values do not come from a normal distribution.", test="Shapiro-Wilk (random subsample ≤ 5,000)",
                         statistic=f"W = {r.shapiro_W:.4f}", df="NA", p=r.shapiro_p, p_adj=np.nan, adj="none", effect=f"skewness = {r.skewness:.2f}", n=int(r.N),
                         interpretation=("Departure from normality is detected" if r.shapiro_p < ALPHA else "No departure from normality detected") + f" (W = {r.shapiro_W:.3f}). Shapiro-Wilk is very sensitive at large N, so also inspect skewness and plots."))
    return rows


def fisher_row(f: dict) -> dict:
    sig = f["p"] < ALPHA
    if sig:
        txt = (f"With Transit as the reference, the odds of a controversial flag are about {f['odds_ratio']:.1f} times as high for Radial Velocity records "
               f"(95% CI {f['ci_low']:.1f} to {f['ci_high']:.1f}). ")
    else:
        txt = "No reliable evidence that the odds of a controversial flag differ between the two methods. "
    txt += "This describes how records are flagged, not why."
    return dict(family="Fisher exact (2x2)", rq="RQ4", comparison="Radial Velocity vs Transit: controversy flag",
                question="Are Radial Velocity records more often flagged controversial than Transit records?",
                H0="Odds ratio = 1.", H1="Odds ratio ≠ 1.", test="Fisher exact test (conditional MLE odds ratio)",
                statistic=f"OR = {f['odds_ratio']:.2f}", df="NA", p=f["p"], p_adj=np.nan, adj="none",
                effect=f"OR = {f['odds_ratio']:.2f} (95% CI {f['ci_low']:.2f} to {f['ci_high']:.2f})",
                n=int(f["table"].values.sum()), interpretation=txt)


def to_frame(rows: list[dict]) -> pd.DataFrame:
    t = pd.DataFrame(rows)
    if len(t):
        t["decision"] = [decision(p if pd.isna(pa) else pa) for p, pa in zip(t.p, t.p_adj)]
        t["alpha"] = ALPHA
    return t
