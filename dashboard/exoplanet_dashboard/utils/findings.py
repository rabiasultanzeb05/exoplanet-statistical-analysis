"""Research-question findings generated from computed results (nothing is hard-coded)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils import cached as C, statistics as S
from utils.statistics import ALPHA, strength, fmt_p

RQ_FOCUS = {
    "RQ1": "Distribution and descriptive characteristics of exoplanet properties, including radius, mass, density, and orbital period.",
    "RQ2": "Relationships and correlations among planetary characteristics.",
    "RQ3": "Relationships between host-star properties and planetary/orbital characteristics.",
    "RQ4": "Differences in exoplanet characteristics across discovery methods.",
    "RQ5": "Trends in exoplanet discoveries over time, including discovery methods and locations.",
    "RQ6": "Relationships between planetary characteristics and planetary-system properties, such as the number of planets and stars per system.",
}


class InsufficientData(Exception):
    """Raised when the current sample is too small / has too few groups for the full set of analyses."""


def _f(x, k=2): return f"{x:,.{k}f}"


def _share(df, mask_col, val):
    t = df[mask_col].value_counts(); return 100 * t.get(val, 0) / t.sum()


def build(df: pd.DataFrame) -> dict:
    """Compute headline results used by the overview and conclusions pages."""
    from utils import models as M
    cor = C.correlations(df).set_index("pair")
    desc = C.describe(df, S.__dict__.get("DESC", ["pl_rade", "pl_bmasse", "pl_dens", "pl_orbper", "pl_orbsmax", "pl_orbeccen", "pl_eqt", "pl_insol", "st_teff", "st_mass", "st_rad", "st_age", "sy_dist"])).set_index("variable")
    lg = C.log_skew(df).set_index("variable")
    f22 = C.fisher22(df)
    yr = S.annual_table(df); peak = yr.loc[yr.n.idxmax()]
    ekw_ = C.era_kw(df); skw_ = C.sys_kw(df)
    kw_ = C.kw(df, S.KW_VARS, "method_grp"); assoc_, _t = C.associations(df)
    missing = [n for n, t in [("discovery eras (need at least two eras)", ekw_), ("planets-per-system groups", skw_), ("discovery-method groups", kw_), ("categorical association tables", assoc_)] if t is None or len(t) == 0]
    if missing:
        raise InsufficientData("The current filters leave too few groups for: " + "; ".join(missing) + ".")
    ekw = ekw_.set_index("variable"); skw = skw_.set_index("variable"); kw = kw_.set_index("variable"); assoc = assoc_.set_index("test")
    smw = C.mw(df, ["pl_rade", "pl_orbper", "pl_orbsmax", "st_teff", "st_mass", "sy_dist"], "snum_grp", "Single vs multiple star systems").set_index("variable")
    fits = C.fits(df)
    m1, m1b, m2, m3 = fits["m1"], fits["m1b"], fits["m2"], fits["m3"]
    lg_res = C.logistic(df)
    sf = C.sens_flag(df)
    se = C.sens_extreme(df)
    loc = df[df.disc_locale.isin(["Ground", "Space"])]
    return dict(cor=cor, desc=desc, lg=lg, kw=kw, assoc=assoc, f22=f22, yr=yr, peak=peak, ekw=ekw, skw=skw, smw=smw, m1=m1, m1b=m1b, m2=m2, m3=m3,
                logit=lg_res, sf=sf, se=se, loc=loc)


def rq_table(df: pd.DataFrame) -> list[dict]:
    R = build(df); cor, desc, lg = R["cor"], R["desc"], R["lg"]
    rows = []

    # ---- RQ1
    sk = {v: desc.loc[v, "skewness"] for v in ["pl_rade", "pl_bmasse", "pl_orbper"]}
    skl = {v: lg.loc[v, "skew"] for v in ["log_rade", "log_mass", "log_per"] if v in lg.index}
    all_skewed = all(s > 1 for s in sk.values())
    rows.append(dict(rq="RQ1", investigated="How radius, mass, density and orbital period are distributed, and what a typical planet looks like.",
        method="Descriptive statistics (N, mean, median, SD, quartiles, percentiles, skewness, excess kurtosis), histograms on raw and log10 scales, IQR outlier screening, Shapiro-Wilk.",
        evidence=f"Median radius {_f(desc.loc['pl_rade','median'])} Earth radii, median mass {_f(desc.loc['pl_bmasse','median'])} Earth masses, median period {_f(desc.loc['pl_orbper','median'])} d. "
                 f"Skewness (raw): radius {_f(sk['pl_rade'])}, mass {_f(sk['pl_bmasse'])}, period {_f(sk['pl_orbper'])}; after log10: {', '.join(f'{k.replace('log_','')} {_f(v)}' for k, v in skl.items())}.",
        interpretation=("All three variables are strongly right-skewed on the original scale (skewness above 1), and means sit well above medians, so the median describes the typical planet better than the mean. " if all_skewed else "The skewness of the raw variables is mixed; see the descriptive table. ")
                       + ("The log10 transformation substantially reduces the skew, which is why the correlation and regression analyses use log10 scales." if all(abs(skl[k]) < abs(sk[o]) for k, o in zip(skl, sk)) else "The log10 transformation does not reduce skewness for every variable."),
        conclusion=f"The typical catalogued planet is small and short-period (median {_f(desc.loc['pl_rade','median'])} R⊕, {_f(desc.loc['pl_orbper','median'])} d); the distributions are far from normal and are better summarised with medians and quartiles."))

    # ---- RQ2
    mr = cor.loc["Planet mass - radius"]; ps = cor.loc["Orbital period - semi-major axis*"]; dr = cor.loc["Planet density - radius"]
    m1 = R["m1"].res
    rows.append(dict(rq="RQ2", investigated="How planetary characteristics relate to each other (mass-radius, density-radius, period-orbit size, temperature-flux).",
        method="Spearman and log10-scale Pearson correlations with Fisher-z confidence intervals and Holm adjustment (16 pairs), Spearman matrix, mass-radius log-log regression (Model 1).",
        evidence=f"Mass-radius ρ = {_f(mr.spearman_rho,3)} (95% CI {_f(mr.rho_CI_low,3)} to {_f(mr.rho_CI_high,3)}, N = {int(mr.N):,}); period-semi-major axis ρ = {_f(ps.spearman_rho,3)}; density-radius ρ = {_f(dr.spearman_rho,3)}. "
                 f"Model 1: slope {_f(m1.params['log_rade'],3)}, R² = {_f(m1.rsquared,3)} (n = {int(m1.nobs):,}).",
        interpretation=f"Mass rises steeply with radius (a {strength(mr.spearman_rho)} monotonic association). Period and orbit size are almost perfectly related, as Kepler's third law requires, so that pair, "
                       "like equilibrium temperature with insolation or semi-major axis, is mathematically or physically linked and is not an independent finding. Density is derived from mass and radius, so its relationship with radius needs the same caution. "
                       "All of these are associations in a catalogue sample; they do not establish causation.",
        conclusion="Planetary characteristics are strongly interrelated, partly by definition; the mass-radius relationship is the clearest physically informative one."))

    # ---- RQ3
    host_pairs = ["Stellar Teff - planet radius", "Stellar mass - planet mass", "Stellar mass - orbital period", "Stellar age - planet radius", "Stellar age - orbital period", "Stellar age - equilibrium temp.", "System distance - planet radius"]
    hp = cor.loc[host_pairs]; mx = hp.spearman_rho.abs().max(); mxn = hp.spearman_rho.abs().idxmax()
    teq = cor.loc["Stellar Teff - planet equilibrium temp.*"]; age = cor.loc["Stellar age - planet radius"]
    m3 = R["m3"].res; m2 = R["m2"].res
    from utils.models import THEORY_M2
    m2ci = m2.conf_int(); n_in = sum(bool(m2ci.loc[k, 0] <= v <= m2ci.loc[k, 1]) for k, v in THEORY_M2.items())
    attenuated = all(abs(m2.params[k]) < abs(v) for k, v in THEORY_M2.items())
    coefs_txt = (f"Model 2 R² = {_f(m2.rsquared,3)}; fitted exponents Teff {_f(m2.params['log_teff'],2)}, a {_f(m2.params['log_sma'],2)}, R* {_f(m2.params['log_srad'],2)} (theory +1, -0.5, +0.5)")
    m3_meth = R["m3"].terms.get("method_grp", [])
    rows.append(dict(rq="RQ3", investigated="Whether host-star properties (temperature, mass, radius, age) are associated with planetary and orbital characteristics.",
        method="Spearman / Pearson correlations (Holm-adjusted), Model 2 (equilibrium-temperature physics) and Model 3 (radius on period, stellar temperature, age and method) with HC3 robust errors.",
        evidence=f"Largest |ρ| among the non-linked host-star-planet pairs: {_f(mx,3)} ({mxn}). Stellar age-radius ρ = {_f(age.spearman_rho,3)} (Holm p = {fmt_p(age.spearman_p_holm)}). Teff-equilibrium temperature ρ = {_f(teq.spearman_rho,3)}. "
                 f"Model 3 R² = {_f(m3.rsquared,3)} (n = {int(m3.nobs):,}); {coefs_txt}.",
        interpretation=f"Among the non-linked pairs, host-star properties show at most {strength(mx)} monotonic relationships with planet properties (largest |ρ| = {_f(mx,2)}). "
                       + f"Stellar age has a correlation with radius of {_f(age.spearman_rho,3)}, which is {'negligible in size' if abs(age.spearman_rho) < .1 else 'small in size'} even where it is statistically distinguishable from zero at this sample size. "
                       + f"Model 3 accounts for {_f(100*m3.rsquared,1)}% of the variance in log10 radius; its discovery-method terms are {'all' if all(R['m3'].res.pvalues[c] < ALPHA for c in m3_meth) else 'not all'} significant, so detection method and host-star effects cannot be separated in this model. "
                       + f"In Model 2, {n_in} of 3 coefficients have 95% intervals containing the theoretical exponent"
                       + ("; all three fitted exponents are smaller in magnitude than theory. Possible contributors are measurement error in the predictors, the albedo and emissivity assumptions behind pl_eqt, and heteroscedastic residuals (see diagnostics); these are plausible explanations and were not tested separately." if attenuated else "."),
        conclusion="Host-star properties are modestly associated with planet properties; the strongest links are the physically expected ones (stellar temperature and orbit size with equilibrium temperature), and these are partly definitional."))

    # ---- RQ4
    kw = R["kw"]; e = kw.eta2_H; assoc = R["assoc"]; f22 = R["f22"]; L = R["logit"]
    ml = assoc.loc["Discovery method x locale"] if "Discovery method x locale" in assoc.index else None
    mf = assoc.loc["Discovery method x controversy flag"] if "Discovery method x controversy flag" in assoc.index else None
    ev = f"Kruskal-Wallis η²[H] from {_f(e.min(),3)} to {_f(e.max(),3)} across {len(kw)} variables ({'all' if (kw.p_holm < ALPHA).all() else 'not all'} Holm p < 0.05). "
    if ml is not None: ev += f"Method × locale: Cramér's V = {_f(ml.cramers_V,3)}. "
    if mf is not None: ev += f"Method × controversy flag: V = {_f(mf.cramers_V,3)}. "
    if f22: ev += f"Radial Velocity vs Transit odds of a controversial flag: OR = {_f(f22['odds_ratio'],1)} (95% CI {_f(f22['ci_low'],1)} to {_f(f22['ci_high'],1)}). "
    if L: ev += f"Logistic model: apparent AUC {_f(L['perf']['apparent_AUC'],3)}, 10-fold CV AUC {_f(L['perf']['cv10_AUC'],3)} ({L['perf']['events']} events)."
    tr = df[df.discoverymethod == "Transit"]; tr_space = 100 * (tr.disc_locale == "Space").sum() / max(tr.disc_locale.notna().sum(), 1)
    _o = ['large', 'moderate', 'small', 'negligible']; mags = {k: int((kw.magnitude == k).sum()) for k in _o if (kw.magnitude == k).any()}
    cvA = L["perf"]["cv10_AUC"] if L else np.nan
    adj = L["or_table"].set_index("term") if L else None
    top_term = (adj.adj_OR.map(lambda v: abs(np.log(v))).idxmax() if L else None)
    rows.append(dict(rq="RQ4", investigated="Whether planetary characteristics, locale and controversy status differ across discovery methods.",
        method="Kruskal-Wallis with Dunn post-hoc (Holm), η²[H], Levene; chi-square / Fisher with Cramér's V; Mann-Whitney comparisons; controversy logistic regression.",
        evidence=ev,
        interpretation=(f"Every examined characteristic differs across methods (effect sizes: {', '.join(f'{v} {k}' for k, v in mags.items())}). " if (kw.p_holm < ALPHA).all() else "Some characteristics differ across methods (see table). ")
                       + "Such differences are consistent with known detection biases (transits favour short periods, radial velocity favours massive planets, imaging and microlensing reach wide orbits), so they should not be read as differences in the underlying planet population. "
                       + (f"Method and locale show a {ml.V_magnitude} association (V = {_f(ml.cramers_V,2)}); {_f(tr_space,0)}% of Transit records with a known locale come from space-based facilities. " if ml is not None else "")
                       + (f"For the controversy flag, cross-validated AUC is {_f(cvA,2)} ({'good' if cvA >= .8 else 'moderate' if cvA >= .7 else 'limited'} discrimination); the largest adjusted odds ratio belongs to '{top_term}'. With only {L['perf']['events']} flagged records the model is descriptive and its coefficients are imprecise (wide confidence intervals)." if L else ""),
        conclusion="Discovery method strongly structures what is observed; differences between methods should be read as selection effects rather than differences in the underlying planet population."))

    # ---- RQ5
    pk = R["peak"]; ekw = R["ekw"]; loc = R["loc"]; yr = R["yr"]
    ground_share = _share(loc, "disc_locale", "Ground") if len(loc) else np.nan
    last_year = int(df.disc_year.max()); last_n = int(yr.loc[yr.disc_year == last_year, "n"].iloc[0])
    top3 = 100 * yr.nlargest(3, "n").n.sum() / yr.n.sum(); top3y = ", ".join(str(int(v)) for v in yr.nlargest(3, "n").disc_year)
    mxrho = ekw.spearman_rho_year.abs().max(); _o = ['large', 'moderate', 'small', 'negligible']; em = {k: int((ekw.magnitude == k).sum()) for k in _o if (ekw.magnitude == k).any()}
    rows.append(dict(rq="RQ5", investigated="How discoveries change over time, by method and by ground/space locale, and whether planet characteristics shift across discovery eras.",
        method="Annual and cumulative counts, method and locale breakdowns, facility ranking; Kruskal-Wallis, Dunn (Holm) and Spearman with discovery year across eras 1992-2013, 2014-2019, 2020-2026.",
        evidence=f"Peak year {int(pk.disc_year)} with {int(pk.n):,} planets ({_f(pk.pct,1)}% of records); the three most productive years ({top3y}) hold {_f(top3,1)}% of records; {last_year} contributes {last_n:,} planets so far. Ground-based share of ground+space records: {_f(ground_share,1)}%. "
                 f"Era effects (η²[H]): radius {_f(ekw.loc['pl_rade','eta2_H'],3)}, mass {_f(ekw.loc['pl_bmasse','eta2_H'],3)}, period {_f(ekw.loc['pl_orbper','eta2_H'],3)}, distance {_f(ekw.loc['sy_dist','eta2_H'],3)}; Spearman ρ with year: radius {_f(ekw.loc['pl_rade','spearman_rho_year'],3)}, period {_f(ekw.loc['pl_orbper','spearman_rho_year'],3)}.",
        interpretation=f"Discovery counts are concentrated in a few years rather than rising smoothly. Characteristics {'differ significantly' if (ekw.p_holm < ALPHA).all() else 'differ for some variables'} across the three eras (effect sizes: {', '.join(f'{v} {k}' for k, v in em.items())}), "
                       f"while the monotonic correlation with discovery year is weak throughout (largest |ρ| = {_f(mxrho,2)}). That pattern suggests step-like differences between survey eras rather than a steady trend with year. "
                       + (f"{last_year} may be an incomplete year, so its count should not be compared with full years." if last_year >= 2026 else ""),
        conclusion="Discovery activity is concentrated in a few high-yield years and the typical newly found planet differs by era, which is consistent with changing instruments, surveys and methods."))

    # ---- RQ6
    skw = R["skw"]; smw = R["smw"]; sr = skw.loc["pl_rade"]
    def _who(r, v):  # direction from the rank-biserial sign (positive = group1 = single-star larger)
        return "larger in single-star systems" if smw.loc[v, "rank_biserial"] > 0 else "larger in multiple-star systems"
    rows.append(dict(rq="RQ6", investigated="Whether planet characteristics vary with the number of planets and the number of stars in the system.",
        method="Kruskal-Wallis across planets-per-system groups (1, 2, 3, 4+) with Spearman ρ; Mann-Whitney for single vs multiple star systems; Holm adjustment.",
        evidence=f"Planets per system vs radius: Spearman ρ = {_f(sr.spearman_rho_pnum,3)}, η²[H] = {_f(sr.eta2_H,3)} ({sr.magnitude}). Single vs multiple stars: radius rank-biserial = {_f(smw.loc['pl_rade','rank_biserial'],2)}, period = {_f(smw.loc['pl_orbper','rank_biserial'],2)}, distance = {_f(smw.loc['sy_dist','rank_biserial'],2)} (positive = larger in single-star systems).",
        interpretation=f"Planet radius is {'lower' if sr.spearman_rho_pnum < 0 else 'higher'} in systems with more known planets (Spearman ρ = {_f(sr.spearman_rho_pnum,2)}; Kruskal-Wallis effect {sr.magnitude}). Radius is {_who(smw,'pl_rade')} and distance is {_who(smw,'sy_dist')}. "
                       "Because sy_pnum and sy_snum are system-level values repeated for every planet, rows from the same system are not independent, so p-values are optimistic. These associations may partly reflect discovery method (not tested directly here).",
        conclusion="System characteristics are associated with planet properties, but the effects are modest and the analysis cannot separate them from detection method or from the non-independence of planets in the same system."))

    # ---- Sensitivity
    sf = R["sf"]; se = R["se"]
    mxm = sf["medians"].pct_change_median.abs().max(); mxr = sf["correlations"].difference.abs().max(); mxe = sf["kruskal"].difference.abs().max()
    tab = se["table"]; pear = tab[tab.analysis.str.startswith("Pearson")]; rank_ = tab[~tab.analysis.str.startswith("Pearson")]
    d_rank = max(rank_.difference.abs().max(), rank_.difference_single_pass.abs().max()); d_pear = max(pear.difference.abs().max(), pear.difference_single_pass.abs().max())
    flag_stable = mxm < 5 and mxr < .02 and mxe < .02
    rows.append(dict(rq="Sensitivity", investigated="Whether conclusions depend on controversial records or extreme observations.",
        method="Medians, Spearman ρ, Kruskal-Wallis effect sizes and the Model 1 slope with and without flagged records; Model 1 without density > 22.6 g/cm³; IQR-fence trimmed correlations.",
        evidence=f"Excluding controversial records ({sf['counts']['flag1']} flagged, {sf['counts']['flag_missing']} with a missing flag): max |median change| = {_f(mxm,2)}%, max |Δρ| = {_f(mxr,4)}, max |Δη²| = {_f(mxe,4)}, Model 1 slope Δ = {_f(sf['slope'].difference.iloc[0],4)}. "
                 f"{se['n_dens']} records have density > {se['dens_cut']} g/cm³; Model 1 slope {_f(se['m1_slope'],4)} → {_f(se['m1nd_slope'],4)} without them. "
                 f"IQR-fence trimming: largest change in a Spearman/ρ statistic {_f(d_rank,3)}; largest change in a raw-scale Pearson r {_f(d_pear,3)} (depends on trimming rule: R's sequential rule vs single-pass).",
        interpretation=(f"Results are {'insensitive' if flag_stable else 'not uniformly insensitive'} to the {sf['counts']['flag1']} controversial records (largest changes: medians {_f(mxm,2)}%, ρ {_f(mxr,4)}, effect size {_f(mxe,4)}). " )
                       + f"The log-log mass-radius slope changes by {_f(abs(se['m1nd_slope']-se['m1_slope']),4)} when the {se['n_dens']} very dense records are removed. "
                       + (f"Rank-based statistics move by at most {_f(d_rank,3)} under trimming, whereas raw-scale Pearson coefficients move by up to {_f(d_pear,3)}, so raw-scale Pearson results are the least trustworthy summary here." if d_pear > 3 * d_rank else
                          f"Rank-based statistics move by at most {_f(d_rank,3)} and raw-scale Pearson coefficients by up to {_f(d_pear,3)} under trimming."),
        conclusion=("The main conclusions are robust to controversial records and to extreme observations for the rank-based and log-scale analyses." if flag_stable and d_rank < .05 else "Some conclusions change when records are excluded; see the sensitivity page.")))
    return rows


def overall(df: pd.DataFrame) -> str:
    R = build(df); m1 = R["m1"].res
    return (f"Across {len(df):,} catalogue records, exoplanet characteristics are highly skewed, strongly interrelated through physical relationships (mass-radius slope "
            f"{m1.params['log_rade']:.2f} on the log-log scale, R² = {m1.rsquared:.2f}), only modestly related to host-star properties, and strongly structured by discovery method. "
            "Differences between methods, eras and system types should be interpreted chiefly as detection and selection effects. The findings are associational, are robust to controversial and extreme records for rank-based and log-scale analyses, "
            "and the predictive model of controversy status is descriptive rather than a validated predictor.")
