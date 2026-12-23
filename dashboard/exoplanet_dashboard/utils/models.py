"""Regression, logistic regression and sensitivity analyses (no Streamlit dependency)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats, optimize
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.nonparametric.smoothers_lowess import lowess

from utils.statistics import SEED, skew, kurt, levels_of, kruskal, holm


# ============================================================================ linear models
@dataclass
class Fit:
    label: str
    res: object
    data: pd.DataFrame
    y: str
    terms: dict = field(default_factory=dict)     # term name -> list of design-matrix columns
    ref: str | None = None
    cat: str | None = None


def fit_ols(df: pd.DataFrame, y: str, numeric: list[str], cat: str | None = None, ref: str | None = None,
            label: str = "") -> Fit:
    cols = [y] + numeric + ([cat] if cat else [])
    d = df[cols].dropna().copy()
    X = d[numeric].astype(float).copy(); terms = {v: [v] for v in numeric}
    if cat:
        lv = levels_of(d[cat])                      # unused levels dropped, as R's lm does
        ref = ref if ref in lv else lv[0]
        names = []
        for l in lv:
            if l != ref:
                nm = f"{cat}{l}"; X[nm] = (d[cat].astype(str) == l).astype(float); names.append(nm)
        terms[cat] = names
    Xc = sm.add_constant(X, has_constant="add")
    res = sm.OLS(d[y].astype(float), Xc).fit()
    return Fit(label, res, d, y, terms, ref, cat)


def coef_table(f: Fit) -> pd.DataFrame:
    r = f.res; ci = r.conf_int(); se_rob = np.sqrt(np.diag(r.cov_HC3)); b = r.params.to_numpy()
    t_rob = b / se_rob; p_rob = 2 * stats.t.sf(np.abs(t_rob), r.df_resid)
    t = pd.DataFrame(dict(term=r.params.index.str.replace("const", "(Intercept)"), estimate=b, std_error=r.bse.to_numpy(),
                          statistic=r.tvalues.to_numpy(), p_value=r.pvalues.to_numpy(), conf_low=ci[0].to_numpy(),
                          conf_high=ci[1].to_numpy(), robust_se=se_rob, robust_p=p_rob))
    return t


def model_stats(f: Fit) -> dict:
    r = f.res
    return dict(model=f.label, n=int(r.nobs), r2=r.rsquared, adj_r2=r.rsquared_adj, F=r.fvalue, F_df1=int(r.df_model),
                F_df2=int(r.df_resid), model_p=r.f_pvalue, sigma=float(np.sqrt(r.scale)), AIC=r.aic, BIC=r.bic)


def nested_f(f0: Fit, f1: Fit) -> pd.DataFrame:
    a = anova_lm(f0.res, f1.res)
    a.index = [f0.label, f1.label]
    return a.reset_index().rename(columns={"index": "model"})


def gvif(res, terms: dict) -> pd.DataFrame:
    """car::vif - GVIF and GVIF^(1/(2 Df)); computed from the coefficient covariance (as car does)."""
    cov = res.cov_params(); keep = [c for c in cov.index if c != "const"]
    cov = cov.loc[keep, keep]; sd = np.sqrt(np.diag(cov)); R = cov.to_numpy() / np.outer(sd, sd)
    idx = {c: i for i, c in enumerate(keep)}; rows = []
    if len(terms) < 2:
        return pd.DataFrame(columns=["term", "df", "GVIF", "adj_GVIF"])
    for t, cols in terms.items():
        ii = [idx[c] for c in cols if c in idx]
        if not ii:
            continue
        jj = [i for i in range(len(keep)) if i not in ii]
        g = np.linalg.det(R[np.ix_(ii, ii)]) * np.linalg.det(R[np.ix_(jj, jj)]) / np.linalg.det(R)
        rows.append(dict(term=t, df=len(ii), GVIF=g, adj_GVIF=g ** (1 / (2 * len(ii)))))
    return pd.DataFrame(rows)


def max_vif(res, terms: dict) -> float:
    g = gvif(res, terms)
    if g.empty:
        return np.nan                       # R's car::vif errors for single-predictor models -> NA
    return float((g["adj_GVIF"] ** 2).max()) if (g["df"] > 1).any() else float(g["GVIF"].max())


def reg_diag(f: Fit, seed: int = SEED) -> dict:
    r = f.res; e = r.resid.to_numpy(); n = len(e)
    rng = np.random.default_rng(seed); es = rng.choice(e, min(5000, n), replace=False)
    W, pW = stats.shapiro(es)
    bp = het_breuschpagan(e, r.model.exog)
    cd = r.get_influence().cooks_distance[0]
    rs = linear_reset(r, power=2, test_type="fitted", use_f=True)
    return dict(model=f.label, n=n, breusch_pagan_stat=bp[0], breusch_pagan_df=r.model.exog.shape[1] - 1, breusch_pagan_p=bp[1],
                shapiro_W_resid=W, shapiro_p=pW, resid_skew=skew(e), resid_kurt=kurt(e), max_vif=max_vif(r, f.terms),
                n_cooks_gt_4n=int((cd > 4 / n).sum()), max_cooks=float(cd.max()), RESET_F=float(rs.fvalue), RESET_p=float(rs.pvalue))


def diag_frame(f: Fit) -> pd.DataFrame:
    """Per-observation quantities for the four R diagnostic plots (+ leverage)."""
    r = f.res; infl = r.get_influence()
    d = f.data.copy()
    d["fitted"] = r.fittedvalues.to_numpy(); d["resid"] = r.resid.to_numpy()
    d["std_resid"] = infl.resid_studentized_internal; d["leverage"] = infl.hat_matrix_diag
    d["cooks"] = infl.cooks_distance[0]
    return d


def lowess_line(x, y, frac=2 / 3):
    z = lowess(y, x, frac=frac, return_sorted=True)
    return z[:, 0], z[:, 1]


# ---- the three models of the R file
def model_1(df):
    f1 = fit_ols(df, "log_mass", ["log_rade"], label="M1: log10 mass ~ log10 radius")
    f1b = fit_ols(df.dropna(subset=["log_mass", "log_rade"]), "log_mass", ["log_rade"], "method_grp", "Transit",
                  label="M1b: + discovery method (ref = Transit)")
    return f1, f1b


def model_2(df):
    d = df[(df.pl_eqt > 0) & (df.st_rad > 0)].copy()
    d["log_eqt"] = np.log10(d.pl_eqt); d["log_srad"] = np.log10(d.st_rad)
    return fit_ols(d, "log_eqt", ["log_teff", "log_sma", "log_srad"], label="M2: log10 Teq ~ log10 Teff + log10 a + log10 R*")


def model_3(df):
    return fit_ols(df, "log_rade", ["log_per", "teff_k", "st_age"], "method_grp", "Transit",
                   label="M3: log10 radius ~ log10 period + Teff(1000 K) + age + method")


THEORY_M2 = {"log_teff": 1.0, "log_sma": -0.5, "log_srad": 0.5}


# ============================================================================ logistic model
LOGIT_TERMS = {"log_per": "Orbital period (per 10-fold increase)", "teff_k": "Stellar Teff (per 1000 K)",
               "year_c": "Discovery year (per year)", "method3Radial Velocity": "Radial Velocity (vs Transit)",
               "method3Other methods": "Other methods (vs Transit)"}


def logit_data(d: pd.DataFrame) -> pd.DataFrame:
    dl = d.dropna(subset=["pl_controv_flag", "log_per", "teff_k", "year_c", "method3"]).copy()
    dl["y"] = dl["pl_controv_flag"].astype(int)
    return dl


def _design(dl: pd.DataFrame, vars_: list[str]) -> tuple[pd.DataFrame, dict]:
    X = pd.DataFrame(index=dl.index); terms = {}
    for v in vars_:
        if v == "method3":
            cols = []
            for l in levels_of(dl["method3"])[1:]:      # reference = first present level (Transit)
                nm = f"method3{l}"; X[nm] = (dl["method3"].astype(str) == l).astype(float); cols.append(nm)
            terms[v] = cols
        else:
            X[v] = dl[v].astype(float); terms[v] = [v]
    return sm.add_constant(X, has_constant="add"), terms


def _profile_bounds(y, X: np.ndarray, j: int, est: float, se: float, dev_full: float, level=.95):
    """Profile-likelihood CI (what broom::tidy(glm, conf.int=TRUE) returns via confint.glm)."""
    target = dev_full + stats.chi2.ppf(level, 1)
    Xr = np.delete(X, j, axis=1)

    def f(b):
        m = sm.GLM(y, Xr, family=sm.families.Binomial(), offset=b * X[:, j]).fit(maxiter=100)
        return m.deviance - target

    out = []
    for sign in (-1, 1):
        step = max(se, 1e-3); lo = est; hi = est + sign * step; k = 0
        try:
            while f(hi) < 0 and k < 25:
                lo = hi; step *= 2; hi = est + sign * step; k += 1
            out.append(optimize.brentq(f, *sorted((lo, hi)), xtol=1e-7) if f(hi) >= 0 else (-np.inf if sign < 0 else np.inf))
        except Exception:
            out.append(np.nan)
    return out[0], out[1]


def fit_logit(dl: pd.DataFrame, vars_: list[str], profile_ci: bool = True):
    X, terms = _design(dl, vars_)
    y = dl["y"].to_numpy(float)
    m = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100)
    rows = []
    for j, nm in enumerate(X.columns):
        if nm == "const":
            continue
        est, se = m.params[nm], m.bse[nm]
        lo, hi = _profile_bounds(y, X.to_numpy(float), j, est, se, m.deviance) if profile_ci else (est - 1.96 * se, est + 1.96 * se)
        rows.append(dict(term=nm, coef=est, std_error=se, z=m.tvalues[nm], p=m.pvalues[nm], coef_low=lo, coef_high=hi,
                         OR=np.exp(est), OR_low=np.exp(lo), OR_high=np.exp(hi)))
    return m, X, terms, pd.DataFrame(rows)


def delong_ci(y: np.ndarray, p: np.ndarray, level=.95):
    pos, neg = p[y == 1], p[y == 0]; m, n = len(pos), len(neg)
    tx, ty, tz = stats.rankdata(pos), stats.rankdata(neg), stats.rankdata(np.concatenate([pos, neg]))
    auc = tz[:m].sum() / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:m] - tx) / n; v10 = 1 - (tz[m:] - ty) / m
    se = np.sqrt(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
    z = stats.norm.ppf(.5 + level / 2)
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se), se


def cv_auc(dl: pd.DataFrame, vars_: list[str], k: int = 10, seed: int = SEED) -> dict:
    """Pooled out-of-fold AUC (as in the R loop) + per-fold AUCs."""
    rng = np.random.default_rng(seed); n = len(dl)
    fold = rng.permutation(np.resize(np.arange(k), n))
    X, _ = _design(dl, vars_); y = dl["y"].to_numpy(float); pred = np.zeros(n); fa = []
    for i in range(k):
        te = fold == i; tr = ~te
        m = sm.GLM(y[tr], X[tr], family=sm.families.Binomial()).fit(maxiter=100)
        pred[te] = m.predict(X[te])
        if len(np.unique(y[te])) == 2:
            fa.append(stats.mannwhitneyu(pred[te][y[te] == 1], pred[te][y[te] == 0]).statistic / (y[te].sum() * (1 - y[te]).sum()))
    from sklearn.metrics import roc_auc_score
    return dict(cv_auc=float(roc_auc_score(y, pred)), fold_auc=fa, pred=pred)


VARS_LOGIT = ["log_per", "teff_k", "year_c", "method3"]


def logistic_analysis(d: pd.DataFrame, n_repeats: int = 5) -> dict | None:
    from sklearn.metrics import roc_curve
    dl = logit_data(d)
    if dl["y"].sum() < 5 or (dl["y"] == 0).sum() < 5:
        return None
    mfull, X, terms, adj = fit_logit(dl, VARS_LOGIT)
    crude_rows = []
    for v in VARS_LOGIT:
        _, _, _, t = fit_logit(dl, [v]); crude_rows.append(t)
    crude = pd.concat(crude_rows, ignore_index=True)
    orr = crude[["term", "OR", "OR_low", "OR_high", "p"]].rename(columns=dict(OR="crude_OR", OR_low="crude_low", OR_high="crude_high", p="crude_p")).merge(
        adj[["term", "OR", "OR_low", "OR_high", "p"]].rename(columns=dict(OR="adj_OR", OR_low="adj_low", OR_high="adj_high", p="adj_p")), on="term", how="left")
    y = dl["y"].to_numpy(float); p = mfull.predict(X).to_numpy()
    auc, lo, hi, se = delong_ci(y, p); fpr, tpr, thr = roc_curve(y, p)
    cv = cv_auc(dl, VARS_LOGIT)
    reps = [cv_auc(dl, VARS_LOGIT, seed=SEED + i + 1)["cv_auc"] for i in range(n_repeats)]
    lr = mfull.null_deviance - mfull.deviance; lr_df = int(mfull.df_model)
    perf = dict(n=len(dl), events=int(y.sum()), non_events=int((1 - y).sum()), events_per_param=y.sum() / 5, apparent_AUC=auc, AUC_low=lo, AUC_high=hi,
                cv10_AUC=cv["cv_auc"], null_deviance=mfull.null_deviance, residual_deviance=mfull.deviance, LR_chisq=lr, LR_df=lr_df,
                LR_p=stats.chi2.sf(lr, lr_df), McFadden_R2=1 - mfull.deviance / mfull.null_deviance, max_vif=max_vif(mfull, terms),
                AIC=mfull.aic)
    vif = gvif(mfull, terms)
    return dict(data=dl, model=mfull, adj=adj, crude=crude, or_table=orr, perf=perf, vif=vif, fpr=fpr, tpr=tpr, cv=cv, cv_repeats=reps,
                table_method=pd.crosstab(dl.method3, dl.y))


# ============================================================================ sensitivity (Tables 24-25)
def _med(s): return float(np.nanmedian(s)) if s.notna().any() else np.nan


def sens_controversial(d: pd.DataFrame) -> dict:
    d0 = d[d.pl_controv_flag == 0]
    med = pd.DataFrame([dict(variable=v, N_all=int(d[v].notna().sum()), median_all=_med(d[v]), N_flag0=int(d0[v].notna().sum()),
                             median_flag0=_med(d0[v])) for v in ["pl_rade", "pl_bmasse", "pl_orbper", "pl_orbsmax", "pl_eqt", "st_teff", "st_mass"]])
    med["pct_change_median"] = 100 * (med.median_flag0 - med.median_all) / med.median_all
    cor = []
    for a, b in [("pl_bmasse", "pl_rade"), ("pl_orbper", "pl_orbsmax"), ("st_teff", "pl_eqt"), ("st_mass", "st_rad"),
                 ("pl_orbeccen", "pl_bmasse"), ("st_age", "pl_rade")]:
        ra = d[[a, b]].dropna(); rb = d0[[a, b]].dropna()
        r1 = stats.spearmanr(ra[a], ra[b])[0]; r0 = stats.spearmanr(rb[a], rb[b])[0]
        cor.append(dict(pair=f"{a} ~ {b}", n_all=len(ra), n_flag0=len(rb), rho_all=r1, rho_flag0=r0, difference=r0 - r1))
    ke = []
    for v in ["pl_rade", "pl_bmasse", "pl_orbper", "pl_eqt", "pl_orbsmax"]:
        k1 = kruskal(d, v, "method_grp"); k0 = kruskal(d0, v, "method_grp")
        ke.append(dict(variable=v, eta2_all=k1["eta2_H"] if k1 else np.nan, eta2_flag0=k0["eta2_H"] if k0 else np.nan))
    ke = pd.DataFrame(ke); ke["difference"] = ke.eta2_flag0 - ke.eta2_all
    m1 = fit_ols(d, "log_mass", ["log_rade"]); m10 = fit_ols(d0, "log_mass", ["log_rade"])
    slope = pd.DataFrame([dict(model="M1 slope", all=m1.res.params["log_rade"], flag0=m10.res.params["log_rade"],
                               n_all=int(m1.res.nobs), n_flag0=int(m10.res.nobs))])
    slope["difference"] = slope.flag0 - slope["all"]
    counts = dict(all=len(d), flag0=int((d.pl_controv_flag == 0).sum()), flag1=int((d.pl_controv_flag == 1).sum()),
                  flag_missing=int(d.pl_controv_flag.isna().sum()))
    return dict(medians=med, correlations=pd.DataFrame(cor), kruskal=ke, slope=slope, counts=counts)


def _fence(x: pd.Series) -> pd.Series:
    q1, q3 = x.quantile([.25, .75]); i = q3 - q1
    return (x >= q1 - 1.5 * i) & (x <= q3 + 1.5 * i)


def sens_extremes(d: pd.DataFrame, dens_cut: float = 22.6) -> dict:
    dens = d[d.pl_dens > dens_cut]
    d_nd = d[d.pl_dens.isna() | (d.pl_dens <= dens_cut)]
    m1 = fit_ols(d, "log_mass", ["log_rade"]); m1n = fit_ols(d_nd, "log_mass", ["log_rade"])
    # R evaluates the second filter() on the already-filtered frame, so the fences are recomputed sequentially
    d_trim = d[(_fence(d.pl_bmasse) | d.pl_bmasse.isna())]
    d_trim = d_trim[(_fence(d_trim.pl_rade) | d_trim.pl_rade.isna())]
    d_trim2 = d[(_fence(d.pl_orbper) | d.pl_orbper.isna())]
    d_trim2 = d_trim2[(_fence(d_trim2.pl_orbsmax) | d_trim2.pl_orbsmax.isna())]

    # single-pass alternative: both fences computed once on the full data (not what the R code does; shown for transparency)
    d_one = d[(_fence(d.pl_bmasse) | d.pl_bmasse.isna()) & (_fence(d.pl_rade) | d.pl_rade.isna())]
    d_one2 = d[(_fence(d.pl_orbper) | d.pl_orbper.isna()) & (_fence(d.pl_orbsmax) | d.pl_orbsmax.isna())]

    def cc(df, a, b): return int(df[[a, b]].notna().all(axis=1).sum())
    def sp(df, a, b): x = df[[a, b]].dropna(); return stats.spearmanr(x[a], x[b])[0]
    def pe(df, a, b): x = df[[a, b]].dropna(); return float(np.corrcoef(x[a], x[b])[0, 1])
    m1v, m1nv = m1.res.params["log_rade"], m1n.res.params["log_rade"]
    rows = [
        ("M1 slope (log mass ~ log radius), excluding density > 22.6", m1v, m1nv, m1nv, int(m1.res.nobs), int(m1n.res.nobs), int(m1n.res.nobs)),
        ("Spearman rho mass-radius, IQR-fence trimmed (raw scale)", sp(d, "pl_bmasse", "pl_rade"), sp(d_trim, "pl_bmasse", "pl_rade"), sp(d_one, "pl_bmasse", "pl_rade"), cc(d, "pl_bmasse", "pl_rade"), cc(d_trim, "pl_bmasse", "pl_rade"), cc(d_one, "pl_bmasse", "pl_rade")),
        ("Pearson r mass-radius, raw scale, IQR-fence trimmed", pe(d, "pl_bmasse", "pl_rade"), pe(d_trim, "pl_bmasse", "pl_rade"), pe(d_one, "pl_bmasse", "pl_rade"), cc(d, "pl_bmasse", "pl_rade"), cc(d_trim, "pl_bmasse", "pl_rade"), cc(d_one, "pl_bmasse", "pl_rade")),
        ("Pearson r period-semi-major axis, raw scale, IQR-fence trimmed", pe(d, "pl_orbper", "pl_orbsmax"), pe(d_trim2, "pl_orbper", "pl_orbsmax"), pe(d_one2, "pl_orbper", "pl_orbsmax"), cc(d, "pl_orbper", "pl_orbsmax"), cc(d_trim2, "pl_orbper", "pl_orbsmax"), cc(d_one2, "pl_orbper", "pl_orbsmax")),
        ("Spearman rho period-semi-major axis, IQR-fence trimmed", sp(d, "pl_orbper", "pl_orbsmax"), sp(d_trim2, "pl_orbper", "pl_orbsmax"), sp(d_one2, "pl_orbper", "pl_orbsmax"), cc(d, "pl_orbper", "pl_orbsmax"), cc(d_trim2, "pl_orbper", "pl_orbsmax"), cc(d_one2, "pl_orbper", "pl_orbsmax")),
    ]
    tab = pd.DataFrame(rows, columns=["analysis", "full_data", "excluding_extremes", "excl_single_pass", "n_full", "n_excl", "n_single_pass"])
    tab["difference"] = tab.excluding_extremes - tab.full_data
    tab["difference_single_pass"] = tab.excl_single_pass - tab.full_data
    tab["records_removed"] = tab.n_full - tab.n_excl
    return dict(dens_records=dens, table=tab, m1=m1, m1_nd=m1n, d_nodens=d_nd, n_dens=len(dens), dens_cut=dens_cut,
                n_trim_mass_radius=len(d_trim), n_trim_per_sma=len(d_trim2))
