"""Statistical functions mirroring the R Markdown analysis (no Streamlit dependency).

Each function names the R chunk / table it reproduces. Where Python and R cannot be
bit-identical (random sampling, simulated p-values) this is documented in the README.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05
SEED = 2026


# ----------------------------------------------------------------------------- helpers
def holm(p) -> np.ndarray:
    """Holm adjustment that, like R's p.adjust, ignores NaN when counting tests."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def skew(x) -> float:
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = x.mean()
    return float(np.mean((x - m) ** 3) / np.mean((x - m) ** 2) ** 1.5)


def kurt(x) -> float:
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = x.mean()
    return float(np.mean((x - m) ** 4) / np.mean((x - m) ** 2) ** 2 - 3)


def levels_of(s: pd.Series) -> list:
    """Observed levels in factor order (categorical) or sorted order (other)."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        obs = set(s.dropna().unique())
        return [c for c in s.cat.categories if c in obs]
    return sorted(s.dropna().unique())


def fmt_p(p: float) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "NA"
    return "< 2.2e-16" if p < 2.2e-16 else f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def strength(r: float) -> str:
    a = abs(r)
    return "negligible" if a < .1 else "weak" if a < .3 else "moderate" if a < .5 else "strong" if a < .7 else "very strong"


# ----------------------------------------------------------------------------- descriptives (Table 4/5)
def describe(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    rows = []
    for v in variables:
        x = df[v].dropna().to_numpy(float)
        if len(x) < 2:
            continue
        q = np.quantile(x, [.1, .25, .5, .75, .9])
        rows.append(dict(variable=v, N=len(x), mean=x.mean(), median=q[2], sd=x.std(ddof=1), variance=x.var(ddof=1),
                         min=x.min(), max=x.max(), range=x.max() - x.min(), Q1=q[1], Q3=q[3], IQR=q[3] - q[1],
                         P10=q[0], P90=q[4], skewness=skew(x), excess_kurtosis=kurt(x)))
    return pd.DataFrame(rows)


def log_skew_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in ["log_rade", "log_mass", "log_per", "log_sma"]:
        x = df[v].dropna()
        if len(x) > 2:
            rows.append(dict(variable=v, skew=skew(x), kurt=kurt(x), N=len(x)))
    return pd.DataFrame(rows)


def frequency(df: pd.DataFrame, var: str, ordered_cum: bool = False) -> pd.DataFrame:
    """R `freq()`: counts incl. NA, percent, optional cumulative."""
    s = df[var]
    t = s.value_counts(dropna=False).rename_axis(var).reset_index(name="Frequency")
    t["Percent"] = (100 * t["Frequency"] / t["Frequency"].sum()).round(2)
    if ordered_cum:
        t = t.sort_values(var, key=lambda c: c.astype(float) if c.dtype != object and str(c.dtype) != "category" else c)
        t = t.reset_index(drop=True)
        t["CumFreq"] = t["Frequency"].cumsum()
        t["CumPercent"] = t["Percent"].cumsum().round(2)
    else:
        t = t.sort_values("Frequency", ascending=False).reset_index(drop=True)
    return t


# ----------------------------------------------------------------------------- outliers (Table 20/21)
def iqr_row(name: str, x) -> dict:
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    q1, q3 = np.quantile(x, [.25, .75]); i = q3 - q1
    lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
    n_out = int(((x < lo) | (x > hi)).sum())
    return dict(variable=name, N=len(x), Q1=q1, Q3=q3, IQR=i, lower_fence=lo, upper_fence=hi,
                n_outliers=n_out, pct_outliers=round(100 * n_out / len(x), 2))


def outlier_table(df: pd.DataFrame, raw_vars: list[str]) -> pd.DataFrame:
    raw = pd.DataFrame([iqr_row(v, df[v]) for v in raw_vars if df[v].notna().sum() > 3]); raw["scale"] = "raw"
    logs = []
    for v in ["pl_rade", "pl_bmasse", "pl_orbper", "pl_orbsmax", "pl_dens", "pl_insol"]:
        s = df[v] + (1e-3 if v == "pl_insol" else 0)
        s = np.log10(s.where(s > 0))
        if s.notna().sum() > 3:
            logs.append(iqr_row(f"log10({v})", s))
    lg = pd.DataFrame(logs); lg["scale"] = "log10"
    return pd.concat([raw, lg], ignore_index=True)


def extreme_records(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    parts = []
    for v, cols in [("pl_orbper", ["pl_orbper", "pl_orbsmax", "pl_bmasse"]),
                    ("pl_dens", ["pl_dens", "pl_rade", "pl_bmasse"]),
                    ("pl_eqt", ["pl_eqt", "pl_orbsmax", "st_teff"])]:
        t = df.nlargest(n, v)[["pl_name", "discoverymethod"] + cols].copy(); t.insert(0, "ranked_by", v)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- correlation (Table 7/7b/8)
# (x, y, log x, log y, label, mathematically/physically linked?)
COR_PAIRS = [
    ("pl_bmasse", "pl_rade", True, True, "Planet mass - radius", False),
    ("pl_dens", "pl_rade", True, True, "Planet density - radius", True),
    ("pl_orbper", "pl_orbsmax", True, True, "Orbital period - semi-major axis*", True),
    ("pl_orbsmax", "pl_eqt", True, True, "Semi-major axis - equilibrium temp.*", True),
    ("pl_eqt", "pl_insol", True, True, "Equilibrium temp. - insolation*", True),
    ("st_teff", "pl_eqt", True, True, "Stellar Teff - planet equilibrium temp.*", True),
    ("st_mass", "st_rad", True, True, "Stellar mass - stellar radius", False),
    ("st_teff", "pl_rade", True, True, "Stellar Teff - planet radius", False),
    ("st_mass", "pl_bmasse", True, True, "Stellar mass - planet mass", False),
    ("st_mass", "pl_orbper", True, True, "Stellar mass - orbital period", False),
    ("st_age", "pl_rade", False, True, "Stellar age - planet radius", False),
    ("st_age", "pl_orbper", False, True, "Stellar age - orbital period", False),
    ("st_age", "pl_eqt", False, True, "Stellar age - equilibrium temp.", False),
    ("pl_orbeccen", "pl_orbper", False, True, "Eccentricity - orbital period", False),
    ("pl_orbeccen", "pl_bmasse", False, True, "Eccentricity - planet mass", False),
    ("sy_dist", "pl_rade", True, True, "System distance - planet radius", False),
]
# The R label marks four pairs with * (linked by definition / physical formula). Density-radius is also
# a derived quantity (density = mass / volume), so the dashboard flags it as linked too, with a note.
STAR_LABELS = {p[4] for p in COR_PAIRS if p[4].endswith("*")}


def cor_row(d: pd.DataFrame, x: str, y: str, lx: bool, ly: bool, label: str) -> dict:
    df = d[[x, y]].dropna(); n = len(df)
    out = dict(pair=label, x=x, y=y, N=n, N_pearson=np.nan, spearman_rho=np.nan, rho_CI_low=np.nan, rho_CI_high=np.nan,
               spearman_p=np.nan, pearson_r_log=np.nan, r_CI_low=np.nan, r_CI_high=np.nan, pearson_p=np.nan)
    if n < 4:
        return out
    rho, p = stats.spearmanr(df[x], df[y])
    z = np.arctanh(rho); se = math.sqrt((1 + rho ** 2 / 2) / (n - 3)); zc = stats.norm.ppf(.975)
    out.update(spearman_rho=rho, spearman_p=p, rho_CI_low=np.tanh(z - zc * se), rho_CI_high=np.tanh(z + zc * se))
    dp = df  # Pearson on the log scale needs strictly positive values (R excludes non-positive for Pearson only)
    if lx:
        dp = dp[dp[x] > 0]
    if ly:
        dp = dp[dp[y] > 0]
    px = np.log10(dp[x]) if lx else dp[x]; py = np.log10(dp[y]) if ly else dp[y]
    if len(dp) > 3:
        r, pp = stats.pearsonr(px, py); zr = np.arctanh(r); ser = 1 / math.sqrt(len(dp) - 3)
        out.update(N_pearson=len(dp), pearson_r_log=r, pearson_p=pp, r_CI_low=np.tanh(zr - zc * ser), r_CI_high=np.tanh(zr + zc * ser))
    return out


def correlation_table(d: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame([cor_row(d, *p[:5]) for p in COR_PAIRS])
    t["spearman_p_holm"] = holm(t["spearman_p"]); t["pearson_p_holm"] = holm(t["pearson_p"])
    t["linked"] = [p[5] for p in COR_PAIRS]
    t["strength"] = t["spearman_rho"].apply(lambda r: strength(r) if pd.notna(r) else "NA")
    return t


def spearman_matrix(d: pd.DataFrame, variables: list[str]):
    """Hmisc::rcorr(type='spearman'): pairwise-complete r, n and t-approximation p."""
    x = d[variables]
    r = x.corr(method="spearman")
    ok = x.notna().astype(int); n = ok.T @ ok
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt((n - 2) / (1 - r ** 2))
        p = 2 * stats.t.sf(np.abs(t), n - 2)
    p = np.array(p, dtype=float)
    np.fill_diagonal(p, np.nan)
    return r, n, pd.DataFrame(p, index=variables, columns=variables)


def mass_radius_by_method(d: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    x = d.dropna(subset=["pl_bmasse", "pl_rade"])
    rows = []
    for m, g in x.groupby("discoverymethod", observed=True):
        if len(g) >= min_n:
            rho = stats.spearmanr(g.pl_bmasse, g.pl_rade)[0]
            r2 = np.corrcoef(np.log10(g.pl_bmasse), np.log10(g.pl_rade))[0, 1] ** 2
            rows.append(dict(discoverymethod=m, N=len(g), spearman_rho=rho, r2_log_log=r2))
    return pd.DataFrame(rows).sort_values("N", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- assumptions (Table 9/10)
def normality_checks(d: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed); rows = []
    for v in ["pl_rade", "pl_bmasse", "pl_orbper", "pl_eqt", "log_rade", "log_mass", "log_per"]:
        x = d[v].dropna().to_numpy(float)
        if len(x) < 4:
            continue
        xs = rng.choice(x, min(5000, len(x)), replace=False)
        w, p = stats.shapiro(xs)
        rows.append(dict(variable=v, N=len(x), shapiro_W=w, shapiro_p=p, skewness=skew(x)))
    return pd.DataFrame(rows)


def levene_table(d: pd.DataFrame, g: str = "method_grp") -> pd.DataFrame:
    rows = []
    for v in ["log_rade", "log_mass", "log_per", "pl_eqt", "log_sma"]:
        x = d[[g, v]].dropna()
        groups = [x.loc[x[g] == lv, v].to_numpy() for lv in levels_of(x[g])]
        groups = [a for a in groups if len(a) > 1]
        if len(groups) < 2:
            continue
        F, p = stats.levene(*groups, center="median")  # car::leveneTest default = median
        rows.append(dict(variable=v, F=F, df1=len(groups) - 1, df2=len(x) - len(groups), p=p))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- categorical (Table 11)
def contingency(d: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    t = pd.crosstab(d[a], d[b])  # NA rows dropped, as in R's table()
    t = t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]
    return t


def cramers_v(tab: np.ndarray) -> float:
    chi = stats.chi2_contingency(tab, correction=False)[0]
    return math.sqrt(chi / (tab.sum() * (min(tab.shape) - 1)))


def cramers_label(v: float, shape: tuple) -> str:
    k = min(shape) - 1
    lo, mid, hi = {1: (.1, .3, .5), 2: (.07, .21, .35)}.get(k, (.06, .17, .29))
    return "negligible" if v < lo else "small" if v < mid else "medium" if v < hi else "large"


def _fisher_3x2_exact(tab: np.ndarray) -> float:
    """Exact two-sided Fisher p for a 3x2 / 2x3 table by full enumeration (same rule as R's fisher.test)."""
    t = tab if tab.shape == (3, 2) else tab.T
    r = t.sum(axis=1); c1, c2 = t[:, 0].sum(), t[:, 1].sum(); n = t.sum()
    const = gammaln(r + 1).sum() + gammaln(c1 + 1) + gammaln(c2 + 1) - gammaln(n + 1)

    def logp(x):  # x: (k,3) col-1 counts
        return const - (gammaln(x + 1) + gammaln(r - x + 1)).sum(axis=1)

    x1, x2 = np.meshgrid(np.arange(0, min(r[0], c1) + 1), np.arange(0, min(r[1], c1) + 1), indexing="ij")
    x1, x2 = x1.ravel(), x2.ravel(); x3 = c1 - x1 - x2
    ok = (x3 >= 0) & (x3 <= r[2])
    lp = logp(np.column_stack([x1[ok], x2[ok], x3[ok]]))
    obs = logp(t[:, [0]].T.astype(float))[0]
    return float(np.exp(lp[lp <= obs + 1e-7]).sum())


def cat_test(tab: pd.DataFrame, label: str, B: int = 20000, seed: int = SEED) -> dict:
    """R `cat_test`: chi-square (Yates for 2x2 as in chisq.test), Monte-Carlo chi-square, Fisher, Cramér's V."""
    a = tab.to_numpy(float); n = a.sum()
    chi, p_asym, dof, exp = stats.chi2_contingency(a, correction=(a.shape == (2, 2)))
    n_small = int((exp < 5).sum())
    chi_unc = stats.chi2_contingency(a, correction=False)[0]
    rng = np.random.default_rng(seed)
    rt = stats.random_table(a.sum(axis=1).astype(int), a.sum(axis=0).astype(int))
    sims = rt.rvs(size=B, random_state=rng)
    e = np.outer(a.sum(axis=1), a.sum(axis=0)) / n
    sim_stat = ((sims - e) ** 2 / e).sum(axis=(1, 2))
    p_mc = (1 + np.sum(sim_stat >= chi_unc * (1 - 64 * np.finfo(float).eps))) / (B + 1)
    # Fisher: exact for 2x2 (scipy) and 2x3/3x2 (enumeration); Monte-Carlo when > 6 cells, as in the R code
    fisher_kind = "exact"
    if a.shape == (2, 2):
        p_f = stats.fisher_exact(a)[1]
    elif a.size <= 6 and min(a.shape) == 2:
        p_f = _fisher_3x2_exact(a)
    else:
        fisher_kind = "simulated"
        lf = -gammaln(sims + 1).sum(axis=(1, 2)); obs = -gammaln(a + 1).sum()
        p_f = (1 + np.sum(lf <= obs / (1 + 64 * np.finfo(float).eps))) / (B + 1)
    return dict(test=label, N=int(n), table_dim=f"{a.shape[0]}x{a.shape[1]}", chi_sq=chi, df=dof, p_asymptotic=p_asym,
                cells_expected_lt5=n_small, pct_cells_lt5=round(100 * n_small / exp.size, 1), p_monte_carlo=p_mc,
                p_fisher=p_f, fisher_method=fisher_kind, cramers_V=cramers_v(a),
                V_magnitude=cramers_label(cramers_v(a), a.shape), yates=a.shape == (2, 2))


def association_tests(d: pd.DataFrame):
    """Return (results table, dict of contingency tables)."""
    tabs = {
        "Discovery method x locale": contingency(d, "method_grp", "disc_locale"),
        "Discovery method x controversy flag": contingency(d, "method_grp", "controv"),
        "Locale x controversy flag": contingency(d, "disc_locale", "controv"),
    }
    rows = [cat_test(t, k) for k, t in tabs.items() if t.shape[0] > 1 and t.shape[1] > 1]
    res = pd.DataFrame(rows)
    primary = np.where((res.cells_expected_lt5 > 0) & res.p_fisher.notna(), res.p_fisher, res.p_asymptotic)
    res["p_holm_primary"] = holm(primary)
    return res, tabs


def fisher_2x2_rv_transit(d: pd.DataFrame) -> dict | None:
    s = d[d.method_grp.isin(["Transit", "Radial Velocity"])]
    t = pd.crosstab(pd.Categorical(s.method_grp.astype(str), ["Transit", "Radial Velocity"]), s.controv)
    if t.shape != (2, 2) or (t.values.sum(axis=0) == 0).any():
        return None
    a = t.to_numpy()
    orr = stats.contingency.odds_ratio(a, kind="conditional")
    ci = orr.confidence_interval(0.95)
    return dict(table=t, odds_ratio=orr.statistic, ci_low=ci.low, ci_high=ci.high, p=stats.fisher_exact(a)[1])


# ----------------------------------------------------------------------------- group comparisons (Table 12-14, 23)
def group_summary(df: pd.DataFrame, y: str, g: str) -> pd.DataFrame:
    x = df[[g, y]].dropna(); rows = []
    for lv in levels_of(x[g]):
        v = x.loc[x[g] == lv, y]
        rows.append(dict(variable=y, group=lv, n=len(v), median=v.median(), Q1=v.quantile(.25), Q3=v.quantile(.75)))
    return pd.DataFrame(rows)


def mw_one(df: pd.DataFrame, y: str, g: str, label: str) -> dict | None:
    x = df[[g, y]].dropna(); lv = levels_of(x[g])
    if len(lv) != 2:
        return None
    a = x.loc[x[g] == lv[0], y].to_numpy(float); b = x.loc[x[g] == lv[1], y].to_numpy(float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return None
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=True)
    rb = 2 * U / (n1 * n2) - 1                      # rank-biserial = (U1 - U2) / (n1 n2)
    se = math.sqrt(2 * (n1 + n2 + 1) / (3 * n1 * n2)); zc = stats.norm.ppf(.975)
    lo, hi = (np.tanh(np.arctanh(rb) + s * zc * se) for s in (-1, 1)) if abs(rb) < 1 else (np.nan, np.nan)
    q = lambda v, k: np.quantile(v, k)
    return dict(comparison=label, variable=y, group1=str(lv[0]), n1=n1, median1=np.median(a),
                IQR1=f"{q(a, .25):.3g}-{q(a, .75):.3g}", group2=str(lv[1]), n2=n2, median2=np.median(b),
                IQR2=f"{q(b, .25):.3g}-{q(b, .75):.3g}", U=U, p=p, rank_biserial=rb, rb_low=lo, rb_high=hi)


def mw_family(df: pd.DataFrame, variables: list[str], g: str, label: str) -> pd.DataFrame:
    rows = [r for v in variables if (r := mw_one(df, v, g, label))]
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t["p"])
    return t


def eta2h_label(e: float) -> str:
    return "negligible" if e < .01 else "small" if e < .06 else "moderate" if e < .14 else "large"


def kruskal(df: pd.DataFrame, y: str, g: str) -> dict | None:
    x = df[[g, y]].dropna(); lv = levels_of(x[g])
    groups = [x.loc[x[g] == l, y].to_numpy(float) for l in lv]
    k, N = len(groups), len(x)
    if k < 2 or N <= k:
        return None
    H, p = stats.kruskal(*groups)
    eta2 = (H - k + 1) / (N - k)     # rstatix::kruskal_effsize -> eta-squared based on H
    return dict(variable=y, N=N, H=H, df=k - 1, p=p, eta2_H=eta2, magnitude=eta2h_label(eta2))


def kruskal_family(df: pd.DataFrame, variables: list[str], g: str) -> pd.DataFrame:
    t = pd.DataFrame([r for v in variables if (r := kruskal(df, v, g))])
    if len(t):
        t["p_holm"] = holm(t["p"])
    return t


def dunn_test(df: pd.DataFrame, y: str, g: str) -> pd.DataFrame:
    """rstatix::dunn_test with Holm adjustment (z = (mean rank of group2 - group1) / sigma, tie-corrected)."""
    x = df[[g, y]].dropna(); lv = levels_of(x[g]); N = len(x)
    rk = pd.Series(stats.rankdata(x[y].to_numpy(float)), index=x.index)
    mr = {l: rk[x[g] == l].mean() for l in lv}; ns = {l: int((x[g] == l).sum()) for l in lv}
    _, tc = np.unique(x[y], return_counts=True)
    A = N * (N + 1) / 12; Bt = (tc ** 3 - tc).sum() / (12 * (N - 1))
    rows = []
    for g1, g2 in combinations(lv, 2):
        z = (mr[g2] - mr[g1]) / math.sqrt((A - Bt) * (1 / ns[g1] + 1 / ns[g2]))
        rows.append(dict(variable=y, group1=g1, group2=g2, n1=ns[g1], n2=ns[g2], statistic=z, p=2 * stats.norm.sf(abs(z))))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_adj"] = holm(t["p"])
    return t


def spearman_with(df: pd.DataFrame, x: str, y: str) -> tuple[float, float, int]:
    s = df[[x, y]].dropna()
    if len(s) < 4 or s[x].nunique() < 2 or s[y].nunique() < 2:
        return np.nan, np.nan, len(s)
    r, p = stats.spearmanr(s[x], s[y])
    return r, p, len(s)


SYS_VARS = ["pl_rade", "pl_bmasse", "pl_orbper", "pl_orbsmax", "pl_eqt", "st_teff", "st_age"]
KW_VARS = ["pl_rade", "pl_bmasse", "pl_orbper", "pl_eqt", "pl_orbsmax"]
MW_VARS = ["pl_rade", "pl_bmasse", "pl_orbper", "pl_eqt", "pl_orbsmax", "st_teff", "st_mass", "st_age"]
ERA_VARS = ["pl_rade", "pl_bmasse", "pl_orbper", "pl_eqt", "sy_dist"]


def system_kruskal(df: pd.DataFrame) -> pd.DataFrame:
    t = kruskal_family(df, SYS_VARS, "pnum_grp")
    if len(t):
        t["spearman_rho_pnum"] = [spearman_with(df, "sy_pnum", v)[0] for v in t.variable]
    return t


def era_kruskal(df: pd.DataFrame) -> pd.DataFrame:
    t = kruskal_family(df, ERA_VARS, "era")
    if len(t):
        t["spearman_rho_year"] = [spearman_with(df, "disc_year", v)[0] for v in t.variable]
        t["spearman_p_year"] = [spearman_with(df, "disc_year", v)[1] for v in t.variable]
    return t


# ----------------------------------------------------------------------------- trends (Fig 17-19)
def annual_table(df: pd.DataFrame) -> pd.DataFrame:
    yr = df.groupby("disc_year").size().rename("n").reset_index()
    yr["pct"] = 100 * yr["n"] / yr["n"].sum(); yr["cumulative"] = yr["n"].cumsum(); yr["cum_pct"] = 100 * yr["cumulative"] / yr["n"].sum()
    return yr
