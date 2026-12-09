"""
STAT 467 - shared helpers for the week-by-week notebooks.
Dataset: Infrared Thermography Temperature (UCI ML Repository, id 925).

Every notebook does:
    from common.thermo import *
    df_raw = load_raw(ROOT)
    df, log = clean(df_raw)
so all weeks use exactly the same cleaned data.
"""

import itertools
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------ settings
ALPHA = 0.05
FEVER_THRESHOLD = 37.5   # deg C oral (Wang et al.)
DUP_THRESHOLD = 0.95     # |r| treated as near-duplicate
DIST_MAX_M = 5.0         # Distance above this is physically impossible
RANDOM_STATE = 42

GROUPS = {
    "Oral (target)": ["aveOralF", "aveOralM"],
    "Environment": ["T_atm", "Humidity", "Distance", "T_offset1"],
    "Right eye corner": ["Max1R13_1", "aveAllR13_1", "T_RC1", "T_RC_Dry1",
                         "T_RC_Wet1", "T_RC_Max1", "RCC1"],
    "Left eye corner": ["Max1L13_1", "aveAllL13_1", "T_LC1", "T_LC_Dry1",
                        "T_LC_Wet1", "T_LC_Max1", "LCC1"],
    "Both eye corners": ["canthiMax1", "canthi4Max1"],
    "Forehead": ["T_FHCC1", "T_FHRC1", "T_FHLC1", "T_FHBC1", "T_FHTC1",
                 "T_FH_Max1", "T_FHC_Max1"],
    "Whole face / mouth": ["T_Max1", "T_OR1", "T_OR_Max1"],
}
FACIAL_GROUPS = ["Right eye corner", "Left eye corner", "Both eye corners",
                 "Forehead", "Whole face / mouth"]
CAT_VARS = ["Gender", "Age", "Ethnicity"]
TARGET = "aveOralM"
KEY_TEMP_VARS = ["aveOralM", "T_RC1", "T_LC1", "T_FHCC1", "T_OR1"]
FACIAL_VARS = [v for g in FACIAL_GROUPS for v in GROUPS[g]]
ALL_CONT_VARS = [v for vs in GROUPS.values() for v in vs]
GROUP_OF = {v: g for g, vs in GROUPS.items() for v in vs}

# raw Age has overlapping levels (21-25, 26-30 and 21-30) -> harmonised groups
AGE_MAP = {"18-20": "18-20", "21-25": "21-30", "26-30": "21-30", "21-30": "21-30",
           "31-40": "31+", "41-50": "31+", "51-60": "31+", ">60": "31+"}
AGE_LEVELS = ["18-20", "21-30", "31+"]

SYMMETRY_PAIRS = [("T_RC1", "T_LC1"), ("Max1R13_1", "Max1L13_1"),
                  ("aveAllR13_1", "aveAllL13_1"), ("RCC1", "LCC1"),
                  ("T_FHRC1", "T_FHLC1")]

# ------------------------------------------------------------------ style
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GROUP_COLOR = {"Right eye corner": BLUE, "Left eye corner": AQUA, "Both eye corners": VIOLET,
               "Forehead": ORANGE, "Whole face / mouth": MAGENTA,
               "Oral (target)": RED, "Environment": GREEN}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "text.color": TEXT,
})


def save_fig(fig, name, folder="figures", show=True):
    """Save a figure into this week's figures/ folder (and show it inline)."""
    Path(folder).mkdir(exist_ok=True)
    fig.savefig(Path(folder) / name)
    if show:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ data
def load_raw(root):
    """Raw UCI data. Cached in <root>/data/thermography_raw.csv after the first download.

    UCI only (no PhysioNet fallback): the PhysioNet file has a different layout and
    picking its columns by position can mislabel variables.
    """
    root = Path(root)
    cache = root / "data" / "thermography_raw.csv"
    if cache.exists():
        print(f"Loading cached raw data: {cache}")
        return pd.read_csv(cache)
    from ucimlrepo import fetch_ucirepo
    print("Downloading Infrared Thermography Temperature dataset (UCI id 925) ...")
    ds = fetch_ucirepo(id=925)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    print(f"Cached to {cache}")
    return df


def flag_bad_distance(dist):
    return dist.isna() | (dist <= 0) | (dist > DIST_MAX_M)


def clean(df_raw, verbose=True):
    """Cleaning used by every week (same rules as the team's main notebook)."""
    df = df_raw.copy()
    log = {"n_raw": len(df)}
    for c in CAT_VARS:
        df[c] = df[c].astype("string").str.strip()

    miss = df.isna().sum()
    log["missing_raw"] = miss[miss > 0].to_dict()

    bad = flag_bad_distance(df["Distance"])
    log["distance_flagged"] = df.loc[bad, "Distance"].tolist()
    med = df.loc[~bad, "Distance"].median()
    df.loc[bad, "Distance"] = med
    log["distance_median"] = med

    if df["Ethnicity"].isna().any():
        df["Ethnicity"] = df["Ethnicity"].fillna("Unknown")

    needed = ALL_CONT_VARS + ["Gender", "Age"]
    incomplete = df[needed].isna().any(axis=1)
    log["n_listwise_dropped"] = int(incomplete.sum())
    df = df.loc[~incomplete].reset_index(drop=True)

    df["Fever"] = np.where(df[TARGET] >= FEVER_THRESHOLD, "Fever", "Normal")
    df["Age_Group"] = df["Age"].map(AGE_MAP)
    log["n_clean"] = len(df)

    if verbose:
        print("Missing values in raw data:", log["missing_raw"] or "none")
        print(f"Distance: {int(bad.sum())} missing/impossible value(s) {log['distance_flagged']} "
              f"-> replaced by valid median {med:.3f} m")
        print(f"Listwise deletion: {log['n_listwise_dropped']} row(s)")
        print(f"Clean data: n = {log['n_clean']} (raw n = {log['n_raw']})")
    return df, log


# ------------------------------------------------------------------ normality
def henze_zirkler(X):
    """Henze-Zirkler test (same formulas as R MVN / pingouin)."""
    X = np.asarray(X, float)
    n, p = X.shape
    S = np.cov(X, rowvar=False, bias=True)
    Sinv = np.linalg.pinv(S)
    D = X - X.mean(0)
    Dj = np.einsum("ij,jk,ik->i", D, Sinv, D)
    Y = X @ Sinv @ X.T
    Djk = -2 * Y.T + np.diag(Y.T) + np.diag(Y)[:, None]
    b = 1 / np.sqrt(2) * ((2 * p + 1) / 4) ** (1 / (p + 4)) * n ** (1 / (p + 4))
    if np.linalg.matrix_rank(S) == p:
        hz = n * (1 / n**2 * np.exp(-(b**2) / 2 * Djk).sum()
                  - 2 * (1 + b**2) ** (-p / 2) / n * np.exp(-(b**2) / (2 * (1 + b**2)) * Dj).sum()
                  + (1 + 2 * b**2) ** (-p / 2))
    else:
        hz = n * 4
    wb = (1 + b**2) * (1 + 3 * b**2)
    a = 1 + 2 * b**2
    mu = 1 - a ** (-p / 2) * (1 + p * b**2 / a + p * (p + 2) * b**4 / (2 * a**2))
    si2 = (2 * (1 + 4 * b**2) ** (-p / 2)
           + 2 * a ** (-p) * (1 + 2 * p * b**4 / a**2 + 3 * p * (p + 2) * b**8 / (4 * a**4))
           - 4 * wb ** (-p / 2) * (1 + 3 * p * b**4 / (2 * wb) + p * (p + 2) * b**8 / (2 * wb**2)))
    pmu = np.log(np.sqrt(mu**4 / (si2 + mu**2)))
    psi = np.sqrt(np.log((si2 + mu**2) / mu**2))
    return hz, stats.lognorm.sf(hz, psi, scale=np.exp(pmu))


def mardia(X):
    X = np.asarray(X, float)
    n, p = X.shape
    D = X - X.mean(0)
    G = D @ np.linalg.pinv(np.cov(X, rowvar=False, bias=True)) @ D.T
    b1 = (G**3).sum() / n**2
    b2 = (np.diag(G) ** 2).sum() / n
    skew_p = stats.chi2.sf(n * b1 / 6, p * (p + 1) * (p + 2) / 6)
    kurt_z = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return skew_p, 2 * stats.norm.sf(abs(kurt_z))


def sq_mahalanobis(X):
    """d_j^2 = (x_j - xbar)' S^-1 (x_j - xbar)  (J&W 4-32)."""
    X = np.asarray(X, float)
    D = X - X.mean(0)
    return np.einsum("ij,jk,ik->i", D, np.linalg.pinv(np.cov(X, rowvar=False)), D)


def chi2_qq(X):
    """Ordered d^2, chi-square quantiles, prop. inside 50% contour, Q-Q correlation (J&W 4.6)."""
    X = np.asarray(X, float)
    p = X.shape[1]
    d2 = np.sort(sq_mahalanobis(X))
    n = len(d2)
    q = stats.chi2.ppf((np.arange(1, n + 1) - 0.5) / n, p)
    return d2, q, np.mean(d2 <= stats.chi2.ppf(0.5, p)), np.corrcoef(d2, q)[0, 1]


def plot_chi2_qq(ax, X, title=""):
    d2, q, prop50, rq = chi2_qq(X)
    p = np.asarray(X).shape[1]
    ax.scatter(q, d2, s=8, alpha=0.6, color=BLUE, edgecolor="white", lw=0.3)
    lim = max(q.max(), d2.max())
    ax.plot([0, lim], [0, lim], color=TEXT2, ls="--", lw=1)
    ax.set_xlabel(f"χ²({p}) quantile")
    ax.set_ylabel("ordered d²")
    ax.set_title(f"{title}\nprop. in 50% contour = {prop50:.2f}, r_Q = {rq:.3f}", fontsize=9)


# ------------------------------------------------------------------ inference
def one_sample_t2(X, mu_0, alpha=ALPHA):
    """One-sample Hotelling T^2 + T^2 and Bonferroni simultaneous CIs (J&W 5.2, 5.4)."""
    X = np.asarray(X, float)
    n, p = X.shape
    xbar = X.mean(0)
    S = np.cov(X, rowvar=False)
    diff = xbar - mu_0
    T2 = n * diff @ np.linalg.solve(S, diff)
    F = (n - p) / (p * (n - 1)) * T2
    se = np.sqrt(np.diag(S) / n)
    c_t2 = np.sqrt(p * (n - 1) / (n - p) * stats.f.ppf(1 - alpha, p, n - p))
    c_bf = stats.t.ppf(1 - alpha / (2 * p), n - 1)
    ci = pd.DataFrame({"mean": xbar, "mu0": mu_0,
                       "T2_low": xbar - c_t2 * se, "T2_high": xbar + c_t2 * se,
                       "Bonf_low": xbar - c_bf * se, "Bonf_high": xbar + c_bf * se})
    wilks = 1 / (1 + T2 / (n - 1))   # J&W 5-13: Lambda^(2/n) = (1 + T^2/(n-1))^-1
    return dict(n=n, p=p, xbar=xbar, S=S, T2=T2, F=F, p_F=stats.f.sf(F, p, n - p),
                p_chi2=stats.chi2.sf(T2, p), wilks=wilks, c_T2=c_t2, c_bonf=c_bf, ci=ci)


def box_m(df_in, group_col, vars_list):
    """Box's M test for equal covariance matrices (J&W 6-50)."""
    d = df_in[[group_col] + list(vars_list)].dropna()
    groups = sorted(d[group_col].unique())
    g, p, n = len(groups), len(vars_list), len(d)
    S_pool = np.zeros((p, p))
    logdet_sum = inv_sum = 0.0
    for grp in groups:
        sub = d.loc[d[group_col] == grp, vars_list].values
        ni = len(sub)
        Si = np.cov(sub, rowvar=False)
        S_pool += (ni - 1) * Si
        logdet_sum += (ni - 1) * np.linalg.slogdet(Si)[1]
        inv_sum += 1 / (ni - 1)
    S_pool /= n - g
    M = (n - g) * np.linalg.slogdet(S_pool)[1] - logdet_sum
    u = (inv_sum - 1 / (n - g)) * (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (g - 1))
    C = (1 - u) * M
    dof = 0.5 * p * (p + 1) * (g - 1)
    return M, C, dof, stats.chi2.sf(C, dof)


def ellipse_xy(center, A, c2, n_pts=300):
    """Points on {x : (x - center)' A^-1 (x - center) = c2} for a 2x2 matrix A."""
    w, V = np.linalg.eigh(A)
    t = np.linspace(0, 2 * np.pi, n_pts)
    circ = np.vstack([np.cos(t), np.sin(t)])
    pts = V @ np.diag(np.sqrt(w * c2)) @ circ
    return center[0] + pts[0], center[1] + pts[1]


def manova_wb(df_in, group_col, vars_list, levels=None):
    """Within (W) and between (B) SSP matrices, Wilks' Lambda and Bartlett chi^2 (J&W 6.4)."""
    d = df_in[[group_col] + list(vars_list)].dropna()
    levels = levels or sorted(d[group_col].unique())
    X = d[vars_list].values
    grand = X.mean(0)
    p, g, n = len(vars_list), len(levels), len(d)
    W = np.zeros((p, p))
    B = np.zeros((p, p))
    means, sizes = {}, {}
    for lv in levels:
        Xi = d.loc[d[group_col] == lv, vars_list].values
        mi = Xi.mean(0)
        means[lv], sizes[lv] = mi, len(Xi)
        W += (Xi - mi).T @ (Xi - mi)
        B += len(Xi) * np.outer(mi - grand, mi - grand)
    lam = np.linalg.det(W) / np.linalg.det(B + W)
    bart = -(n - 1 - (p + g) / 2) * np.log(lam)
    dof = p * (g - 1)
    return dict(W=W, B=B, wilks=lam, bartlett=bart, df=dof, p=stats.chi2.sf(bart, dof),
                means=means, sizes=sizes, n=n, g=g, levels=levels)
