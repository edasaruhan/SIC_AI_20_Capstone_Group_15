"""
ErkenDestek - Data Research: exploratory analysis of PISA 2022 Türkiye.

Reads the OECD PISA 2022 student (CY08MSP_STU_QQQ.SAV) and school
(CY08MSP_SCH_QQQ.SAV) questionnaire files, keeps Türkiye, and produces:
  * data/pisa2022_tur.parquet            (Türkiye subset, student + school vars)
  * outputs/eda_results.json             (all numbers quoted in the report)
  * outputs/*.csv                        (tables)
  * figures/*.png                        (charts)

Population estimates use the final student weight W_FSTUWT, standard errors use
the 80 Fay BRR replicate weights (k = 0.5) and, for anything that involves the
mathematics score, all 10 plausible values combined with Rubin's rules.

Usage:
    python analysis/eda_pisa2022_tur.py <folder with the two .SAV files>
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyreadstat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = sys.argv[1]
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")
DATA = os.path.join(ROOT, "data")
for d in (OUT, FIG, DATA):
    os.makedirs(d, exist_ok=True)

STU_PATH = glob.glob(os.path.join(RAW, "**", "CY08MSP_STU_QQQ.SAV"), recursive=True)[0]
SCH_PATH = glob.glob(os.path.join(RAW, "**", "CY08MSP_SCH_QQQ.SAV"), recursive=True)[0]

PV = [f"PV{i}MATH" for i in range(1, 11)]
RW = [f"W_FSTURWT{i}" for i in range(1, 81)]
W0 = "W_FSTUWT"
LEVEL2 = 420.07
# PISA 2022 mathematics proficiency cut-offs (lower bounds)
CUTS = [233.17, 295.47, 357.77, 420.07, 482.38, 544.68, 606.99, 669.30]
LEVEL_NAMES = ["Below 1c", "1c", "1b", "1a", "2", "3", "4", "5", "6"]

# Candidate features, grouped the way the project uses them.
NON_MALLEABLE = ["ESCS", "HISEI", "PAREDINT", "HOMEPOS", "ST004D01T", "ST001D01T",
                 "ISCEDP", "IMMIG", "REPEAT", "AGE"]
MALLEABLE_SCHOOL = ["DISCLIM", "TEACHSUP", "COGACRCO", "COGACMCO", "EXPOFA", "EXPO21ST",
                    "BELONG", "BULLIED", "FEELSAFE", "RELATST", "SCHRISK", "FAMCON"]
MALLEABLE_STUDENT = ["ANXMAT", "MATHEFF", "MATHEF21", "MATHPERS", "GROSAGR", "PERSEVAGR",
                     "CURIOAGR", "SKIPPING", "TARDYSD", "STUDYHMW", "MATHPREF", "MATHEASE",
                     "MATHMOT", "SDLEFF"]
OUT_OF_SCHOOL = ["FAMSUP", "WORKPAY", "WORKHOME", "ICTHOME", "ICTSCH", "ICTRES",
                 "EXERPRAC"]
SCHOOL_VARS = ["SC001Q01TA", "SC013Q01TA", "SCHLTYPE", "SCHSIZE", "STRATIO", "EDUSHORT",
               "STAFFSHORT", "NEGSCLIM", "STUBEHA", "TEACHBEHA", "MCLSIZE", "ABGMATH",
               "SCHSEL", "MACTIV"]

t0 = time.time()
_, smeta = pyreadstat.read_sav(STU_PATH, metadataonly=True)
avail = set(smeta.column_names)
stu_feats = [c for c in NON_MALLEABLE + MALLEABLE_SCHOOL + MALLEABLE_STUDENT + OUT_OF_SCHOOL
             if c in avail]
missing_feats = [c for c in NON_MALLEABLE + MALLEABLE_SCHOOL + MALLEABLE_STUDENT + OUT_OF_SCHOOL
                 if c not in avail]
print("student file:", smeta.number_rows, "rows x", smeta.number_columns, "cols")
print("candidate vars not in file:", missing_feats)

cols = ["CNT", "CNTSCHID", "CNTSTUID", "OECD", W0] + RW + PV + stu_feats
cols = [c for c in dict.fromkeys(cols) if c in avail]
stu, _ = pyreadstat.read_sav(STU_PATH, usecols=cols)
print(f"read student file in {time.time() - t0:.0f}s, shape {stu.shape}")

sch, schmeta = pyreadstat.read_sav(SCH_PATH, usecols=["CNT", "CNTSCHID"] + SCHOOL_VARS)

# ---------------------------------------------------------------- helpers
G, K = 80, 0.5
BRR_FACTOR = 1.0 / (G * (1 - K) ** 2)  # = 1/20


def wmat(df):
    return df[[W0] + RW].to_numpy(dtype=float)


def brr_mean(W, y):
    """Weighted mean for the full weight and the 80 replicates. y may contain NaN."""
    m = ~np.isnan(y)
    Wm, ym = W[m], y[m]
    return (Wm * ym[:, None]).sum(0) / Wm.sum(0)


def combine(thetas):
    """thetas: list over PVs of arrays [theta_full, theta_rep1..80]. Rubin + BRR."""
    T = np.array(thetas)
    est = T[:, 0].mean()
    samp = (BRR_FACTOR * ((T[:, 1:] - T[:, [0]]) ** 2).sum(1)).mean()
    if len(T) > 1:
        imp = T[:, 0].var(ddof=1)
        var = samp + (1 + 1 / len(T)) * imp
    else:
        var = samp
    return float(est), float(np.sqrt(var))


def pv_stat(df, fn):
    """fn(df, pv_column) -> array of 81 thetas."""
    return combine([fn(df, pv) for pv in PV])


def share_below(df, pv, cut=LEVEL2):
    y = (df[pv].to_numpy() < cut).astype(float)
    return brr_mean(wmat(df), y)


def mean_score(df, pv):
    return brr_mean(wmat(df), df[pv].to_numpy(dtype=float))


def wquantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return np.interp(q, c, x)


def wmean_sd(x, w):
    m = ~np.isnan(x)
    x, w = x[m], w[m]
    mu = np.average(x, weights=w)
    return mu, np.sqrt(np.average((x - mu) ** 2, weights=w))


def wcorr(x, y, w):
    m = ~(np.isnan(x) | np.isnan(y))
    x, y, w = x[m], y[m], w[m]
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))


R = {}  # everything that goes into the report

# ---------------------------------------------------------------- OECD comparison
stu["OECD"] = stu["OECD"].astype(float)
country_rows = []
for cnt, d in stu.groupby("CNT"):
    w = d[W0].to_numpy()
    below = np.mean([np.average(d[pv] < LEVEL2, weights=w) for pv in PV])
    mean = np.mean([np.average(d[pv], weights=w) for pv in PV])
    levels = np.mean([np.bincount(np.digitize(d[pv], CUTS), weights=w, minlength=9) / w.sum()
                      for pv in PV], axis=0)
    country_rows.append({"CNT": cnt, "OECD": int(d["OECD"].iloc[0]), "n": len(d),
                         "mean_math": mean, "share_below_L2": below,
                         **{f"lvl_{n}": v for n, v in zip(LEVEL_NAMES, levels)}})
countries = pd.DataFrame(country_rows).sort_values("mean_math", ascending=False)
countries.to_csv(os.path.join(OUT, "country_summary.csv"), index=False)
oecd = countries[countries.OECD == 1]
R["oecd_n_countries"] = int(len(oecd))
R["oecd_avg_mean_math"] = float(oecd.mean_math.mean())
R["oecd_avg_share_below_L2"] = float(oecd.share_below_L2.mean())
R["oecd_avg_levels"] = {n: float(oecd[f"lvl_{n}"].mean()) for n in LEVEL_NAMES}
R["all_n_countries"] = int(len(countries))
R["all_n_students"] = int(len(stu))
tur_row = countries[countries.CNT == "TUR"].iloc[0]
R["tur_rank_mean_all"] = int((countries.mean_math > tur_row.mean_math).sum() + 1)
R["tur_rank_mean_oecd"] = int((oecd.mean_math > tur_row.mean_math).sum() + 1)

# ---------------------------------------------------------------- Türkiye subset
tr = stu[stu.CNT == "TUR"].copy()
del stu
sch_tr = sch[sch.CNT == "TUR"].drop(columns="CNT")
tr = tr.merge(sch_tr, on="CNTSCHID", how="left")
tr.to_parquet(os.path.join(DATA, "pisa2022_tur.parquet"), index=False)

R["tur_n_students"] = int(len(tr))
R["tur_n_schools"] = int(tr.CNTSCHID.nunique())
R["tur_n_school_questionnaires"] = int(len(sch_tr))
R["tur_weighted_population"] = float(tr[W0].sum())
R["tur_n_columns_saved"] = int(tr.shape[1])
spc = tr.groupby("CNTSCHID").size()
R["students_per_school"] = {"min": int(spc.min()), "median": float(spc.median()),
                            "max": int(spc.max())}

R["tur_mean_math"], R["tur_mean_math_se"] = pv_stat(tr, mean_score)
R["tur_share_below_L2"], R["tur_share_below_L2_se"] = pv_stat(tr, share_below)
# mean & sd of the score (descriptives)
sds = [wmean_sd(tr[pv].to_numpy(), tr[W0].to_numpy())[1] for pv in PV]
R["tur_sd_math"] = float(np.mean(sds))
R["tur_unweighted_share_below_L2"] = float(np.mean([(tr[pv] < LEVEL2).mean() for pv in PV]))
# label instability across PVs: share of students whose label differs between PVs
lab = np.column_stack([(tr[pv] < LEVEL2).to_numpy() for pv in PV])
R["share_students_label_changes_across_pvs"] = float((lab.any(1) & ~lab.all(1)).mean())
R["share_students_always_below"] = float(lab.all(1).mean())
R["share_students_never_below"] = float((~lab.any(1)).mean())

# proficiency-level distribution with SE
lvl_rows = []
for i, name in enumerate(LEVEL_NAMES):
    lo = -np.inf if i == 0 else CUTS[i - 1]
    hi = np.inf if i == len(CUTS) else CUTS[i]

    def f(df, pv, lo=lo, hi=hi):
        y = ((df[pv] >= lo) & (df[pv] < hi)).astype(float).to_numpy()
        return brr_mean(wmat(df), y)
    est, se = pv_stat(tr, f)
    lvl_rows.append({"level": name, "tur_share": est, "tur_se": se,
                     "oecd_avg_share": R["oecd_avg_levels"][name]})
levels_df = pd.DataFrame(lvl_rows)
levels_df.to_csv(os.path.join(OUT, "proficiency_levels.csv"), index=False)
R["tur_share_top_L5plus"] = float(levels_df.tur_share.iloc[7:].sum())


# ---------------------------------------------------------------- subgroup risk
def label_of(col, v, meta_labels):
    return meta_labels.get(col, {}).get(v, str(v))


lab_stu = smeta.variable_value_labels
lab_sch = schmeta.variable_value_labels
w = tr[W0].to_numpy()
qs = wquantile(tr.ESCS.dropna().to_numpy(), tr.loc[tr.ESCS.notna(), W0].to_numpy(),
               [0.25, 0.5, 0.75])
tr["ESCS_Q"] = pd.cut(tr.ESCS, [-np.inf, *qs, np.inf],
                      labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
R["escs_quartile_cuts"] = [float(q) for q in qs]
tr["GENDER"] = tr.ST004D01T.map({1.0: "Female", 2.0: "Male"})
tr["LOCATION"] = tr.SC001Q01TA.map({1.0: "Village/rural", 2.0: "Small town", 3.0: "Town",
                                    4.0: "City", 5.0: "Large city", 6.0: "Megacity"})
tr["SECTOR"] = tr.SC013Q01TA.map({1.0: "Public", 2.0: "Private"})
tr["PROGRAMME"] = tr.ISCEDP.map(lambda v: label_of("ISCEDP", v, lab_stu) if pd.notna(v) else np.nan)
tr["GRADE"] = tr.ST001D01T.map(lambda v: f"Grade {int(v)}" if pd.notna(v) else np.nan)
R["iscedp_labels_present"] = {str(k): v for k, v in lab_stu.get("ISCEDP", {}).items()
                              if k in set(tr.ISCEDP.dropna().unique())}

sub_rows = []
for gcol in ["ESCS_Q", "GENDER", "LOCATION", "SECTOR", "PROGRAMME", "GRADE"]:
    for g, d in tr.groupby(gcol, observed=True):
        if len(d) < 30:
            continue
        est, se = pv_stat(d, share_below)
        mest, mse = pv_stat(d, mean_score)
        sub_rows.append({"grouping": gcol, "group": str(g), "n": len(d),
                         "pop_share": float(d[W0].sum() / w.sum()),
                         "share_below_L2": est, "se": se, "mean_math": mest, "mean_se": mse})
subs = pd.DataFrame(sub_rows)
subs.to_csv(os.path.join(OUT, "risk_by_subgroup.csv"), index=False)
print(subs.to_string())

# ---------------------------------------------------------------- missingness
feat_all = stu_feats + [c for c in SCHOOL_VARS if c in tr.columns]
miss = (tr[feat_all].isna().mean() * 100).sort_values(ascending=False)
miss.to_csv(os.path.join(OUT, "missingness.csv"), header=["pct_missing"])
R["missing_pct"] = {k: float(v) for k, v in miss.items()}
R["share_students_complete_core"] = None  # filled below

# ---------------------------------------------------------------- feature vs risk
from sklearn.metrics import roc_auc_score  # noqa: E402

num_feats = [c for c in feat_all if c not in ("ISCEDP", "SC001Q01TA", "SC013Q01TA",
                                                "SCHLTYPE", "ST004D01T", "IMMIG")]
rows = []
for c in num_feats:
    x = tr[c].to_numpy(dtype=float)
    ok = ~np.isnan(x)
    if ok.sum() < 200:
        continue
    r_score = np.mean([wcorr(x, tr[pv].to_numpy(dtype=float), w) for pv in PV])
    aucs, ds = [], []
    for pv in PV:
        y = (tr[pv].to_numpy() < LEVEL2).astype(int)
        aucs.append(roc_auc_score(y[ok], x[ok], sample_weight=w[ok]))
        m1, s1 = wmean_sd(x[y == 1], w[y == 1])
        m0, s0 = wmean_sd(x[y == 0], w[y == 0])
        ds.append((m1 - m0) / np.sqrt((s1 ** 2 + s0 ** 2) / 2))
    group = ("non-malleable" if c in NON_MALLEABLE else
             "malleable (school/class)" if c in MALLEABLE_SCHOOL else
             "malleable (student)" if c in MALLEABLE_STUDENT else
             "out-of-school" if c in OUT_OF_SCHOOL else "school-level")
    mu, sd = wmean_sd(x, w)
    rows.append({"feature": c, "label": smeta.column_names_to_labels.get(c) or
                 schmeta.column_names_to_labels.get(c), "group": group,
                 "pct_missing": float(miss.get(c, np.nan)), "w_mean": mu, "w_sd": sd,
                 "r_with_math": r_score, "cohens_d_atrisk_vs_not": float(np.mean(ds)),
                 "univariate_auc": float(np.mean(aucs))})
fv = pd.DataFrame(rows).sort_values("r_with_math", key=np.abs, ascending=False)
fv.to_csv(os.path.join(OUT, "feature_vs_risk.csv"), index=False)
print(fv[["feature", "group", "pct_missing", "r_with_math", "cohens_d_atrisk_vs_not",
          "univariate_auc"]].to_string())

# ---------------------------------------------------------------- clustering (ICC)
def icc_oneway(y, g):
    df = pd.DataFrame({"y": y, "g": g}).dropna()
    k = df.g.nunique()
    n = len(df)
    ni = df.groupby("g").size()
    grand = df.y.mean()
    msb = (ni * (df.groupby("g").y.mean() - grand) ** 2).sum() / (k - 1)
    msw = ((df.y - df.groupby("g").y.transform("mean")) ** 2).sum() / (n - k)
    n0 = (n - (ni ** 2).sum() / n) / (k - 1)
    s2b = max((msb - msw) / n0, 0)
    return s2b / (s2b + msw)


R["icc_math_score"] = float(np.mean([icc_oneway(tr[pv], tr.CNTSCHID) for pv in PV]))
R["icc_risk_label"] = float(np.mean([icc_oneway((tr[pv] < LEVEL2).astype(float), tr.CNTSCHID)
                                     for pv in PV]))
R["icc_escs"] = float(icc_oneway(tr.ESCS, tr.CNTSCHID))
school_risk = tr.groupby("CNTSCHID").apply(
    lambda d: np.mean([np.average(d[pv] < LEVEL2, weights=d[W0]) for pv in PV]),
    include_groups=False)
school_risk.to_csv(os.path.join(OUT, "school_risk_rates.csv"), header=["share_below_L2"])
R["school_risk_distribution"] = {
    "p10": float(school_risk.quantile(0.1)), "median": float(school_risk.median()),
    "p90": float(school_risk.quantile(0.9)),
    "share_schools_over_75pct": float((school_risk > 0.75).mean()),
    "share_schools_under_10pct": float((school_risk < 0.10).mean())}

# ---------------------------------------------------------------- feasibility check
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

tr["FEMALE"] = (tr.ST004D01T == 1).astype(float).where(tr.ST004D01T.notna())
tr["PRIVATE"] = (tr.SC013Q01TA == 2).astype(float).where(tr.SC013Q01TA.notna())
voc = {k for k, v in lab_stu.get("ISCEDP", {}).items() if "vocational" in str(v).lower()}
tr["VOCATIONAL"] = tr.ISCEDP.isin(voc).astype(float).where(tr.ISCEDP.notna())
R["vocational_iscedp_codes"] = sorted(float(v) for v in voc)

SET_C = ["ESCS"]
mall = [c for c in MALLEABLE_SCHOOL + MALLEABLE_STUDENT if c in tr.columns]
nonm = [c for c in ["ESCS", "HISEI", "PAREDINT", "HOMEPOS", "FEMALE", "ST001D01T",
                    "VOCATIONAL", "IMMIG", "REPEAT", "PRIVATE", "SC001Q01TA"] if c in tr.columns]
SET_B = mall
SET_A = nonm + mall + [c for c in OUT_OF_SCHOOL if c in tr.columns]
R["feature_sets"] = {"A": SET_A, "B": SET_B, "C": SET_C}

gkf = GroupKFold(n_splits=5)
feas = []
for set_name, feats in [("C: ESCS only", SET_C), ("B: malleable only", SET_B),
                        ("A: all", SET_A)]:
    X = tr[feats].to_numpy(dtype=float)
    for model_name in ["Logistic regression", "Hist. gradient boosting"]:
        aucs = []
        for pv in PV:
            y = (tr[pv] < LEVEL2).astype(int).to_numpy()
            p = np.zeros(len(y))
            for tri, tei in gkf.split(X, y, groups=tr.CNTSCHID):
                if model_name == "Logistic regression":
                    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                      LogisticRegression(max_iter=2000, class_weight="balanced"))
                else:
                    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                       max_leaf_nodes=15,
                                                       class_weight="balanced",
                                                       random_state=0)
                m.fit(X[tri], y[tri])
                p[tei] = m.predict_proba(X[tei])[:, 1]
            aucs.append(roc_auc_score(y, p))
        feas.append({"feature_set": set_name, "model": model_name, "n_features": len(feats),
                     "auc_mean": float(np.mean(aucs)), "auc_min": float(np.min(aucs)),
                     "auc_max": float(np.max(aucs))})
        print(feas[-1])
feas_df = pd.DataFrame(feas)
feas_df.to_csv(os.path.join(OUT, "feasibility_auc.csv"), index=False)
R["feasibility"] = feas

# random (non-grouped) split for comparison: shows the leakage effect
from sklearn.model_selection import StratifiedKFold  # noqa: E402
X = tr[SET_A].to_numpy(dtype=float)
y = (tr["PV1MATH"] < LEVEL2).astype(int).to_numpy()
p_rand, p_grp = np.zeros(len(y)), np.zeros(len(y))
for tri, tei in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                       class_weight="balanced", random_state=0).fit(X[tri], y[tri])
    p_rand[tei] = m.predict_proba(X[tei])[:, 1]
for tri, tei in gkf.split(X, y, groups=tr.CNTSCHID):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                       class_weight="balanced", random_state=0).fit(X[tri], y[tri])
    p_grp[tei] = m.predict_proba(X[tei])[:, 1]
R["leakage_check_pv1"] = {"random_kfold_auc": float(roc_auc_score(y, p_rand)),
                          "school_grouped_auc": float(roc_auc_score(y, p_grp))}

# correlation matrix of the key indices
key = [c for c in ["ESCS", "HOMEPOS", "MATHEFF", "ANXMAT", "MATHPERS", "GROSAGR", "BELONG",
                   "DISCLIM", "TEACHSUP", "COGACMCO", "EXPOFA", "BULLIED", "FEELSAFE",
                   "SKIPPING", "TARDYSD", "STUDYHMW", "FAMSUP", "ICTHOME"] if c in tr.columns]
corr = pd.DataFrame([[wcorr(tr[a].to_numpy(float), tr[b].to_numpy(float), w) for b in key]
                     for a in key], index=key, columns=key)
corr.to_csv(os.path.join(OUT, "correlations.csv"))
R["core_complete_share"] = float(tr[key].notna().all(1).mean())
R.pop("share_students_complete_core")

with open(os.path.join(OUT, "eda_results.json"), "w") as f:
    json.dump(R, f, indent=2, default=float)
tr.drop(columns=RW).to_parquet(os.path.join(DATA, "pisa2022_tur_analysis.parquet"), index=False)
print(json.dumps({k: v for k, v in R.items() if not isinstance(v, (dict, list))}, indent=2))
print(f"done in {time.time() - t0:.0f}s")
