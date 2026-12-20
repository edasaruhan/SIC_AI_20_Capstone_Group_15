"""T2 - Preprocessing: ten risk labels, feature sets, imputation with missing flags,
and a fixed hold-out of 20% of the schools.

Run once after analysis/eda_pisa2022_tur.py:
    python -m modeling.prepare

Writes
  data/split.parquet           school -> hold-out / fold number (contains school IDs, so NOT in git)
  outputs/split_summary.json   aggregated description of the split + a checksum every member can compare
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT, FIG = (os.path.join(ROOT, d) for d in ("data", "outputs", "figures"))
PARQUET = os.path.join(DATA, "pisa2022_tur.parquet")
SPLIT = os.path.join(DATA, "split.parquet")

SEED = 42
N_FOLDS = 5
N_TEST_SCHOOLS = 39            # 20% of 196 schools
LEVEL2 = 420.07                # lower bound of PISA Level 2 in mathematics
PV = [f"PV{i}MATH" for i in range(1, 11)]
W0 = "W_FSTUWT"
RW = [f"W_FSTURWT{i}" for i in range(1, 81)]
GROUP = "CNTSCHID"

# ---------------------------------------------------------------- feature sets
BACKGROUND = ["ESCS", "HISEI", "PAREDINT", "HOMEPOS", "FEMALE", "ST001D01T", "VOCATIONAL",
              "IMMIG", "REPEAT", "PRIVATE", "SC001Q01TA"]
MALLEABLE = ["DISCLIM", "TEACHSUP", "COGACRCO", "COGACMCO", "EXPOFA", "EXPO21ST", "BELONG",
             "BULLIED", "FEELSAFE", "RELATST", "SCHRISK", "FAMCON",
             "ANXMAT", "MATHEFF", "MATHEF21", "MATHPERS", "GROSAGR", "PERSEVAGR", "CURIOAGR",
             "SKIPPING", "TARDYSD", "STUDYHMW", "MATHPREF", "MATHEASE", "MATHMOT", "SDLEFF"]
CONTEXT = ["FAMSUP", "WORKPAY", "WORKHOME", "ICTHOME", "ICTSCH", "ICTRES", "EXERPRAC"]


def _without(features, *drop):
    return [f for f in features if f not in drop]


FEATURE_SETS = {
    # the three sets that answer the project questions
    "C": ["ESCS"],
    "B": MALLEABLE,
    "A": BACKGROUND + MALLEABLE + CONTEXT,
}
# Sensitivity sets. "noproxy" drops the two variables that partly encode prior achievement;
# "clean" keeps ESCS but not its three components, and drops SDLEFF (24% missing).
FEATURE_SETS["A_noproxy"] = _without(FEATURE_SETS["A"], "VOCATIONAL", "FAMCON")
FEATURE_SETS["B_noproxy"] = _without(MALLEABLE, "FAMCON")
FEATURE_SETS["A_clean"] = _without(FEATURE_SETS["A"], "HISEI", "PAREDINT", "HOMEPOS", "SDLEFF")
FEATURE_SETS["B_clean"] = _without(MALLEABLE, "SDLEFF")


# ---------------------------------------------------------------- features and labels
def _flag(col, value):
    """1.0 / 0.0 indicator that stays missing where the original value is missing."""
    return (col == value).astype(float).where(col.notna())


def add_features(df):
    """Derive the model features that are not PISA variables themselves."""
    df = df.copy()
    df["FEMALE"] = _flag(df["ST004D01T"], 1)
    df["PRIVATE"] = _flag(df["SC013Q01TA"], 2)
    df["VOCATIONAL"] = _flag(df["ISCEDP"], 354)     # ISCED 354 = upper secondary, vocational
    # Groups used only to report fairness, never as model inputs
    x, w = df["ESCS"], df[W0]
    ok = x.notna()
    order = np.argsort(x[ok].to_numpy())
    cum = np.cumsum(w[ok].to_numpy()[order]) / w[ok].sum()
    cuts = np.interp([0.25, 0.5, 0.75], cum, x[ok].to_numpy()[order])
    df["ESCS_Q"] = pd.cut(x, [-np.inf, *cuts, np.inf], labels=["Q1", "Q2", "Q3", "Q4"]).astype(object)
    df["GENDER"] = df["FEMALE"].map({1.0: "Female", 0.0: "Male"})
    df["PROGRAMME"] = df["VOCATIONAL"].map({1.0: "Vocational", 0.0: "General"})
    return df


def make_labels(df):
    """One label per plausible value (n x 10). Plausible values are never averaged first."""
    return (df[PV].to_numpy(dtype=float) < LEVEL2).astype(int)


def make_preprocessor(scale=True):
    """Median imputation + missing-value flags (+ scaling). It is always the first part of a
    model pipeline, so medians, flags and scales are learned on the training folds only."""
    steps = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps)


# ---------------------------------------------------------------- split
def make_split(df, n_test=N_TEST_SCHOOLS, seed=SEED):
    """Assign every school to the hold-out set or to one of the five training folds."""
    y = make_labels(df)
    tmp = pd.DataFrame({GROUP: df[GROUP], "voc": (df["VOCATIONAL"] == 1).astype(float),
                        "risk": y.mean(1)})
    # rounding keeps ties with the median identical whatever the order of the rows
    schools = tmp.groupby(GROUP).mean().sort_index().round(9)
    # Strata: mostly vocational or not x low / high risk, so the hold-out resembles the rest
    is_voc = schools["voc"] >= 0.5
    med = schools.groupby(is_voc)["risk"].transform("median")
    strata = is_voc.astype(int).astype(str) + (schools["risk"] > med).astype(int).astype(str)
    _, test = train_test_split(schools.index.to_numpy(), test_size=n_test, stratify=strata,
                               random_state=seed)
    split = pd.DataFrame({GROUP: schools.index, "holdout": schools.index.isin(test), "fold": -1})

    # One set of folds for all models and all plausible values, so results are comparable.
    # The majority label is used only to balance the folds.
    dev = ~df[GROUP].isin(test).to_numpy()
    d = df.loc[dev, GROUP].to_numpy()
    major = (y[dev].mean(1) >= 0.5).astype(int)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(cv.split(d, major, groups=d)):
        split.loc[split[GROUP].isin(np.unique(d[val])), "fold"] = k
    return split


def split_checksum(split):
    s = split.sort_values(GROUP)
    text = ";".join(f"{int(g)},{int(h)},{int(f)}" for g, h, f in
                    zip(s[GROUP], s["holdout"], s["fold"]))
    return hashlib.sha256(text.encode()).hexdigest()


def load_data(part="dev"):
    """Return the prepared students. part: 'dev' (157 schools) or 'holdout' (39 schools, T9 only)."""
    df = add_features(pd.read_parquet(PARQUET))
    split = pd.read_parquet(SPLIT)
    df = df.merge(split, on=GROUP, how="left", validate="many_to_one")
    if part not in ("dev", "holdout"):
        raise ValueError("part must be 'dev' or 'holdout'")
    return df[df["holdout"] == (part == "holdout")].reset_index(drop=True)


def describe(df, mask):
    d, y = df[mask], make_labels(df[mask])
    w = d[W0].to_numpy()
    return {"schools": int(d[GROUP].nunique()), "students": int(len(d)),
            "share_below_L2": float(np.average(y.mean(1), weights=w)),
            "share_vocational": float(np.average(d["VOCATIONAL"] == 1, weights=w)),
            "mean_ESCS": float(np.average(d["ESCS"].fillna(d["ESCS"].mean()), weights=w))}


def main():
    df = add_features(pd.read_parquet(PARQUET))
    split = make_split(df)
    split.to_parquet(SPLIT, index=False)
    m = df.merge(split, on=GROUP, how="left", validate="many_to_one")
    summary = {"seed": SEED, "sha256": split_checksum(split),
               "n_features": {k: len(v) for k, v in FEATURE_SETS.items()},
               "development": describe(m, ~m["holdout"]), "holdout": describe(m, m["holdout"]),
               "folds": [describe(m, m["fold"] == k) for k in range(N_FOLDS)]}
    with open(os.path.join(OUT, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
