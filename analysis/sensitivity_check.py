"""Sensitivity checks for the preliminary signal check (run after eda_pisa2022_tur.py).

* B without FAMCON (familiarity with maths concepts may act as a proxy for knowledge)
* A without programme type / school sector (they partly encode prior achievement)
* share of the at-risk population that is in vocational programmes / lowest ESCS quartile
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tr = pd.read_parquet(os.path.join(ROOT, "data", "pisa2022_tur_analysis.parquet"))
R = json.load(open(os.path.join(ROOT, "outputs", "eda_results.json")))
PV = [f"PV{i}MATH" for i in range(1, 11)]
LEVEL2 = 420.07
A, B = R["feature_sets"]["A"], R["feature_sets"]["B"]

variants = {
    "B: malleable only": B,
    "B without FAMCON": [c for c in B if c != "FAMCON"],
    "B without FAMCON and self-efficacy": [c for c in B if c not in ("FAMCON", "MATHEFF", "MATHEF21")],
    "A: all": A,
    "A without programme type and sector": [c for c in A if c not in ("VOCATIONAL", "PRIVATE")],
}
rows = []
gkf = GroupKFold(n_splits=5)
for name, feats in variants.items():
    X = tr[feats].to_numpy(dtype=float)
    aucs = []
    for pv in PV:
        y = (tr[pv] < LEVEL2).astype(int).to_numpy()
        p = np.zeros(len(y))
        for a, b in gkf.split(X, y, groups=tr.CNTSCHID):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                               class_weight="balanced", random_state=0)
            p[b] = m.fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        aucs.append(roc_auc_score(y, p))
    rows.append({"variant": name, "n_features": len(feats), "auc_mean": np.mean(aucs),
                 "auc_min": np.min(aucs), "auc_max": np.max(aucs)})
    print(rows[-1])
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "outputs", "sensitivity_auc.csv"), index=False)

# composition of the at-risk population (weighted, averaged over PVs)
w = tr["W_FSTUWT"].to_numpy()
comp = {}
for col, val, label in [("VOCATIONAL", 1.0, "vocational programme"),
                        ("ESCS_Q", "Q1 (lowest)", "lowest ESCS quartile")]:
    shares = []
    for pv in PV:
        risk = (tr[pv] < LEVEL2).to_numpy()
        grp = (tr[col] == val).to_numpy()
        shares.append((w * risk * grp).sum() / (w * risk).sum())
    comp[label] = float(np.mean(shares))
print("share of at-risk students who are in:", comp)
R["at_risk_composition"] = comp
R["sensitivity"] = rows
json.dump(R, open(os.path.join(ROOT, "outputs", "eda_results.json"), "w"), indent=2, default=float)
