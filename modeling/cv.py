"""T2 - School-grouped cross-validation shared by every model.

For each of the ten plausible-value labels a model is trained on four folds of schools and
predicts the fifth, so each student is scored by a model that never saw their school.
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from modeling.prepare import DATA, FEATURE_SETS, N_FOLDS, PV, W0, make_labels

N_JOBS = max(1, min(8, (os.cpu_count() or 2) - 1))     # capped: every worker needs its own memory
OOF_DIR = os.path.join(DATA, "oof")     # student-level predictions: private, never in git


def _fit_predict(make_model, weight_arg, X, y, w, train, val):
    w_train = w[train] / w[train].mean()                # mean 1, so regularization keeps its scale
    model = make_model()
    model.fit(X[train], y[train], **{weight_arg: w_train})
    return model.predict_proba(X[val])[:, 1]


def out_of_fold(make_model, feature_set, df, weight_arg="sample_weight", n_jobs=N_JOBS):
    """Out-of-fold risk probabilities, one column per plausible value (n x 10)."""
    X = df[FEATURE_SETS[feature_set]].to_numpy(dtype=float)
    Y, w, fold = make_labels(df), df[W0].to_numpy(), df["fold"].to_numpy()
    jobs = [(m, k) for m in range(len(PV)) for k in range(N_FOLDS)]
    preds = Parallel(n_jobs=n_jobs)(
        delayed(_fit_predict)(make_model, weight_arg, X, Y[:, m], w, fold != k, fold == k)
        for m, k in jobs)
    P = np.full(Y.shape, np.nan)
    for (m, k), p in zip(jobs, preds):
        P[fold == k, m] = p
    return P


def auc_summary(P, df):
    """Weighted ROC-AUC: mean and range over the ten labels, and spread over the folds."""
    Y, w, fold = make_labels(df), df[W0].to_numpy(), df["fold"].to_numpy()
    auc = [roc_auc_score(Y[:, m], P[:, m], sample_weight=w) for m in range(Y.shape[1])]
    by_fold = np.array([[roc_auc_score(Y[fold == k, m], P[fold == k, m], sample_weight=w[fold == k])
                         for k in range(N_FOLDS)] for m in range(Y.shape[1])])
    return {"auc_mean": np.mean(auc), "auc_min": np.min(auc), "auc_max": np.max(auc),
            "auc_fold_sd": by_fold.std(axis=1, ddof=1).mean()}


def save_oof(P, model, feature_set):
    os.makedirs(OOF_DIR, exist_ok=True)
    np.save(os.path.join(OOF_DIR, f"{model}__{feature_set}.npy"), P)


def load_oof(model, feature_set):
    return np.load(os.path.join(OOF_DIR, f"{model}__{feature_set}.npy"))


def run_models(models, feature_sets, df, n_jobs=N_JOBS):
    """models: {name: (factory, name of the fit argument that takes the weights)}"""
    rows = []
    for fs in feature_sets:
        for name, (factory, weight_arg) in models.items():
            P = out_of_fold(factory, fs, df, weight_arg, n_jobs)
            save_oof(P, name, fs)
            rows.append({"model": name, "feature_set": fs, "n_features": len(FEATURE_SETS[fs]),
                         **auc_summary(P, df)})
            r = rows[-1]
            print(f"{name:20s} {fs:10s} AUC {r['auc_mean']:.3f} "
                  f"[{r['auc_min']:.3f}-{r['auc_max']:.3f}]", flush=True)
    return pd.DataFrame(rows)
