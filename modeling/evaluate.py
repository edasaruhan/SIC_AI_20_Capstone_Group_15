"""T7 - Reusable evaluation and fairness code, tested here on the logistic-regression baselines.

    python -m modeling.evaluate          # after modeling.train_baselines

All metrics are weighted with the final student weight and computed separately for each of the ten
plausible-value labels; tables give the mean and the range. Standard errors combine the 80 Fay
replicate weights with the variance between plausible values (Rubin's rules).
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate, true_positive_rate
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from modeling.cv import load_oof
from modeling.prepare import FIG, OUT, RW, W0, load_data, make_labels

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MIN_RECALL = 0.80
MAX_RECALL_GAP = 0.05
FAIRNESS_GROUPS = ["GENDER", "ESCS_Q", "PROGRAMME"]
BRR_FACTOR = 1 / (80 * (1 - 0.5) ** 2)
BLUE, ORANGE, INK2, GRID = "#257de0", "#f47230", "#666666", "#e7e7e7"


# ---------------------------------------------------------------- threshold and metrics
def confusion(y, flag, w):
    """Weighted confusion matrix as shares of all students: TN, FP, FN, TP."""
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    return np.array([w[~y & ~flag].sum(), w[~y & flag].sum(),
                     w[y & ~flag].sum(), w[y & flag].sum()]) / w.sum()


def rates(y, flag, w):
    tn, fp, fn, tp = confusion(y, flag, w)
    return {"recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / (fp + tn), "flagged": tp + fp}


def choose_threshold(Y, P, w, min_recall=MIN_RECALL, grid=np.arange(0.05, 0.951, 0.005)):
    """Highest mean F1 among thresholds whose mean recall over the ten labels is >= min_recall."""
    best, best_f1 = None, -1.0
    for t in grid:
        r = [rates(Y[:, m], P[:, m] >= t, w) for m in range(Y.shape[1])]
        if np.mean([x["recall"] for x in r]) >= min_recall:
            f1 = np.mean([x["f1"] for x in r])
            if f1 > best_f1:
                best, best_f1 = float(t), f1
    if best is None:
        raise ValueError("no threshold reaches the required recall")
    return round(best, 3)


def all_metrics(Y, P, w, threshold):
    """One row per plausible value."""
    rows = []
    for m in range(Y.shape[1]):
        y, p = Y[:, m], P[:, m]
        rows.append({"roc_auc": roc_auc_score(y, p, sample_weight=w),
                     "pr_auc": average_precision_score(y, p, sample_weight=w),
                     "brier": brier_score_loss(y, p, sample_weight=w),
                     **rates(y, p >= threshold, w)})
    return pd.DataFrame(rows)


def brr_se(stat, df, n_labels=10):
    """stat(m, w) -> number, for label m and weight vector w. Returns (estimate, standard error).

    The model is kept fixed, so the error covers the sampling of students and schools and the
    uncertainty of the labels, not the variation from re-training.
    """
    W = df[[W0] + RW].to_numpy(dtype=float).T
    T = np.array([[stat(m, w) for w in W] for m in range(n_labels)])
    sampling = (BRR_FACTOR * ((T[:, 1:] - T[:, [0]]) ** 2).sum(1)).mean()
    between = T[:, 0].var(ddof=1) if n_labels > 1 else 0.0
    return float(T[:, 0].mean()), float(np.sqrt(sampling + (1 + 1 / n_labels) * between))


def evaluate(P, df, threshold=None, with_se=False):
    """Summary of one model: {metric: mean, metric_min, metric_max} at its threshold."""
    Y, w = make_labels(df), df[W0].to_numpy()
    t = choose_threshold(Y, P, w) if threshold is None else threshold
    M = all_metrics(Y, P, w, t)
    out = {"threshold": t}
    for c in M:
        out[c] = M[c].mean()
        if c in ("roc_auc", "recall", "f1"):
            out[f"{c}_min"], out[f"{c}_max"] = M[c].min(), M[c].max()
    if with_se:
        _, out["roc_auc_se"] = brr_se(
            lambda m, ww: roc_auc_score(Y[:, m], P[:, m], sample_weight=ww), df)
    return out


def auc_difference(P1, P2, df):
    """AUC of model 1 minus model 2 on the same students, with a 95% confidence interval."""
    Y = make_labels(df)
    est, se = brr_se(lambda m, w: (roc_auc_score(Y[:, m], P1[:, m], sample_weight=w)
                                   - roc_auc_score(Y[:, m], P2[:, m], sample_weight=w)), df)
    return {"auc_difference": est, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se}


# ---------------------------------------------------------------- calibration
def calibration_table(P, df, n_bins=10):
    """Predicted vs observed risk in bins with equal numbers of predictions, all labels pooled."""
    Y, w = make_labels(df), df[W0].to_numpy()
    d = pd.DataFrame({"p": P.ravel(), "y": Y.ravel(), "w": np.repeat(w, Y.shape[1])})
    d["bin"] = pd.qcut(d["p"], n_bins, labels=False, duplicates="drop")
    d["wp"], d["wy"] = d.w * d.p, d.w * d.y
    g = d.groupby("bin")[["w", "wp", "wy"]].sum()
    return pd.DataFrame({"predicted": g.wp / g.w, "observed": g.wy / g.w,
                         "share": g.w / g.w.sum()}).reset_index()


def calibration_error(table):
    return float((table.share * (table.predicted - table.observed).abs()).sum())


# ---------------------------------------------------------------- fairness
def fairness_table(P, df, threshold, groups=FAIRNESS_GROUPS):
    """Recall, false-positive rate, flag rate and calibration by group (mean over ten labels)."""
    Y, w = make_labels(df), df[W0].to_numpy()
    fns = {"recall": true_positive_rate, "fpr": false_positive_rate, "flagged": selection_rate}
    rows = []
    for g in groups:
        ok = df[g].notna().to_numpy()
        s = df.loc[ok, g].astype(str).to_numpy()
        frames = [MetricFrame(metrics=fns, y_true=Y[ok, m], y_pred=(P[ok, m] >= threshold).astype(int),
                              sensitive_features=s,
                              sample_params={k: {"sample_weight": w[ok]} for k in fns}).by_group
                  for m in range(Y.shape[1])]
        mean = sum(f.astype(float) for f in frames) / len(frames)
        for level in mean.index:
            i = (df[g] == level).to_numpy()
            rows.append({"grouping": g, "group": level, "n": int(i.sum()),
                         "observed_risk": np.average(Y[i].mean(1), weights=w[i]),
                         "mean_predicted": np.average(P[i].mean(1), weights=w[i]),
                         **mean.loc[level].to_dict()})
    return pd.DataFrame(rows)


def fairness_gaps(P, df, threshold, table=None):
    """Largest recall and false-positive-rate gap per grouping, with a 95% confidence interval.

    The two groups compared are the highest and the lowest in the main estimate.
    """
    Y = make_labels(df)
    table = fairness_table(P, df, threshold) if table is None else table
    rows = []
    for g, d in table.groupby("grouping", sort=False):
        for metric, positives in (("recall", 1), ("fpr", 0)):
            hi, lo = d.loc[d[metric].idxmax(), "group"], d.loc[d[metric].idxmin(), "group"]
            in_hi, in_lo = (df[g] == hi).to_numpy(), (df[g] == lo).to_numpy()

            def gap(m, w, in_hi=in_hi, in_lo=in_lo, positives=positives):
                base, flag = Y[:, m] == positives, P[:, m] >= threshold
                return (w[in_hi & base & flag].sum() / w[in_hi & base].sum()
                        - w[in_lo & base & flag].sum() / w[in_lo & base].sum())
            est, se = brr_se(gap, df)
            rows.append({"grouping": g, "metric": metric, "highest": hi, "lowest": lo, "gap": est,
                         "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
                         "flag_over_0.05": bool(metric == "recall" and est > MAX_RECALL_GAP)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def plot_evaluation(P, df, threshold, title, path):
    """ROC curve, confusion matrix and calibration curve side by side."""
    Y, w = make_labels(df), df[W0].to_numpy()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
                         "axes.titleweight": "bold"})
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.1), constrained_layout=True)
    grid = np.linspace(0, 1, 201)
    curves = []
    for m in range(Y.shape[1]):
        fpr, tpr, _ = roc_curve(Y[:, m], P[:, m], sample_weight=w)
        curves.append(np.interp(grid, fpr, tpr))
        ax[0].plot(fpr, tpr, color=BLUE, alpha=0.18, lw=0.8)
    M = all_metrics(Y, P, w, threshold)
    ax[0].plot(grid, np.mean(curves, axis=0), color=BLUE, lw=2, label="Mean of ten labels")
    ax[0].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--", label="No skill")
    ax[0].scatter(M.fpr.mean(), M.recall.mean(), color=ORANGE, zorder=5,
                  label=f"Threshold {threshold:.3f}")
    ax[0].set(xlabel="False-positive rate", ylabel="Recall (true-positive rate)",
              title=f"ROC curve (AUC {M.roc_auc.mean():.3f})")
    ax[0].legend(frameon=False, loc="lower right", fontsize=9)

    C = np.mean([confusion(Y[:, m], P[:, m] >= threshold, w) for m in range(Y.shape[1])], axis=0)
    C = C.reshape(2, 2) * 100
    ax[1].imshow(C, cmap="Blues", vmin=0, vmax=70)
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, f"{C[i, j]:.1f}%", ha="center", va="center", fontsize=14,
                       color="white" if C[i, j] > 40 else "#191919")
    ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not flagged", "Flagged"],
              yticklabels=["Level 2+", "Below\nLevel 2"], xlabel="Model", ylabel="PISA label",
              title="Confusion matrix (% of students)")

    cal = calibration_table(P, df)
    ax[2].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--", label="Perfect calibration")
    ax[2].plot(cal.predicted, cal.observed, "o-", color=BLUE, lw=2, ms=5, label="Model")
    ax[2].set(xlabel="Predicted risk", ylabel="Observed share below Level 2",
              title=f"Calibration (Brier {M.brier.mean():.3f})")
    ax[2].legend(frameon=False, loc="upper left", fontsize=9)
    for a in (ax[0], ax[2]):
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, x=0.005, ha="left", fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate_saved(models, df, with_se=True):
    """models: list of (model name, feature set) with saved out-of-fold predictions."""
    return pd.DataFrame([{"model": m, "feature_set": fs, **evaluate(load_oof(m, fs), df, None, with_se)}
                         for m, fs in models])


def main():
    df = load_data("dev")
    res = evaluate_saved([("logreg", s) for s in ("C", "B", "A")], df)
    res.to_csv(os.path.join(OUT, "evaluation_baselines.csv"), index=False, float_format="%.5f")
    print(res.round(3).T.to_string())

    P = load_oof("logreg", "A")
    t = float(res.loc[res.feature_set == "A", "threshold"].iloc[0])
    fair = fairness_table(P, df, t)
    gaps = fairness_gaps(P, df, t, fair)
    fair.to_csv(os.path.join(OUT, "fairness_baseline_groups.csv"), index=False, float_format="%.5f")
    gaps.to_csv(os.path.join(OUT, "fairness_baseline_gaps.csv"), index=False, float_format="%.5f")
    print(fair.round(3).to_string(), gaps.round(3).to_string(), sep="\n")
    cal = calibration_table(P, df)
    cal.to_csv(os.path.join(OUT, "calibration_baseline.csv"), index=False, float_format="%.5f")
    print("calibration error:", round(calibration_error(cal), 4))
    plot_evaluation(P, df, t, "Logistic regression, all features (set A), out-of-fold",
                    os.path.join(FIG, "fig9_baseline_evaluation.png"))


if __name__ == "__main__":
    main()
