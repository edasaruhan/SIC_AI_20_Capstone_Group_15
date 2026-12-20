"""Figures for the report "Data Preparation / Feature Engineering and Model Exploration".

    python -m modeling.report_figures      # after train_baselines, train_trees and train_mlp
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from modeling.cv import load_oof  # noqa: E402
from modeling.evaluate import auc_difference, plot_evaluation  # noqa: E402
from modeling.prepare import FIG, OUT, load_data  # noqa: E402

NAMES = {"logreg": "Logistic regression", "random_forest": "Random forest", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "mlp": "MLP (neural network)"}
SETS = {"C": ("ESCS only", "#a6a6a6"), "B": ("malleable only", "#00b894"),
        "A": ("all features", "#257de0")}


def plot_comparison(table, path):
    """One dot per model and feature set; the line is the range over the ten labels."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 3.9), constrained_layout=True)
    for i, model in enumerate(NAMES):
        for fs, (_, color) in SETS.items():
            r = table[(table.model == model) & (table.feature_set == fs)].iloc[0]
            ax.plot([r.roc_auc_min, r.roc_auc_max], [i, i], color=color, lw=3, alpha=0.45)
            ax.plot(r.roc_auc, i, "o", color=color, ms=8)
            ax.annotate(f"{r.roc_auc:.3f}", (r.roc_auc, i), xytext=(0, 8), ha="center",
                        textcoords="offset points", fontsize=9, color="#191919")
    for fs, (label, _) in SETS.items():
        x = table[table.feature_set == fs].roc_auc.mean()
        ax.text(x, -0.72, f"Set {fs}:\n{label}", ha="center", color="#191919", fontsize=9.5,
                fontweight="bold")
    ax.axvline(0.80, color="#666666", lw=0.9, ls="--")
    ax.text(0.803, len(NAMES) - 0.55, "target 0.80", ha="left", va="center", fontsize=8.5, color="#666666")
    ax.set(yticks=range(len(NAMES)), yticklabels=NAMES.values(), ylim=(len(NAMES) - 0.35, -1.45),
           xlim=(0.58, 0.88), xlabel="ROC-AUC on unseen schools (mean and range over ten labels)")
    ax.grid(axis="x", color="#e7e7e7")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    df = load_data("dev")
    table = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in
                       ("model_comparison.csv", "mlp_results.csv")])
    plot_comparison(table, os.path.join(FIG, "fig10_model_comparison.png"))
    t = table[(table.model == "xgboost") & (table.feature_set == "A")].threshold.iloc[0]
    plot_evaluation(load_oof("xgboost", "A"), df, t, "XGBoost, all features (set A), out-of-fold",
                    os.path.join(FIG, "fig11_xgboost_evaluation.png"))
    d = auc_difference(load_oof("xgboost", "A"), load_oof("mlp", "A"), df)
    print("XGBoost A minus MLP A:", {k: round(v, 3) for k, v in d.items()})


if __name__ == "__main__":
    main()
