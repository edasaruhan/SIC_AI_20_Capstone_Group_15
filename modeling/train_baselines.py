"""T4 - Baselines: logistic regression on all ten labels.

    python -m modeling.train_baselines     # after modeling.prepare

Sets A and C are the planned baselines. Set B is added so that the comparison table with the tree
models and the MLP has no gap. The sensitivity sets repeat A and B without the two proxy variables,
and without overlapping (HISEI, PAREDINT, HOMEPOS) or mostly incomplete (SDLEFF) variables.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from modeling.cv import run_models
from modeling.prepare import FEATURE_SETS, OUT, W0, load_data, make_labels, make_preprocessor


def logistic_regression():
    # L2 penalty with the default strength (alpha = 1). No class weights: they would distort the
    # probabilities, and the recall target is reached through the decision threshold instead.
    return Pipeline([("prep", make_preprocessor(scale=True)),
                     ("model", LogisticRegression(alpha=1.0, max_iter=2000))])


def coefficients(df, feature_set="A"):
    """Standardized coefficients, refitted on all development schools, mean and range over labels."""
    X, Y, w = df[FEATURE_SETS[feature_set]], make_labels(df), df[W0] / df[W0].mean()
    C = []
    for m in range(Y.shape[1]):
        pipe = logistic_regression().fit(X, Y[:, m], model__sample_weight=w)
        names = pipe[0].get_feature_names_out()
        C.append(pipe[-1].coef_[0])
    C = np.array(C)
    out = pd.DataFrame({"feature": names, "coef_mean": C.mean(0), "coef_min": C.min(0),
                        "coef_max": C.max(0)})
    out["same_sign_in_all_labels"] = (np.sign(C) == np.sign(C[0])).all(0)
    return out.sort_values("coef_mean", key=np.abs, ascending=False)


def main():
    df = load_data("dev")
    models = {"logreg": (logistic_regression, "model__sample_weight")}
    res = run_models(models, ["C", "B", "A", "A_noproxy", "B_noproxy", "A_clean", "B_clean"], df)
    res.to_csv(os.path.join(OUT, "baseline_auc.csv"), index=False, float_format="%.5f")
    coef = coefficients(df)
    coef.to_csv(os.path.join(OUT, "baseline_coefficients.csv"), index=False, float_format="%.5f")
    print(coef.head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
