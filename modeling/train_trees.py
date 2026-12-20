"""T5 - Tree models: random forest, XGBoost and LightGBM on feature sets A, B and C.

    python -m modeling.train_trees         # after modeling.prepare and modeling.train_baselines

The hyperparameters are sensible starting values for a small table, not tuned ones: the randomized
search is task T8. Every model keeps a minimum number of students per leaf, which limits overfitting
and the risk that a published model encodes single students.
"""
import os

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from modeling.cv import load_oof, run_models
from modeling.evaluate import auc_difference, evaluate_saved
from modeling.prepare import OUT, SEED, load_data, make_preprocessor


def random_forest():
    # Same imputation and missing flags as the baseline; trees do not need scaling
    return Pipeline([("prep", make_preprocessor(scale=False)),
                     ("model", RandomForestClassifier(n_estimators=500, min_samples_leaf=10,
                                                      max_features="sqrt", n_jobs=1,
                                                      random_state=SEED))])


def xgboost():
    # Missing values are passed as they are: each split learns where to send them
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=10,
                         subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                         eval_metric="logloss", n_jobs=1, random_state=SEED)


def lightgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          deterministic=True, force_row_wise=True, n_jobs=1, random_state=SEED,
                          verbose=-1)


MODELS = {"random_forest": (random_forest, "model__sample_weight"),
          "xgboost": (xgboost, "sample_weight"),
          "lightgbm": (lightgbm, "sample_weight")}


def main():
    df = load_data("dev")
    auc = run_models(MODELS, ["C", "B", "A"], df)
    # the effect of the proxy and overlapping variables, with the two boosted models
    boosted = {k: MODELS[k] for k in ("xgboost", "lightgbm")}
    sens = run_models(boosted, ["A_noproxy", "B_noproxy", "A_clean", "B_clean"], df)
    pd.concat([auc, sens]).to_csv(os.path.join(OUT, "tree_auc.csv"), index=False, float_format="%.5f")

    names = ["logreg", *MODELS]
    table = evaluate_saved([(m, fs) for fs in ("C", "B", "A") for m in names], df)
    table.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False, float_format="%.5f")
    print(table[["model", "feature_set", "roc_auc", "roc_auc_se", "pr_auc", "brier", "threshold",
                 "recall", "precision", "f1", "fpr"]].round(3).to_string(index=False))

    # are the differences larger than the sampling and label uncertainty?
    pairs = [(("xgboost", "A"), ("logreg", "A")), (("xgboost", "A"), ("lightgbm", "A")),
             (("xgboost", "A"), ("random_forest", "A")), (("xgboost", "B"), ("logreg", "B")),
             (("xgboost", "B"), ("logreg", "C")), (("xgboost", "A"), ("xgboost", "B")),
             (("xgboost", "A"), ("xgboost", "A_noproxy")), (("xgboost", "B"), ("xgboost", "B_noproxy"))]
    diff = pd.DataFrame([{"first": " ".join(a), "second": " ".join(b),
                          **auc_difference(load_oof(*a), load_oof(*b), df)} for a, b in pairs])
    diff.to_csv(os.path.join(OUT, "model_differences.csv"), index=False, float_format="%.5f")
    print(diff.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
