"""T6 - Deep-learning model: a multilayer perceptron on feature sets A, B and C.

    python -m modeling.train_mlp           # after modeling.prepare

A small check on set A first compares network size and regularization (architecture_check); the
chosen network is then trained on every set and all ten labels. The choice uses the same
cross-validation folds as the final table, so the MLP has a small advantage over the untuned models.
"""
import os
from functools import partial

import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from modeling.cv import auc_summary, out_of_fold, run_models
from modeling.evaluate import evaluate_saved
from modeling.prepare import OUT, SEED, load_data, make_preprocessor

# (hidden layers, L2 penalty). Early stopping is not used: scikit-learn would validate on random
# students from the training schools. The number of epochs is fixed and the penalty does the work.
CANDIDATES = [((16,), 1.0), ((32,), 0.3), ((32,), 1.0), ((32,), 3.0), ((32,), 10.0),
              ((64, 32), 1.0), ((64, 32), 10.0), ((128, 64), 10.0)]
EPOCHS = 60


def mlp(hidden, alpha):
    return Pipeline([("prep", make_preprocessor(scale=True)),
                     ("model", MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, activation="relu",
                                             solver="adam", learning_rate_init=1e-3, batch_size=128,
                                             max_iter=EPOCHS, tol=0.0, n_iter_no_change=EPOCHS,
                                             random_state=SEED))])


def architecture_check(df):
    rows = []
    for hidden, alpha in CANDIDATES:
        P = out_of_fold(partial(mlp, hidden, alpha), "A", df, "model__sample_weight")
        rows.append({"hidden_layers": "-".join(map(str, hidden)), "alpha": alpha,
                     **auc_summary(P, df)})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    # a fixed number of epochs always triggers scikit-learn's "maximum iterations" warning
    os.environ["PYTHONWARNINGS"] = "ignore:Stochastic Optimizer"
    df = load_data("dev")
    check = architecture_check(df)
    check.to_csv(os.path.join(OUT, "mlp_architecture_check.csv"), index=False, float_format="%.5f")
    hidden, alpha = CANDIDATES[int(check["auc_mean"].idxmax())]
    print("chosen:", hidden, alpha)
    auc = run_models({"mlp": (partial(mlp, hidden, alpha), "model__sample_weight")}, ["C", "B", "A"], df)
    table = evaluate_saved([("mlp", fs) for fs in ("C", "B", "A")], df)
    table = auc[["model", "feature_set", "n_features", "auc_fold_sd"]].merge(
        table, on=["model", "feature_set"])
    table.insert(2, "hidden_layers", "-".join(map(str, hidden)))
    table.insert(3, "alpha", alpha)
    table.to_csv(os.path.join(OUT, "mlp_results.csv"), index=False, float_format="%.5f")
    print(table.round(3).T.to_string())


if __name__ == "__main__":
    main()
