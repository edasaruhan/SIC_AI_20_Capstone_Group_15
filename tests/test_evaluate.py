import numpy as np
import pytest

from modeling import evaluate as ev
from modeling.prepare import add_features, make_labels


def test_rates_by_hand():
    y, flag = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    r = ev.rates(y, flag, np.array([3.0, 1.0, 1.0, 1.0]))
    assert r["recall"] == pytest.approx(0.75)
    assert r["precision"] == pytest.approx(0.75)
    assert r["fpr"] == pytest.approx(0.5)
    assert r["f1"] == pytest.approx(0.75)
    assert r["flagged"] == pytest.approx(4 / 6)


def test_threshold_respects_recall(students):
    d = add_features(students)
    Y, w = make_labels(d), d["W_FSTUWT"].to_numpy()
    p = 1 / (1 + np.exp(d["ESCS"].to_numpy()))
    P = np.repeat(p[:, None], 10, axis=1)
    t = ev.choose_threshold(Y, P, w)
    assert np.mean([ev.rates(Y[:, m], P[:, m] >= t, w)["recall"] for m in range(10)]) >= 0.80
    with pytest.raises(ValueError):
        ev.choose_threshold(Y, np.zeros_like(P), w)


def test_brr_matches_formula(students):
    """With one label the error is sqrt(0.05 * sum of squared replicate differences)."""
    x = students["ESCS"].to_numpy()
    est, se = ev.brr_se(lambda m, w: np.average(x, weights=w), students, n_labels=1)
    W = students[["W_FSTUWT"] + ev.RW].to_numpy().T
    t = np.array([np.average(x, weights=w) for w in W])
    assert est == pytest.approx(t[0])
    assert se == pytest.approx(np.sqrt(0.05 * ((t[1:] - t[0]) ** 2).sum()))


def test_auc_difference(students):
    d = add_features(students)
    good = np.repeat(-d["ESCS"].to_numpy()[:, None], 10, axis=1)
    noise = np.random.default_rng(1).uniform(size=good.shape)
    assert ev.auc_difference(good, good, d)["auc_difference"] == 0
    assert ev.auc_difference(good, noise, d)["ci_low"] > 0


def test_fairness_finds_a_planted_gap(students):
    d = add_features(students)
    Y = make_labels(d).astype(float)
    P = Y * 0.9                                                     # perfect model ...
    P[(d["GENDER"] == "Male").to_numpy()] *= 0.1                    # ... that misses every boy
    tab = ev.fairness_table(P, d, 0.5)
    g = tab[tab.grouping == "GENDER"].set_index("group")
    assert g.loc["Female", "recall"] == 1 and g.loc["Male", "recall"] == 0
    gaps = ev.fairness_gaps(P, d, 0.5, tab).set_index(["grouping", "metric"])
    assert gaps.loc[("GENDER", "recall"), "gap"] == pytest.approx(1)
    assert gaps.loc[("GENDER", "recall"), "flag_over_0.05"]


def test_calibration_of_true_probabilities(students):
    d = add_features(students)
    share = make_labels(d).mean()
    P = np.random.default_rng(0).uniform(share - 1e-6, share + 1e-6, (len(d), 10))
    assert ev.calibration_error(ev.calibration_table(P, d)) < 0.05
