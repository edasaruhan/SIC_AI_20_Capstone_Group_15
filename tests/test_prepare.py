import json
import os

import numpy as np

from modeling import prepare as pr


def test_feature_sets_match_the_concept_note():
    sizes = {k: len(v) for k, v in pr.FEATURE_SETS.items()}
    assert (sizes["A"], sizes["B"], sizes["C"]) == (44, 26, 1)
    assert all(len(set(v)) == len(v) for v in pr.FEATURE_SETS.values())
    with open(os.path.join(pr.OUT, "eda_results.json")) as f:
        eda = json.load(f)["feature_sets"]
    assert {k: set(pr.FEATURE_SETS[k]) for k in "ABC"} == {k: set(eda[k]) for k in "ABC"}


def test_labels_one_per_plausible_value(students):
    y = pr.make_labels(students)
    assert y.shape == (len(students), 10)
    assert (y[:, 3] == (students["PV4MATH"] < 420.07)).all()


def test_derived_features_keep_missing_values(students):
    d = pr.add_features(students)
    assert d.loc[:5, "FEMALE"].isna().all()
    assert set(d["VOCATIONAL"].unique()) == {0.0, 1.0}
    w = d.groupby("ESCS_Q")[pr.W0].sum() / d[pr.W0].sum()
    assert np.allclose(w, 0.25, atol=0.01)


def test_split_is_fixed_and_grouped(students):
    d = pr.add_features(students)
    s = pr.make_split(d)
    assert s["holdout"].sum() == 39 and len(s) == 196
    assert (s.loc[s.holdout, "fold"] == -1).all()
    assert set(s.loc[~s.holdout, "fold"]) == {0, 1, 2, 3, 4}
    assert s[pr.GROUP].is_unique                                    # a school has one place only
    shuffled = d.sample(frac=1, random_state=1)
    assert (pr.make_split(shuffled)["holdout"] == s["holdout"]).all()


def test_preprocessor_learns_from_training_data_only():
    train, new = np.array([[1.0], [3.0], [np.nan]]), np.array([[np.nan], [100.0]])
    pre = pr.make_preprocessor(scale=False).fit(train)
    assert pre.transform(new).tolist() == [[2.0, 1.0], [100.0, 0.0]]    # median 2 + missing flag
