"""Synthetic students, so the tests run without PISA data."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modeling.prepare import BACKGROUND, CONTEXT, GROUP, MALLEABLE, PV, RW, W0  # noqa: E402


@pytest.fixture(scope="session")
def students():
    rng = np.random.default_rng(0)
    n_schools, per_school = 196, 12
    n = n_schools * per_school
    school = np.repeat(np.arange(1, n_schools + 1), per_school)
    derived = {"FEMALE", "PRIVATE", "VOCATIONAL"}
    df = pd.DataFrame({c: rng.normal(size=n) for c in BACKGROUND + MALLEABLE + CONTEXT
                       if c not in derived})
    df[GROUP] = school
    df["ST004D01T"] = rng.integers(1, 3, n).astype(float)
    df["SC013Q01TA"] = np.where(school % 8 == 0, 2.0, 1.0)
    df["ISCEDP"] = np.where(school % 4 == 0, 354.0, 344.0)
    ability = 450 + 40 * df["ESCS"] - 50 * (df["ISCEDP"] == 354) + rng.normal(0, 60, n)
    df = df.assign(**{p: ability + rng.normal(0, 25, n) for p in PV})
    df[W0] = rng.uniform(50, 200, n)
    df = df.assign(**{r: df[W0] * rng.choice([0.5, 1.5], n_schools)[school - 1] for r in RW})
    df.loc[rng.choice(n, 100, replace=False), "ANXMAT"] = np.nan
    df.loc[:5, "ST004D01T"] = np.nan
    return df.copy()
