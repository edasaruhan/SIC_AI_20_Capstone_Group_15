import importlib.util
import os

import pytest

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools",
                    "check_microdata.py")
spec = importlib.util.spec_from_file_location("check_microdata", PATH)
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


@pytest.mark.parametrize("path, content", [
    ("data/anything.txt", b""), ("outputs/sub.parquet", b""), ("raw/CY08MSP_STU_QQQ.SAV", b""),
    ("outputs/x.csv", b"CNTSCHID,risk\n1,0.2\n"), ("nb.ipynb", b'{"PV1MATH": 431.2}'),
    ("outputs/schools.csv", b"school,risk\n79200012,0.31\n"),
    ("outputs/long.csv", b"0.1\n" * 3000)])
def test_blocks_microdata(path, content):
    assert cm.problem(path, lambda: content)


@pytest.mark.parametrize("path, content", [
    ("outputs/risk_by_subgroup.csv", b"group,n,share\nFemale,3600,0.394\n"),
    ("modeling/prepare.py", b"GROUP = 'CNTSCHID'"), ("figures/fig1.png", b"\x89PNG"),
    ("outputs/r.json", b'{"x": 0.79212345678}')])
def test_allows_code_and_aggregates(path, content):
    assert cm.problem(path, lambda: content) is None
