"""
Provide test vectors and code instances for ReedSolomon tests.
"""

from pathlib import Path

import pytest

import galois

from .._helpers import get_filenames, read_pickle

VECTOR_DIR = Path(__file__).parent / "test_vectors"


@pytest.fixture(scope="session", params=get_filenames(VECTOR_DIR))
def reed_solomon_codes(request):
    file = (VECTOR_DIR / request.param).with_suffix(".pkl")
    dict_ = read_pickle(file)

    n = dict_["n"]
    k = dict_["k"]
    d = dict_["d"]
    GF = galois.GF(dict_["q"])
    alpha = dict_["alpha"]
    c = dict_["c"]
    systematic = dict_["is_systematic"]

    code = galois.ReedSolomon(n, k, d=d, field=GF, alpha=alpha, c=c, systematic=systematic)
    dict_["code"] = code

    return dict_
