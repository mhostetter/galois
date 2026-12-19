"""
Test ReedSolomon repr().
"""

import pytest

import galois


def test_exceptions():
    code = galois.ReedSolomon(15, 7)

    with pytest.raises(TypeError):
        code.__repr__(None)


def test_repr():
    rs = galois.ReedSolomon(15, 11)
    assert repr(rs) == "<Reed-Solomon Code: [15, 11, 5] over GF(2^4)>"
