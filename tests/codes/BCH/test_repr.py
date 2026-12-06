"""
Test BCH repr().
"""

import pytest

import galois


def test_exceptions():
    code = galois.BCH(15, 7)

    with pytest.raises(TypeError):
        code.__repr__(None)


def test_repr():
    bch = galois.BCH(15, 7)
    assert repr(bch) == "<BCH Code: [15, 7, 5] over GF(2)>"
