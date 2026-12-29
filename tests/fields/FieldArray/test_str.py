"""
Test FieldArray string formatting.
"""

import galois


def test_representation():
    GF = galois.GF(2**3)

    assert str(GF(1)) == "1"
    assert str(GF(0)) == "0"
    assert str(GF(5)) == "5"
    assert str(GF(2)) == "2"
    assert str(GF([1, 0, 5, 2])) == "[1 0 5 2]"

    GF.repr("poly")
    assert str(GF(1)) == "1"
    assert str(GF(0)) == "0"
    assert str(GF(5)) == "α^2 + 1"
    assert str(GF(2)) == "α"
    assert str(GF([1, 0, 5, 2])) == "[      1       0 α^2 + 1       α]"

    GF.repr("power")
    assert str(GF(1)) == "1"
    assert str(GF(0)) == "0"
    assert str(GF(5)) == "α^6"
    assert str(GF(2)) == "α"
    assert str(GF([1, 0, 5, 2])) == "[  1   0 α^6   α]"

    GF.repr()
    assert str(GF(1)) == "1"
    assert str(GF(0)) == "0"
    assert str(GF(5)) == "5"
    assert str(GF(2)) == "2"
    assert str(GF([1, 0, 5, 2])) == "[1 0 5 2]"
