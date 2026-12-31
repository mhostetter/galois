"""
Test FieldArray representation and representation modes.
"""

import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**3)
    with pytest.raises(ValueError):
        GF.repr("invalid-display-type")


def test_representation():
    GF = galois.GF(2**3)

    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(5, order=2^3)"
    assert repr(GF(2)) == "GF(2, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([1, 0, 5, 2], order=2^3)"

    GF.repr("poly")
    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(α^2 + 1, order=2^3)"
    assert repr(GF(2)) == "GF(α, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([      1,       0, α^2 + 1,       α], order=2^3)"

    GF.repr("power")
    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(α^6, order=2^3)"
    assert repr(GF(2)) == "GF(α, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([  1,   0, α^6,   α], order=2^3)"

    GF.repr()
    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(5, order=2^3)"
    assert repr(GF(2)) == "GF(2, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([1, 0, 5, 2], order=2^3)"


def test_context_manager():
    GF = galois.GF(2**3)
    a = GF([1, 0, 5, 2])

    assert repr(a) == "GF([1, 0, 5, 2], order=2^3)"
    assert str(a) == "[1 0 5 2]"

    with GF.repr("poly"):
        assert repr(a) == "GF([      1,       0, α^2 + 1,       α], order=2^3)"
        assert str(a) == "[      1       0 α^2 + 1       α]"

    with GF.repr("power"):
        assert repr(a) == "GF([  1,   0, α^6,   α], order=2^3)"
        assert str(a) == "[  1   0 α^6   α]"

    assert repr(a) == "GF([1, 0, 5, 2], order=2^3)"
    assert str(a) == "[1 0 5 2]"


def test_context_manager_restores_after_exception():
    GF = galois.GF(2**3)
    with pytest.raises(RuntimeError):
        with GF.repr("poly"):
            assert GF.element_repr == "poly"
            raise RuntimeError
    assert GF.element_repr == "int"
