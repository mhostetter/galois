"""
Tests for galois.iroot.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.iroot(9.0, 3)
    with pytest.raises(TypeError):
        galois.iroot(9, 3.0)

    with pytest.raises(ValueError):
        galois.iroot(-9, 3)
    with pytest.raises(ValueError):
        galois.iroot(9, 0)
    with pytest.raises(ValueError):
        galois.iroot(9, -1)


def test_known_values(iroot):
    X, R, Z = iroot["X"], iroot["R"], iroot["Z"]
    for x, r, z in zip(X, R, Z):
        assert galois.iroot(x, r) == z


def test_identity_and_zero():
    assert galois.iroot(10, 1) == 10
    assert galois.iroot(0, 2) == 0


@pytest.mark.parametrize("base, exponent", [(2, 100), (10**12 + 39, 3)])
def test_near_perfect_powers(base, exponent):
    power = base**exponent
    assert galois.iroot(power - 1, exponent) == base - 1
    assert galois.iroot(power, exponent) == base
    assert galois.iroot(power + 1, exponent) == base
