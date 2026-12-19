"""
Tests for galois.ilog.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.ilog(9.0, 2)
    with pytest.raises(TypeError):
        galois.ilog(9, 2.0)

    with pytest.raises(ValueError):
        galois.ilog(0, 2)
    with pytest.raises(ValueError):
        galois.ilog(-9, 2)
    with pytest.raises(ValueError):
        galois.ilog(9, 1)


def test_known_values(ilog):
    X, B, Z = ilog["X"], ilog["B"], ilog["Z"]
    for x, b, z in zip(X, B, Z):
        assert galois.ilog(x, b) == z


def test_equal_base():
    assert galois.ilog(10, 10) == 1


@pytest.mark.parametrize("base, exponent", [(2, 100), (10, 25), (97, 8)])
def test_near_integer_powers(base, exponent):
    power = base**exponent
    assert galois.ilog(power - 1, base) == exponent - 1
    assert galois.ilog(power, base) == exponent
    assert galois.ilog(power + 1, base) == exponent
