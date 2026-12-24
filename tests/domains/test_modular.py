"""
Exercise integer residue kernels without field configuration or lookup tables.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from galois._domains import _calculate, _modular
from galois._domains._kernel import ScalarKernel


def _domain(n):
    return SimpleNamespace(characteristic=n, _calculate_kernel_cache={}, _lookup_kernel_cache={})


@pytest.mark.parametrize("n", [2, 3, 7, 8, 12, 15, 16, 25])
@pytest.mark.parametrize("mode", ["python-calculate", "jit-calculate"])
def test_residues(n, mode):
    domain = _domain(n)
    add = ScalarKernel(domain, arity=2, calculate=_modular.add).resolve(mode)
    negative = ScalarKernel(domain, arity=1, calculate=_modular.negative).resolve(mode)
    subtract = ScalarKernel(domain, arity=2, calculate=_modular.subtract).resolve(mode)
    multiply = ScalarKernel(domain, arity=2, calculate=_modular.multiply).resolve(mode)
    reciprocal = ScalarKernel(domain, arity=1, calculate=_modular.reciprocal).resolve(mode)

    for a in range(n):
        assert negative(a) == -a % n
        for b in range(n):
            assert add(a, b) == (a + b) % n
            assert subtract(a, b) == (a - b) % n
            assert multiply(a, b) == a * b % n

        if math.gcd(a, n) == 1:
            inverse = reciprocal(a)
            assert 0 <= inverse < n
            assert a * inverse % n == 1
        else:
            with pytest.raises(
                ZeroDivisionError, match=f"not invertible modulo {n}" if a else f"inverse of 0 modulo {n}"
            ):
                reciprocal(a)


def test_large_residues():
    n = 2**100
    domain = _domain(n)
    multiply = ScalarKernel(domain, arity=2, calculate=_modular.multiply).resolve("python-calculate")
    reciprocal = ScalarKernel(domain, arity=1, calculate=_modular.reciprocal).resolve("python-calculate")
    assert multiply(n - 3, n - 5) == 15
    assert (n - 3) * reciprocal(n - 3) % n == 1
    with pytest.raises(ZeroDivisionError):
        reciprocal(n - 2)


@pytest.mark.parametrize("mode", ["python-calculate", "jit-calculate"])
def test_composition(mode):
    domain = _domain(12)
    domain._multiply = SimpleNamespace(kernel=ScalarKernel(domain, arity=2, calculate=_modular.multiply))
    domain._reciprocal = SimpleNamespace(kernel=ScalarKernel(domain, arity=1, calculate=_modular.reciprocal))
    domain._positive_power = ScalarKernel(domain, arity=2, calculate=_calculate.positive_power_square_and_multiply)
    divide = ScalarKernel(domain, arity=2, calculate=_calculate.divide).resolve(mode)
    power = ScalarKernel(domain, arity=2, calculate=_calculate.power_square_and_multiply).resolve(mode)

    assert divide(2, 5) == 10
    assert divide(0, 5) == 0
    assert power(5, -3) == 5
    assert power(2, 3) == 8
    assert power(0, 0) == 1
    assert power(0, 3) == 0
    for a in (0, 6):
        with pytest.raises(ZeroDivisionError):
            divide(0, a)
        with pytest.raises(ZeroDivisionError):
            divide(1, a)
        with pytest.raises(ZeroDivisionError):
            power(a, -1)

    units = np.array([5, 11, 7])
    nonunits = np.array([5, 6, 7])
    exponents = np.array([-1, -1, -1])
    for numerator in (np.array([1, 1, 1]), np.array([0, 0, 0])):
        np.testing.assert_array_equal(divide(numerator, units), numerator * units)
        with pytest.raises(ZeroDivisionError):
            divide(numerator, nonunits)
    np.testing.assert_array_equal(power(units, exponents), units)
    with pytest.raises(ZeroDivisionError):
        power(nonunits, exponents)
