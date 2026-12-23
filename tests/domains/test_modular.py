"""
Exercise integer residue kernels without field configuration or lookup tables.
"""

import math
from types import SimpleNamespace

import pytest

from galois._domains import _modular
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
            with pytest.raises(ZeroDivisionError, match=f"not invertible modulo {n}" if a else "inverse of 0"):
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
