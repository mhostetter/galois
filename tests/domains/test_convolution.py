"""
Exercise convolution on canonical residues without field metadata.
"""

import numpy as np
import pytest

import galois
from galois._domains import _convolution, _modular, _operations, _ufunc


@pytest.fixture
def residues():
    class Domain(galois.Array, characteristic=12, order=12):
        pass

    Domain._ufunc_modes = ["python-calculate"]
    Domain.compile("python-calculate")
    Domain._add = _ufunc.Add(Domain, calculate=_modular.add)
    Domain._multiply = _ufunc.Multiply(Domain, calculate=_modular.multiply)
    return Domain


@pytest.mark.parametrize("modulus", [None, 12])
def test_convolution(residues, modulus):
    operation = _convolution.convolve_jit(residues, modulus=modulus)
    _operations.initialize_operations(residues, {}, {np.convolve: operation})
    a = residues._view(np.array([5, 0, 8, 0, 7], dtype=np.uint8))[::2]
    b = residues._view(np.array([4, 3], dtype=np.int16))
    for x, y in [(a, b), (b, a), (a, b[:1])]:
        expected = np.convolve(np.asarray(x, dtype=object), np.asarray(y, dtype=object)) % 12
        result = np.convolve(x, y)
        assert type(result) is residues and result.dtype == x.dtype
        assert result.tolist() == expected.tolist()
    assert a.tolist() == [5, 8, 7] and b.tolist() == [4, 3]
    with pytest.raises(ValueError, match="non-empty"):
        np.convolve(a, b[:0])
    with pytest.raises(ValueError, match="full"):
        np.convolve(a, b, mode="same")


def test_convolution_cache(residues):
    def resolve(modulus):
        return _convolution.convolve_jit(residues, modulus=modulus).resolve("python-calculate")

    generic = resolve(None)
    modular = resolve(12)
    assert modular is resolve(np.int64(12))
    assert modular is not generic
    assert modular is not resolve(11)

    # Three terms overflow uint8 before reduction. Both kernels must use domain operations.
    a = np.full(3, 11, dtype=np.uint8)
    for kernel in (generic, modular):
        assert kernel(a, a).tolist() == [1, 2, 3, 2, 1]
