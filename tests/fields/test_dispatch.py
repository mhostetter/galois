"""
Regression tests for domain dispatch and kernel specialization.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import galois


def test_lookup_build_failure(monkeypatch):
    field = galois.GF(101, compile="jit-calculate")
    with monkeypatch.context() as patch:
        patch.setattr(field, "_EXP", field._EXP[:0])
        patch.setattr(field, "_primitive_element", 1)
        with pytest.raises(RuntimeError):
            field.compile("jit-lookup")
        assert field.ufunc_mode == "jit-calculate"
        assert field._EXP.size == 0
    field.compile("auto")
    assert int(field(11) ** 2) == 20


def test_concurrent_factory():
    with ThreadPoolExecutor(4) as pool:
        fields = list(pool.map(galois.GF, [103] * 8))
    assert all(field is fields[0] for field in fields)


def test_saved_python_ufunc():
    first = galois.GF(11, compile="python-calculate")
    second = galois.GF(13, compile="python-calculate")
    try:
        multiply = first._multiply.ufunc
        assert second._multiply.ufunc(7, 8) == 4
        assert multiply(7, 8) == 1
        assert multiply is first._multiply.ufunc
    finally:
        first.compile("auto")
        second.compile("auto")


def test_saved_python_function():
    first = galois.GF(11, compile="python-calculate")
    second = galois.GF(13, compile="python-calculate")
    try:
        a = np.array([7, 8], dtype=object)
        convolve = first._convolve.function
        assert second._convolve.function(a, a).tolist() == [10, 8, 12]
        assert convolve(a, a).tolist() == [5, 2, 9]
        assert convolve is first._convolve.function
    finally:
        first.compile("auto")
        second.compile("auto")


def test_concurrent_kernel_build(monkeypatch):
    field = galois.GF(107, compile="jit-calculate")
    monkeypatch.setattr(field, "_calculate_cache", {})
    with ThreadPoolExecutor(4) as pool:
        kernels = list(pool.map(lambda _: field._multiply.ufunc, range(8)))
    assert all(kernel is kernels[0] for kernel in kernels)
    assert kernels[0](106, 106) == 1
    field.compile("auto")


def test_mode_round_trip():
    field = galois.GF(109, compile="jit-lookup")
    lookup = field._multiply.ufunc
    field.compile("jit-calculate")
    calculate = field._multiply.ufunc
    field.compile("python-calculate")
    python = field._multiply.ufunc
    field.compile("jit-lookup")
    assert field._multiply.ufunc is lookup
    assert lookup is not calculate and calculate is not python
    assert lookup(108, 108) == calculate(108, 108) == python(108, 108) == 1


def test_fft_shared_kernel():
    field = galois.GF(17, compile="jit-lookup")
    assert field._fft.function is field._ifft.function


@pytest.mark.parametrize("order", [17, 2147483647])
def test_prime_convolution_accumulator(order):
    field = galois.GF(order, compile="jit-calculate")
    try:
        a = field([order - 1] * 4)
        c = np.convolve(a, a)
        assert type(c) is field
        assert c.dtype == a.dtype
        assert c.tolist() == [1, 2, 3, 4, 3, 2, 1]
    finally:
        field.compile("auto")


@pytest.mark.parametrize("mode", ["jit-lookup", "jit-calculate", "python-calculate"])
def test_ufunc_out(mode):
    field = galois.GF(9, compile=mode)
    try:
        a = field([1, 2, 1])
        out = field([0, 0, 0])
        assert np.add(a, a, out=out, where=[True, False, True]) is out
        assert out.tolist() == [2, 0, 2]
        assert np.negative(a, out=out) is out
        assert out.tolist() == [2, 1, 2]
        assert np.divide(a, field([1, 0, 1]), where=[True, False, True]).tolist() == [1, 0, 1]
        assert np.multiply(a, a, out=a) is a
        assert a.tolist() == [1, 1, 1]
    finally:
        field.compile("auto")


def test_composite_ufunc_outputs():
    field = galois.GF(11)
    a = field([1, 4])
    b = field([1, 2])
    q = field([7, 7])
    r = field([7, 7])
    assert np.remainder(a, b, out=r, where=[True, False]) is r
    assert r.tolist() == [0, 7]
    quotient, remainder = np.divmod(a, b, out=(q, r))
    assert quotient is q and remainder is r
    assert q.tolist() == [1, 2] and r.tolist() == [0, 0]
    assert np.sqrt(field([4, 2]), out=r, where=[True, False]) is r
    assert r.tolist() == [2, 0]
    np.remainder.at(a, [1], b[:1])
    assert a.tolist() == [1, 0]


def test_generator_cache_sharing():
    first = galois.GF(16, compile="jit-lookup")
    second = galois.GF(16, primitive_element=int(first.primitive_element**2), compile="jit-lookup")
    assert first is not second
    assert first._multiply.jit_calculate is second._multiply.jit_calculate
    assert first._multiply.jit_lookup is not second._multiply.jit_lookup
    assert np.log(first.primitive_element) == 1
    assert np.log(second.primitive_element) == 1


def test_disk_cache_isolation(tmp_path):
    # Populate one Numba cache, then request specializations in reverse order.
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path))
    code = """
import sys
import galois

for p in map(int, sys.argv[1:]):
    field = galois.GF(p, compile="jit-calculate")
    assert int(field(7) * field(8)) == 56 % p
"""
    for orders in [("11", "13"), ("13", "11")]:
        subprocess.run([sys.executable, "-c", code, *orders], env=env, check=True)
