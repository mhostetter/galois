"""
Regression tests for domain dispatch and kernel specialization.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest

import galois
from galois._codes._bch import BCHDecode
from galois._codes._reed_solomon import ReedSolomonDecode
from galois._domains import _modular, _ufunc
from galois._domains._dispatch import KernelDispatcher
from galois._domains._kernel import ScalarKernel
from galois._fields import _calculate, _factory, _linalg, _lookup


@pytest.fixture(autouse=True)
def restore_modes():
    def fields():
        return [*_factory._GF_prime._classes.values(), *_factory._GF_extension._classes.values()]

    previous = {field: field.ufunc_mode for field in fields()}
    yield
    for field in fields():
        field.compile(previous.get(field, field.default_ufunc_mode))


def test_lookup_build_failure(monkeypatch):
    field = galois.GF(101, compile="jit-calculate")
    monkeypatch.setattr(field, "_tables", None)
    monkeypatch.setattr(field, "_lookup_kernel_cache", {})
    monkeypatch.setattr(field, "_ufunc_mode", field.ufunc_mode)
    with monkeypatch.context() as patch:
        patch.setattr(field, "_primitive_element", 1)
        with pytest.raises(RuntimeError):
            field.compile("jit-lookup")
        assert field.ufunc_mode == "jit-calculate"
        assert field._tables is None
        assert not field._lookup_kernel_cache
    field.compile("jit-lookup")
    assert field._tables is not None
    assert int(field(11) ** 2) == 20


def test_concurrent_factory(monkeypatch):
    monkeypatch.setattr(_factory._GF_prime, "_classes", {})
    start = Barrier(4, timeout=30)

    def construct(_):
        start.wait()
        return galois.GF(103)

    with ThreadPoolExecutor(4) as pool:
        fields = list(pool.map(construct, range(4)))
    assert all(field is fields[0] for field in fields)


def test_saved_python_ufunc():
    first = galois.GF(11, compile="python-calculate")
    second = galois.GF(13, compile="python-calculate")
    multiply = first._multiply.kernel.resolve(first.ufunc_mode)
    assert second._multiply.kernel.resolve(second.ufunc_mode)(7, 8) == 4
    assert multiply(7, 8) == 1
    assert multiply is first._multiply.kernel.resolve(first.ufunc_mode)


def test_saved_python_function():
    first = galois.GF(11, compile="python-calculate")
    second = galois.GF(13, compile="python-calculate")
    a = np.array([7, 8], dtype=object)
    convolve = first._convolve.resolve(first.ufunc_mode)
    assert second._convolve.resolve(second.ufunc_mode)(a, a).tolist() == [10, 8, 12]
    assert convolve(a, a).tolist() == [5, 2, 9]
    assert convolve is first._convolve.resolve(first.ufunc_mode)


def test_ordinary_numerical_functions():
    field = galois.GF(7, compile="python-calculate")
    A = field([[1, 2], [0, 1]])
    b = field([1, 2])
    for func in (
        np.dot,
        np.vdot,
        np.inner,
        np.outer,
        np.kron,
        np.linalg.det,
        np.linalg.matrix_rank,
        np.linalg.inv,
        np.linalg.solve,
    ):
        operation = field._functions[func]
        assert operation.domain is field
        assert callable(operation)
        for attr in ("resolve", "_make_kernel", "_make_implementation", "function"):
            assert not hasattr(operation, attr)

    assert np.dot(A, b).tolist() == [5, 2]
    assert np.inner(b, b).item() == 5
    assert np.linalg.det(A).item() == 1
    assert np.linalg.inv(A).tolist() == [[1, 5], [0, 1]]
    assert np.linalg.solve(A, b).tolist() == [4, 2]


def test_numerical_kernel_resolution(monkeypatch):
    field = galois.GF(16, compile="python-calculate")
    binary = galois.GF(2, compile="python-calculate")
    for domain in (field, binary):
        monkeypatch.setattr(domain, "_calculate_kernel_cache", {})

    inverse = binary._functions[np.linalg.inv]
    operations = (
        field._convolve,
        field._matmul._product,
        field._fft,
        _linalg.RowReduce(field),
        _linalg._SingleRank(field),
        _linalg.LUFactor(field),
        inverse,
    )
    assert not field._calculate_kernel_cache and not binary._calculate_kernel_cache
    mode = "python-calculate"
    kernels = {op: op.resolve(mode) for op in operations}
    assert len(set(kernels.values())) == len(operations)
    assert field._ifft.resolve(mode) is field._fft.resolve(mode)

    field.compile("jit-calculate")
    binary.compile("jit-calculate")
    for op, kernel in kernels.items():
        assert op.resolve(mode) is kernel
    a = np.array([8, 2], dtype=object)
    assert kernels[field._convolve](a, a).tolist() == [12, 0, 4]
    assert kernels[field._matmul._product](a.reshape(1, 1, 2), a.reshape(1, 2, 1)).item() == 8
    compiled = inverse.resolve(binary.ufunc_mode)
    assert compiled is not kernels[inverse]
    assert np.linalg.inv(binary([[1, 1], [0, 1]])).tolist() == [[1, 1], [0, 1]]
    assert inverse.resolve(binary.ufunc_mode) is compiled


def test_concurrent_kernel_build(monkeypatch):
    field = galois.GF(107, compile="jit-calculate")
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    build = Mock(wraps=field._multiply.kernel._make_kernel)
    monkeypatch.setattr(field._multiply.kernel, "_make_kernel", build)
    start = Barrier(4, timeout=30)

    def resolve(_):
        start.wait()
        return field._multiply.kernel.resolve(field.ufunc_mode)

    with ThreadPoolExecutor(4) as pool:
        kernels = list(pool.map(resolve, range(4)))
    build.assert_called_once_with("jit-calculate")
    assert all(kernel is kernels[0] for kernel in kernels)
    assert kernels[0](106, 106) == 1


def test_mode_round_trip():
    field = galois.GF(109, compile="jit-lookup")
    lookup = field._multiply.kernel.resolve(field.ufunc_mode)
    field.compile("jit-calculate")
    calculate = field._multiply.kernel.resolve(field.ufunc_mode)
    field.compile("python-calculate")
    python = field._multiply.kernel.resolve(field.ufunc_mode)
    field.compile("jit-lookup")
    assert field._multiply.kernel.resolve(field.ufunc_mode) is lookup
    assert lookup is not calculate and calculate is not python
    assert lookup(108, 108) == calculate(108, 108) == python(108, 108) == 1


def test_fft_shared_kernel():
    field = galois.GF(17, compile="jit-lookup")
    mode = field.ufunc_mode
    assert field._fft.resolve(mode) is field._ifft.resolve(mode)


@pytest.mark.parametrize("order", [17, 2147483647])
def test_prime_convolution_accumulator(order):
    field = galois.GF(order, compile="jit-calculate")
    a = field([order - 1] * 4)
    c = np.convolve(a, a)
    assert type(c) is field
    assert c.dtype == a.dtype
    assert c.tolist() == [1, 2, 3, 4, 3, 2, 1]


@pytest.mark.parametrize("mode", ["jit-lookup", "jit-calculate", "python-calculate"])
def test_ufunc_out(mode):
    field = galois.GF(9, compile=mode)
    a = field([1, 2, 1])
    out = field([0, 0, 0])
    assert np.add(a, a, out=out, where=[True, False, True]) is out
    assert out.tolist() == [2, 0, 2]
    assert np.negative(a, out=out) is out
    assert out.tolist() == [2, 1, 2]
    assert np.divide(a, field([1, 0, 1]), where=[True, False, True]).tolist() == [1, 0, 1]
    assert np.multiply(a, a, out=a) is a
    assert a.tolist() == [1, 1, 1]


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
    assert first._tables is not second._tables
    assert first._multiply.kernel.resolve("jit-calculate") is second._multiply.kernel.resolve("jit-calculate")
    assert first._multiply.kernel.resolve("jit-lookup") is not second._multiply.kernel.resolve("jit-lookup")
    assert np.log(first.primitive_element) == 1
    assert np.log(second.primitive_element) == 1


def test_disk_cache_isolation(tmp_path):
    # Populate one Numba cache, then request specializations in reverse order.
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path))
    code = """
import sys
import galois

for p in map(int, sys.argv[1:]):
    if p in (19, 25, 37):
        degree = p.bit_length() - 1
        field = galois.GF(2**degree, irreducible_poly=p, compile="jit-calculate")
        assert int(field(2**(degree-1)) * field(2)) == p - field.order
    else:
        field = galois.GF(p, compile="jit-calculate")
        assert int(field(7) * field(8)) == 56 % p
        assert int(field(7) + field(8)) == 15 % p
        assert int(-field(3)) == p - 3
        assert int(field._reciprocal.kernel.resolve("jit-calculate")(3)) * 3 % p == 1
        assert int(field(3) ** -1) * 3 % p == 1
"""
    specializations = ("11", "13", "19", "25", "37")
    for orders in (specializations, specializations[::-1]):
        subprocess.run([sys.executable, "-c", code, *orders], env=env, check=True)


@pytest.mark.parametrize(
    "op",
    [
        np.add,
        np.subtract,
        np.negative,
        np.multiply,
        np.reciprocal,
        np.divide,
        np.floor_divide,
        np.remainder,
        np.divmod,
        np.power,
        np.square,
        np.sqrt,
        np.matmul,
        np.log,
    ],
)
def test_incompatible_output(op):
    field = galois.GF(11)
    a = field([4, 0])
    args = (a,) if op.nin == 1 else (a, 2 if op is np.power else field.Ones(2))
    out = galois.GF(2).Ones(2)
    q = field.Ones(2)
    with pytest.raises(TypeError):
        op(*args, out=(q, out) if op.nout == 2 else out)
    assert out.tolist() == q.tolist() == [1, 1]


def test_output_representation():
    field = galois.GF(16)
    for other in (galois.GF(16, primitive_element=4), galois.GF(16, irreducible_poly=25), galois.GF(2**100)):
        out = other.Ones(2)
        with pytest.raises(TypeError):
            np.add(field.Ones(2), field.Ones(2), out=out)
        assert out.tolist() == [1, 1]
    a = galois.GF(11)([4, 0])
    for op in (np.negative, np.positive, np.square):
        with pytest.raises(TypeError):
            op(np.array([12, 13]), out=a)
    with pytest.raises(ValueError):
        np.bitwise_or(a, 15, out=a)
    assert a.tolist() == [4, 0]


def test_plain_output():
    field = galois.GF(11)
    a = field([4, 0])
    for dtype in (np.int8, np.uint64, np.int64, object):
        storage = np.ones(4, dtype=dtype)
        out = storage[::2]
        assert np.add(a, a, out=out) is out
        assert storage.tolist() == [8, 1, 0, 1]
        out.flags.writeable = False
        with pytest.raises(ValueError):
            np.add(a, a, out=out)
    scalar = field(0, dtype=np.int64)
    assert np.add(a[0], a[0], out=scalar) is scalar
    assert int(scalar) == 8
    b = galois.GF(256)([1, 2])
    for dtype in (float, bool, np.int8):
        out = np.ones(2, dtype=dtype)
        with pytest.raises(TypeError):
            np.add(b, b, out=out, casting="unsafe")
        assert out.tolist() == [1, 1]


def test_log_output_capacity():
    field = galois.GF(257)
    # The inverse of the primitive element has the largest possible logarithm.
    a = field([1, int(field.primitive_element**-1)])
    out = np.empty(2, dtype=np.uint8)
    assert np.log(a, out=out) is out
    assert out.tolist() == [0, 255]

    with pytest.raises(TypeError, match="from 0 to 256"):
        np.negative(field.Ones(2), out=out)
    assert out.tolist() == [0, 255]


@pytest.fixture(params=["jit-lookup", "jit-calculate", "python-calculate"])
def mode_field(request):
    field = galois.GF(11)
    previous = field.ufunc_mode
    try:
        field.compile(request.param)
        yield field
    finally:
        field.compile(previous)


def test_divmod_broadcast(mode_field):
    field = mode_field
    a, b = field([4, 0]), field.Ones(2)
    for provide_q, provide_r in [(False, False), (True, False), (False, True), (True, True)]:
        q = field.Ones((2, 4))[:, ::2] if provide_q else None
        r = field.Ones((2, 2)) if provide_r else None
        x, y = np.divmod(a, b, out=(q, r), where=[[True], [False]])
        assert q is None or x is q
        assert r is None or y is r
        assert x.tolist() == [[4, 0], [int(provide_q)] * 2]
        assert y.tolist() == [[0, 0], [int(provide_r)] * 2]
    assert np.divmod(a, b, out=(None, r))[0].shape == (2, 2)
    q = field.Ones(2)
    for bad in (field.Ones(3), field.Ones((2, 2))):
        with pytest.raises(ValueError):
            np.divmod(a, b, out=(q, bad))
        assert q.tolist() == [1, 1]
    b.flags.writeable = False
    with pytest.raises(ValueError):
        np.divmod(a, b, out=(q, b))
    assert q.tolist() == [1, 1]
    x, y = np.divmod(a, b, out=(q, a))
    assert x.tolist() == [4, 0] and y.tolist() == [0, 0]
    np.divmod(q, b, out=(q, q))
    assert q.tolist() == [0, 0]
    with pytest.raises(ZeroDivisionError):
        np.divmod(b, a)


def test_remainder_methods(mode_field):
    a = mode_field([4, 2, 3])
    assert np.remainder.reduce(a[:1]) == 4
    assert np.remainder.reduce(a) == 0
    assert np.remainder.reduceat(a, [0, 2]).tolist() == [0, 3]
    assert np.remainder.accumulate(a).tolist() == [4, 0, 0]
    assert np.remainder.outer(a, a[:1]).tolist() == [[0], [0], [0]]
    assert np.remainder(a[0], mode_field(0)) == 0
    np.remainder.at(a, [1], a[:1])
    assert a.tolist() == [4, 0, 3]


def test_masked_log(mode_field):
    a = mode_field([4, 0])
    mask = [True, False]
    for dtype in (np.int64, np.uint8, object):
        out = np.array([9, 9], dtype=dtype)
        assert np.log(a, out=out, where=mask) is out
        assert out.tolist() == [2, 9]
    result = np.log(a, where=[mask, [False, False]])
    assert type(result) is np.ndarray and result.dtype.kind == "i"
    assert result.tolist() == [[2, 0], [0, 0]]
    assert np.log(a[1], where=False) == 0
    assert np.log(a[0], where=True) == 2
    with pytest.raises(TypeError):
        np.log(a, where=mask, out=a)


def test_masked_arithmetic(mode_field):
    field = mode_field
    a = field([4, 0])
    where = [True, False]
    for op, expected in [(np.add, 8), (np.subtract, 0), (np.multiply, 5), (np.divide, 1), (np.floor_divide, 1)]:
        assert op(a, a, where=where).tolist() == [expected, 0]
        out = field.Ones((2, 2))
        assert op.outer(a, a, where=where, out=out) is out
        assert out[:, 1].tolist() == [1, 1]
    assert np.divide.outer(a.reshape(1, 2), a, where=where).tolist() == [[[1, 0], [0, 0]]]
    assert np.power.outer(a, np.array([-1, 2]), where=[[True], [False]]).tolist() == [[3, 5], [0, 0]]
    assert np.reciprocal(a, where=where).tolist() == [3, 0]
    assert np.negative(a, where=where).tolist() == [7, 0]
    assert np.power(a, -1, where=where).tolist() == [3, 0]
    assert np.square(a, where=where).tolist() == [5, 0]
    assert np.sqrt(field([4, 2]), where=where).tolist() == [2, 0]
    assert np.add.reduce(a, where=where, initial=1) == 5
    q, r = np.divmod(a, a, where=where)
    assert q.tolist() == [1, 0] and r.tolist() == [0, 0]


def test_mode_switch_during_execution():
    field = galois.GF(11)
    modes = field.ufunc_modes
    saved = [
        field._multiply.kernel.resolve(mode) for mode in modes if mode != "jit-lookup" or field._tables is not None
    ]
    a = field([7, 8])
    barrier = Barrier(4, timeout=30)

    def worker(index):
        for i in range(18):
            kernel = field._multiply.kernel.resolve(field.ufunc_mode)
            barrier.wait()
            if index == 0:
                field.compile(modes[i % len(modes)])
            else:
                assert (a * a).tolist() == [5, 9]
                assert np.convolve(a, a).tolist() == [5, 2, 9]
            barrier.wait()
            assert kernel(7, 8) == 1

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
    assert all(kernel(7, 8) == 1 for kernel in saved)


def test_failed_nested_build(monkeypatch):
    field = galois.GF(13, compile="jit-lookup")
    saved = field._multiply.kernel.resolve(field.ufunc_mode)
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    with monkeypatch.context() as patch:
        patch.setattr(field._multiply.kernel, "_make_kernel", Mock(side_effect=RuntimeError("build failed")))
        with pytest.raises(RuntimeError, match="build failed"):
            field._convolve.resolve("python-calculate")
        assert field._convolve._cache_key("python-calculate") not in field._calculate_kernel_cache
        assert field._multiply.kernel._cache_key("python-calculate") not in field._calculate_kernel_cache
        assert field._multiply.kernel.resolve(field.ufunc_mode) is saved and saved(7, 8) == 4
    a = np.array([7, 8], dtype=object)
    assert field._convolve.resolve("python-calculate")(a, a).tolist() == [10, 8, 12]


def test_object_kernels():
    field = galois.GF(2**100)
    x = 2**87 + 1
    a = field([x, 0])
    multiply = field._multiply.kernel.resolve(field.ufunc_mode)
    out = field.Ones(2)
    assert np.multiply(a, field([2, 1]), where=[True, False], out=out) is out
    assert out.tolist() == [2 * x, 1]
    assert np.convolve(a, field([1, 2])).tolist() == [x, 2 * x, 0]
    assert multiply(x, 2) == 2 * x
    vector = _calculate.int_to_vector_python(x, 2, 100)
    assert vector.dtype == object
    assert _calculate.vector_to_int_python(vector, 2, 100) == x
    d, s, t = _calculate.egcd_python(x, 2)
    assert d == s * x + t * 2 == 1
    assert _calculate.crt_python(np.array([0, 1], object), np.array([x, 2], object)) == x


def test_polynomial_specialization():
    a, b = galois.GF(16), galois.GF(16, irreducible_poly=25)
    assert a._multiply.kernel.resolve("jit-calculate") is not b._multiply.kernel.resolve("jit-calculate")
    for mode in a.ufunc_modes:
        a.compile(mode)
        b.compile(mode)
        assert int(a(8) * a(2)) == 3
        assert int(b(8) * b(2)) == 9


@pytest.mark.parametrize("family", ["BCH", "ReedSolomon"])
def test_decoder_modes(family):

    fields = [galois.GF(16), galois.GF(16, primitive_element=4), galois.GF(16, irreducible_poly=25)]
    codes = []
    for extension in fields:
        if family == "BCH":
            code = galois.BCH(15, 7, extension_field=extension)
            decoder = BCHDecode(code.field, extension)
        else:
            code = galois.ReedSolomon(15, 11, field=extension)
            decoder = ReedSolomonDecode(code.field, extension)
        assert decoder.domain is code.field
        assert decoder.extension_field is extension
        codes.append((extension, code, decoder))
    saved = []
    for mode in ("python-calculate", "jit-lookup", "jit-calculate"):
        codes.reverse()
        for extension, code, decoder in codes:
            if family == "BCH":
                code.field.compile("jit-calculate" if mode == "python-calculate" else "python-calculate")
            extension.compile(mode)
            # 1 + x + ... + x^14 vanishes at every nontrivial 15th root.
            received = code.field.Ones(15)
            received[[1, 8]] = 0
            erasures = np.arange(15) == 8
            assert code.decode(received, erasures=erasures).tolist() == [1] * code.k
            assert code.decode(received, output="codeword").tolist() == [1] * 15
            saved.append((decoder, mode, decoder.resolve(mode)))
    assert len({kernel for _, _, kernel in saved}) == len(saved)
    for decoder, mode, kernel in saved:
        assert decoder.resolve(mode) is kernel


def test_convolution_boundary(monkeypatch):
    p = 2**31 - 1
    field = galois.GF(p, compile="jit-calculate")
    resolve = Mock(wraps=field._convolve.resolve)
    monkeypatch.setattr(field._convolve, "resolve", resolve)
    a = field([p - 1] * 4, dtype=np.int64)
    b = field([p - 1] * 3, dtype=np.int32)
    safe = np.convolve(b[:2], a)
    resolve.assert_not_called()
    assert safe.tolist() == [1, 2, 2, 2, 1] and safe.dtype == b.dtype
    unsafe = np.convolve(a, b)
    resolve.assert_called_once_with("jit-calculate")
    assert unsafe.tolist() == [1, 2, 3, 3, 2, 1] and unsafe.dtype == a.dtype
    for domain in (field, galois.GF(9), galois.GF(2**100)):
        with pytest.raises(ValueError):
            np.convolve(domain([]), domain.Ones(3))


def test_native_masks_and_initial(mode_field):
    a = mode_field([4, 0])
    assert np.positive(a, where=[True, False]).tolist() == [4, 0]
    out = np.zeros(2, dtype=np.int64)
    assert np.positive(a, out=out) is out
    with pytest.raises(ValueError):
        np.bitwise_or(a, 15)
    with pytest.raises(ValueError):
        np.bitwise_or.at(a, [0], 15)
    assert a.tolist() == [4, 0]
    scalar = mode_field(1)
    with pytest.raises(ValueError):
        np.add.reduce(a[:0], initial=12, out=scalar)
    assert scalar == 1


def test_strided_field_output(mode_field):
    storage = mode_field.Ones(4, dtype=np.int64)
    out = storage[::-2]
    a = mode_field([4, 0])
    assert np.add(a, a, out=out) is out
    assert storage.tolist() == [1, 0, 1, 8]
    assert np.add(a, a, out=None).tolist() == [8, 0]
    assert np.multiply(2, a, out=out) is out
    assert storage.tolist() == [1, 0, 1, 8]


def test_masked_outer_buffers(mode_field):
    field = mode_field
    a = field([[4], [0]])
    b = field([2, 0])
    for op, expected in [
        (np.add, [6, 2]),
        (np.subtract, [2, 9]),
        (np.multiply, [8, 0]),
        (np.divide, [2, 0]),
        (np.floor_divide, [2, 0]),
    ]:
        storage = field.Ones((2, 1, 4))
        out = storage[..., ::2]
        assert op.outer(a, b, where=[True, False], out=out) is out
        assert storage.tolist() == [[[x, 1, 1, 1]] for x in expected]
    mask = [True, False]
    q, r = np.divmod.outer(a, b, where=mask, out=(out, field.Ones(out.shape)))
    assert q is out and q.tolist() == [[[2, 1]], [[0, 1]]]
    assert r.tolist() == [[[0, 1]], [[0, 1]]]
    assert np.remainder.outer(a, b, where=mask).tolist() == [[[0, 0]], [[0, 0]]]
    assert np.divide.outer(field(4), b, where=mask).tolist() == [2, 0]
    assert np.power.outer(a, np.array(-1), where=[[True], [False]]).tolist() == [[3], [0]]
    assert np.add(a, b, where=mask).tolist() == [[6, 0], [2, 0]]
    assert np.log(a, where=[[True], [False]]).tolist() == [[2], [0]]


def check_remainder_reductions(a):
    field = type(a)
    first = int(a[0, 0])
    out = field.Ones((2, 6), dtype=a.dtype)[:, ::2]
    assert np.remainder.accumulate(a, axis=1, out=out) is out
    assert out.tolist() == [[first, 0, 0], [2, 0, 0]]
    assert np.remainder.reduceat(a, [0, 0, 2], axis=1, out=out) is out
    assert out.tolist() == [[first, 0, 3], [2, 0, 1]]
    assert np.remainder.reduce(a[:, :1], axis=1).tolist() == [first, 2]
    assert np.remainder.reduce(a[:, :1], axis=1, initial=1).tolist() == [0, 0]
    empty = a[:, :0]
    assert np.remainder.reduce(empty, axis=1, initial=2).tolist() == [2, 2]
    with pytest.raises(ValueError):
        np.remainder.reduce(empty, axis=1)
    assert np.remainder.accumulate(empty, axis=1).shape == empty.shape
    assert np.remainder.reduceat(empty, [], axis=1).shape == empty.shape
    np.remainder.at(a, ([0, 0], [1, 1]), field([1, 2]))
    assert a.tolist() == [[first, 0, 3], [2, 3, 1]]


@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
def test_remainder_segments(mode_field, dtype):
    check_remainder_reductions(mode_field([[4, 2, 3], [2, 3, 1]], dtype=dtype))


def test_object_remainder_segments():
    check_remainder_reductions(galois.GF(2**100)([[2**85, 2, 3], [2, 3, 1]]))


@pytest.mark.parametrize("op, total", [(np.add, 2), (np.multiply, 3)])
@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8, np.uint64, object])
@pytest.mark.parametrize("stride", [1, 2])
def test_reduction_outputs(mode_field, op, total, dtype, stride):
    a = mode_field([4, 9])
    storage = np.ones(2 * stride, dtype=dtype)
    out = storage[::stride]
    assert op.accumulate(a, out=out) is out
    assert out.tolist() == [4, total]
    assert op.reduceat(a, [0, 1], out=out) is out
    assert out.tolist() == [4, 9]
    assert op.reduceat(a, [0, 0], out=out) is out
    assert out.tolist() == [4, total]
    if stride == 2:
        assert storage[1::2].tolist() == [1, 1]
    scalar = np.zeros((), dtype=dtype)
    assert op.reduce(a, out=scalar) is scalar
    assert scalar.item() == total


def test_reduction_aliases(mode_field):
    a = mode_field([4, 9])
    assert np.add.accumulate(a, out=a) is a
    assert a.tolist() == [4, 2]
    assert np.multiply.reduceat(a, [0, 0], out=a) is a
    assert a.tolist() == [4, 8]
    field = galois.GF(2**100)
    b = field([2**85, 1])
    assert np.add.accumulate(b, out=b) is b
    assert b.tolist() == [2**85, 2**85 + 1]


@pytest.mark.parametrize("op, invalid, valid", [(np.left_shift, 1, 0), (np.bitwise_or, 0b10, 1)])
def test_invalid_bitwise_results(op, invalid, valid):
    # Issue #509
    x = galois.GF2([1, 0, 1])
    with pytest.raises(ValueError):
        op(x, invalid)
    with pytest.raises(ValueError):
        op(x, invalid, out=x)
    assert x.tolist() == [1, 0, 1]
    assert op(x, valid, out=x) is x
    assert x.tolist() == [1, valid, 1]


def test_bitwise_or_at():
    x = galois.GF2([1, 0, 1])
    with pytest.raises(ValueError):
        np.bitwise_or.at(x, [0], 0b10)
    assert x.tolist() == [1, 0, 1]
    np.bitwise_or.at(x, [1], 1)
    assert x.tolist() == [1, 1, 1]


@pytest.mark.parametrize("order", [2, 3, 11, 16, 256, 9, 243])
def test_arithmetic_selection(order):
    field = galois.GF(order)
    for mode in field.ufunc_modes:
        field.compile(mode)
        if field.characteristic == 2:
            assert field._add.kernel.resolve(field.ufunc_mode) is np.bitwise_xor
        if order == 2:
            assert field._multiply.kernel.resolve(field.ufunc_mode) is np.bitwise_and
        if mode == "jit-lookup":
            if order == 11:
                assert field._add.kernel.resolve(field.ufunc_mode) is field._add.kernel.resolve("jit-calculate")
            elif order == 9:
                assert field._add.kernel.resolve(field.ufunc_mode) is not field._add.kernel.resolve("jit-calculate")
            assert field._multiply.kernel.resolve(field.ufunc_mode) is not field._multiply.kernel.resolve(
                "jit-calculate"
            )
        a = field([0, 1, order - 1])
        assert np.array_equal(np.square(a), a * a)
        assert np.array_equal(a + (-a), field.Zeros(3))


@pytest.mark.parametrize("mode", ["python-calculate", "jit-calculate", "jit-lookup"])
def test_vector_arithmetic_path(monkeypatch, mode):
    field = galois.GF(9, compile=mode)
    a = field([1, 5, 8], dtype=np.int64)
    vector = Mock(side_effect=field.vector)

    def tracked_vector(x):
        return vector(x)

    monkeypatch.setattr(field, "vector", tracked_vector)
    for result, expected in [(a + a, [2, 7, 4]), (-a, [2, 7, 4]), (a - a, [0, 0, 0])]:
        assert result.dtype == a.dtype
        assert np.array_equal(result, expected)
    assert vector.call_count == (0 if mode == "jit-lookup" else 5)
    vector.reset_mock()
    out = field.Zeros(6, dtype=a.dtype)[::2]
    assert np.add(a, a, out=out) is out
    assert np.array_equal(out, [2, 7, 4])
    assert np.subtract(a, a, where=[True, False, True], out=out) is out
    assert np.array_equal(out, [0, 7, 0])
    assert np.add.reduce(a) == 2
    vector.assert_not_called()


def test_scalar_configuration():
    field = galois.GF(11)
    with pytest.raises(ValueError):
        _ufunc.Multiply(field)
    with pytest.raises(ValueError):
        _ufunc.Multiply(field, lookup=_lookup.multiply)
    with pytest.raises(ValueError):
        _ufunc.Multiply(field, native=np.multiply, calculate=_modular.multiply)


@pytest.mark.parametrize("mode", ["python-calculate", "jit-calculate"])
def test_factory_specialization(mode):
    field = galois.GF(11)
    multiply = _ufunc.Multiply(field, calculate=_modular.multiply)
    alternate = _ufunc.Multiply(field, calculate=_modular.add)
    first = multiply.kernel.resolve(mode)
    second = alternate.kernel.resolve(mode)
    assert first is field._multiply.kernel.resolve(mode)
    assert first is not second
    assert first(7, 8) == 1
    assert second(7, 8) == 4
    assert field._positive_power.resolve(mode) is not field._power.kernel.resolve(mode)
    helper = ScalarKernel(field, arity=2, calculate=_calculate.log_brute_force)
    assert helper.resolve(mode) is not field._log.kernel.resolve(mode)
    assert helper.resolve(mode)(8, 2) == 3


def test_calculation_fallback(monkeypatch):
    field = galois.GF(13, compile="jit-calculate")
    monkeypatch.setattr(field, "_tables", None)
    monkeypatch.setattr(field, "_lookup_kernel_cache", {})
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    for op in (field._add, field._negative, field._subtract):
        assert op.kernel.resolve("jit-lookup") is op.kernel.resolve("jit-calculate")
    assert len(field._calculate_kernel_cache) == 3
    assert not field._lookup_kernel_cache
    assert field._tables is None


def test_failed_factory_retry(monkeypatch):
    field = galois.GF(11)
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    factory = Mock(side_effect=[RuntimeError("factory failed"), _modular.multiply(field, "python-calculate")])
    op = _ufunc.Multiply(field, calculate=factory)
    with pytest.raises(RuntimeError, match="factory failed"):
        op.kernel.resolve("python-calculate")
    assert not field._calculate_kernel_cache
    kernel = op.kernel.resolve("python-calculate")
    assert kernel(7, 8) == 1
    assert op.kernel.resolve("python-calculate") is kernel
    assert factory.call_count == 2


@pytest.mark.parametrize("order", [2, 3, 11])
def test_prime_arithmetic_tables(order):
    field = galois.GF(order)
    x = np.arange(order)
    a = field(x)
    for mode in field.ufunc_modes:
        field.compile(mode)
        for op in (np.add, np.subtract, np.multiply):
            assert np.array_equal(op.outer(a, a), op.outer(x, x) % order)
        inverses = np.array([next(i for i in range(order) if i * v % order == 1) for v in x[1:]])
        assert np.array_equal(a[1:] ** -1, inverses)
        assert np.array_equal(a[:, None] / a[1:], x[:, None] * inverses % order)


def test_saved_division_dependencies(monkeypatch):
    field = galois.GF(11, compile="jit-lookup")
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    # Request a mode different from the active one, including for nested builds.
    multiply = Mock(wraps=field._multiply.kernel.resolve)
    monkeypatch.setattr(field._multiply.kernel, "resolve", multiply)
    divide = field._divide.kernel.resolve("python-calculate")
    multiply.assert_called_with("python-calculate")
    field.compile("jit-calculate")
    assert divide(7, 8) == 5
    with pytest.raises(ZeroDivisionError):
        divide(1, 0)


def test_operation_kernel_ownership():
    field = galois.GF(11)
    assert issubclass(ScalarKernel, KernelDispatcher)
    assert not issubclass(_ufunc.UFunc, KernelDispatcher)
    for op in (field._add, field._negative, field._multiply, field._power, field._log):
        assert isinstance(op, _ufunc.ScalarUFunc)
        assert isinstance(op.kernel, ScalarKernel)
        assert op.kernel.domain is op.domain is field
    assert isinstance(field._positive_power, ScalarKernel)
    assert field._positive_power.domain is field
    assert field._positive_power._scalar.domain is field
    for op in (field._square, field._sqrt, field._divmod, field._remainder, field._matmul):
        assert isinstance(op, _ufunc.UFunc)
        for attr in ("kernel", "resolve", "call_only", "ufunc"):
            assert not hasattr(op, attr)


def test_kernel_configuration():
    field = galois.GF(11)
    for arity in (0, 3, True, 1.0):
        with pytest.raises(ValueError, match="arity"):
            ScalarKernel(field, arity=arity, calculate=_modular.multiply)
    with pytest.raises(ValueError):
        ScalarKernel(field, arity=2, native=np.multiply, lookup=_lookup.multiply)
    with pytest.raises(ValueError):
        ScalarKernel(field, arity=1, native=np.multiply)
    with pytest.raises(TypeError):
        ScalarKernel(field, arity=2, calculate=42)

    kernel = field._multiply.kernel
    saved = kernel.resolve("python-calculate")
    for attr in ("arity", "native", "calculate", "lookup"):
        with pytest.raises(AttributeError):
            setattr(kernel, attr, None)
    assert kernel.calculate is _modular.multiply
    assert kernel.lookup is _lookup.multiply
    assert kernel.resolve("python-calculate") is saved
    assert saved(7, 8) == 1


def test_native_kernel_bypasses_caches(monkeypatch):
    field = galois.GF(16, compile="jit-calculate")
    monkeypatch.setattr(field, "_tables", None)
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    monkeypatch.setattr(field, "_lookup_kernel_cache", {})
    for mode in field.ufunc_modes:
        assert field._add.kernel.resolve(mode) is np.bitwise_xor
    assert type(field._add.kernel.call_only("python-calculate")(1, 2)) is int
    assert field._tables is None
    assert not field._calculate_kernel_cache
    assert not field._lookup_kernel_cache


def test_scalar_factory_identity_and_arity():
    class Factory:
        __hash__ = None

        def __eq__(self, other):
            return isinstance(other, Factory)

        def __call__(self, field, mode):
            return lambda a, b=0: (a + b) % field.order

    field = galois.GF(11)
    factory = Factory()

    def resolve(arity, calculate, **kwargs):
        return ScalarKernel(field, arity=arity, calculate=calculate, **kwargs).resolve("python-calculate")

    unary = resolve(1, factory)
    binary = resolve(2, factory)
    assert unary(7) == 7
    assert binary(7, 8) == 4
    assert resolve(2, factory) is binary
    assert resolve(2, Factory()) is not binary
    assert resolve(2, factory, reorderable=True) is not binary


@pytest.mark.parametrize("mode", ["python-calculate", "jit-calculate"])
def test_scalar_dependency_reuse(mode, monkeypatch):
    field = galois.GF(11, compile="jit-lookup")
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    factory = Mock(wraps=_modular.reciprocal)
    kernel = ScalarKernel(field, arity=1, calculate=factory)
    monkeypatch.setattr(field._reciprocal, "kernel", kernel)

    divide = field._divide.kernel.resolve(mode)
    power = field._power.kernel.resolve(mode)
    scalar = kernel.resolve_scalar(mode)
    assert ScalarKernel(field, arity=1, calculate=factory).resolve_scalar(mode) is scalar
    factory.assert_called_once_with(field, mode)
    assert kernel.resolve(mode) is not scalar
    assert ScalarKernel(field, arity=1, calculate=_modular.negative).resolve_scalar(mode) is not scalar
    if mode == "jit-calculate":
        assert kernel.resolve_scalar("jit-lookup") is scalar

    field.compile("python-calculate")
    assert scalar(3) == divide(1, 3) == power(3, -1) == 4
    with pytest.raises(ZeroDivisionError):
        divide(0, 0)
    with pytest.raises(ZeroDivisionError):
        power(0, -1)


def test_scalar_dependency_modes():
    field = galois.GF(11, compile="jit-lookup")
    kernel = field._reciprocal.kernel
    lookup = kernel.resolve_scalar("jit-lookup")
    calculate = kernel.resolve_scalar("jit-calculate")
    python = kernel.resolve_scalar("python-calculate")
    assert lookup is not calculate and calculate is not python
    field.compile("python-calculate")
    assert lookup(3) == calculate(3) == python(3) == 4
    assert kernel.resolve_scalar("jit-lookup") is lookup


def test_scalar_dependency_retry(monkeypatch):
    field = galois.GF(11)
    monkeypatch.setattr(field, "_calculate_kernel_cache", {})
    factory = Mock(side_effect=[RuntimeError("factory failed"), _modular.reciprocal(field, "jit-calculate")])
    kernel = ScalarKernel(field, arity=1, calculate=factory)
    with pytest.raises(RuntimeError, match="factory failed"):
        kernel.resolve_scalar("jit-calculate")
    assert not field._calculate_kernel_cache
    scalar = kernel.resolve_scalar("jit-calculate")
    assert scalar(3) == 4
    assert kernel.resolve_scalar("jit-calculate") is scalar
    assert factory.call_count == 2
