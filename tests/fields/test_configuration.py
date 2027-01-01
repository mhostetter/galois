"""
Regression tests for field initialization and arithmetic configuration.
"""

import subprocess
import sys

import numpy as np
import pytest

import galois
from galois._fields import _factory, _meta


@pytest.mark.parametrize(
    "order, dtypes, default",
    [
        (2, [np.uint8, np.uint16, np.uint32, np.int8, np.int16, np.int32, np.int64], "jit-calculate"),
        (2**8, [np.uint8, np.uint16, np.uint32, np.int16, np.int32, np.int64], "jit-lookup"),
        (257, [np.uint16, np.uint32, np.int16, np.int32, np.int64], "jit-lookup"),
        (2**32, [np.uint32, np.int64], "jit-calculate"),
        (2**63, [np.int64], "jit-calculate"),
        (2**64, [np.object_], "python-calculate"),
        (3**19, [np.uint32, np.int32, np.int64], "jit-calculate"),
        (3**20, [np.object_], "python-calculate"),
        (2**100, [np.object_], "python-calculate"),
    ],
)
def test_storage_and_modes(order, dtypes, default):
    field = galois.GF(order)
    assert field.dtypes == dtypes
    assert field(1).dtype == dtypes[0]
    assert field.default_ufunc_mode == default
    assert field(order - 1, dtype=dtypes[-1]).dtype == dtypes[-1]
    if np.int8 not in dtypes:
        with pytest.raises(TypeError):
            field(1, dtype=np.int8)
    if default == "python-calculate":
        assert field.ufunc_modes == ["python-calculate"]
    elif order == 2:
        assert field.ufunc_modes == ["jit-calculate", "python-calculate"]
    else:
        assert field.ufunc_modes == ["jit-lookup", "jit-calculate", "python-calculate"]


def test_class_properties():
    assert repr(galois.Array) == "<class 'galois.Array'>"
    assert repr(galois.FieldArray) == "<class 'galois.FieldArray'>"
    assert repr(galois.GF2) == "<class 'galois.GF(2, primitive_element='1', irreducible_poly='x + 1')'>"
    assert galois.GF2.prime_subfield is galois.GF2
    assert int(galois.GF2.irreducible_poly) == 3

    field = galois.GF(16, primitive_element=4)
    assert field is galois.GF(2, 4, irreducible_poly=19, primitive_element="x^2")
    assert field is not galois.GF(16)
    assert repr(field) == "<class 'galois.GF(2^4, primitive_element='x^2', irreducible_poly='x^4 + x + 1')'>"
    assert type(field.primitive_element) is field
    assert int(field.primitive_element) == 4
    assert isinstance(field.irreducible_poly, galois.Poly)
    assert field.irreducible_poly.field is field.prime_subfield
    assert type(field.units) is field
    assert field.units.tolist() == list(range(1, 16))
    for name in ("degree", "irreducible_poly", "primitive_element", "units", "default_ufunc_mode"):
        assert name in dir(galois.FieldArray) and name in dir(field)
        with pytest.raises(AttributeError):
            setattr(field, name, None)


def test_array_hierarchy():
    assert galois.Array.__bases__ == (np.ndarray,)
    assert galois.FieldArray.__bases__ == (galois.Array,)
    for base in (galois.Array, galois.FieldArray):
        assert base.ufunc_mode is None
        assert base.default_ufunc_mode is None
        assert base.ufunc_modes == []
        assert "_ufuncs" not in vars(base)
        assert "_functions" not in vars(base)
    for order in (2, 3, 11, 257, 16, 256, 9, 3**5, 2**100):
        field = galois.GF(order)
        assert field.__bases__ == (galois.FieldArray,)
        assert field.prime_subfield is galois.GF(field.characteristic)
        element = field(1)
        for base in (field, galois.FieldArray, galois.Array, np.ndarray):
            assert isinstance(element, base)


def test_fresh_import_and_lookup_lifecycle():
    # A fresh interpreter guarantees that no earlier tests have populated the factory or lookup caches.
    code = """
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import galois
from galois._fields import _factory, _meta

assert len(galois.GF2._ufuncs) == 14 and len(galois.GF2._functions) == 12
assert not galois.GF2._calculate_kernel_cache
assert not galois.GF2._lookup_kernel_cache
assert galois.GF2._tables is None
assert galois.GF2.prime_subfield is galois.GF2
assert galois.GF2.irreducible_poly.field is galois.GF2
assert int(galois.GF2.irreducible_poly) == 3
assert galois.Poly(3).field is galois.GF2
assert galois.GF2.irreducible_poly ** 2 == galois.Poly("x^2 + 1")
assert galois.GF(2) is galois.GF2
assert galois.GF2._tables is None
assert int(galois.GF2(1) + galois.GF2(1)) == 0

# The factory later evaluates a polynomial, so inspect the caches at registration time.
register = _meta.register_operations

def check_registration(field):
    register(field)
    assert not field._calculate_kernel_cache and not field._lookup_kernel_cache
    assert field._tables is None and field.ufunc_mode is None
    assert field.default_ufunc_mode == "jit-lookup"
    assert field.prime_subfield is field
    assert "_irreducible_poly" not in vars(field)
    assert field not in _factory._GF_prime._classes.values()
    assert not hasattr(_factory, field.__name__)

with patch.object(_meta, "register_operations", side_effect=check_registration) as registration:
    field = galois.GF(11, compile="jit-calculate")
    registration.assert_called_once_with(field)
assert getattr(_factory, field.__name__) is field
assert "_tables" in vars(field) and field._tables is None
assert int(field(7) * field(8)) == 1
assert field._tables is None and not field._lookup_kernel_cache
start = Barrier(4, timeout=30)

def switch(_):
    start.wait()
    field.compile("jit-lookup")
    return field._tables

with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(switch, range(4)))
tables = field._tables
assert tables is not None and all(result is tables for result in results)
assert len(tables.exp) == 22
assert len(tables.log) == len(tables.zech_log) == 11
assert tables.zech_e == 5
assert int(field(7) * field(8)) == 1
kernel = field._multiply.kernel.resolve(field.ufunc_mode)
field.compile("python-calculate")
assert field._tables is tables
assert kernel(7, 8) == 1
field.compile("jit-lookup")
assert field._tables is tables and field._multiply.kernel.resolve(field.ufunc_mode) is kernel

# Check the inclusive threshold without allocating large lookup tables.
for degree, default in [(20, "jit-lookup"), (21, "jit-calculate")]:
    binary = galois.GF(2, degree, compile="jit-calculate")
    assert binary.default_ufunc_mode == default
    assert binary.ufunc_modes == ["jit-lookup", "jit-calculate", "python-calculate"]
    assert binary.ufunc_mode == "jit-calculate" and binary._tables is None

for order in (256, 27, 2**100):
    extension = galois.GF(order)
    assert extension.prime_subfield is galois.GF(extension.characteristic)
    assert int(extension(1) * extension(2)) == 2
"""
    # Allow cold Numba compilation on slow CI workers while bounding initialization deadlocks.
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


def test_registration_failure_and_retry(monkeypatch):
    # Isolate the factory cache and module binding even if another test used this field.
    name = "FieldArray_7_5"
    monkeypatch.setattr(_factory._GF_prime, "_classes", {})
    monkeypatch.setattr(_factory, name, None, raising=False)

    def fail_registration(field):
        assert field._multiply.domain is field
        assert field.ufunc_mode is None
        raise RuntimeError("injected registration failure")

    with monkeypatch.context() as patch:
        patch.setattr(_meta, "register_operations", fail_registration)
        with pytest.raises(RuntimeError, match="injected registration failure"):
            galois.GF(7, primitive_element=5)

    assert not _factory._GF_prime._classes
    assert getattr(_factory, name) is None
    field = galois.GF(7, primitive_element=5, compile="python-calculate", repr="poly")
    assert getattr(_factory, name) is field
    multiply = field._multiply
    assert galois.GF(7, 1, primitive_element=5, compile="auto") is field
    assert field.element_repr == "poly"
    assert field.ufunc_mode == "jit-lookup"
    assert field._ufuncs[np.multiply] is multiply
    assert int(field(3) * field(5)) == 1
