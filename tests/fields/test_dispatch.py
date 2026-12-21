"""
Regression tests for domain dispatch and kernel specialization.
"""

from concurrent.futures import ThreadPoolExecutor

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
