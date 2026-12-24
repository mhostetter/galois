"""
Exercise shared class initialization without supplying any finite-field metadata.
"""

import numpy as np
import pytest

import galois
from galois._domains._meta import ArrayMeta


def test_domain_initialization():
    class Domain(galois.Array, characteristic=12, order=12):
        pass

    class Other(galois.Array, characteristic=12, order=12):
        pass

    assert type(Domain) is ArrayMeta
    assert Domain.characteristic == Domain.order == 12
    assert Domain.dtypes == [np.uint8, np.uint16, np.uint32, np.int8, np.int16, np.int32, np.int64]
    assert Domain._calculate_kernel_cache is not Other._calculate_kernel_cache
    assert Domain._lookup_kernel_cache is not Other._lookup_kernel_cache
    assert Domain.ufunc_modes is not Other.ufunc_modes
    assert Domain.ufunc_modes == []
    assert Domain.ufunc_mode is Domain.default_ufunc_mode is None
    for name in ("degree", "irreducible_poly", "primitive_element", "prime_subfield", "units", "is_prime_field"):
        assert name not in dir(Domain)
        assert not hasattr(Domain, name)
        assert not hasattr(Domain, "_" + name)
    for name in ("_tables", "_ufuncs", "_functions", "_multiply"):
        assert not hasattr(Domain, name)

    Domain._ufunc_modes = ["python-calculate"]
    Domain._default_ufunc_mode = "python-calculate"
    Domain.compile("auto")
    assert Domain.ufunc_mode == "python-calculate"
    with pytest.raises(ValueError):
        Domain.compile("jit-lookup")
    assert Other.ufunc_mode is None


def test_storage_without_field_arithmetic():
    class Domain(galois.Array, characteristic=3, order=3**20):
        pass

    field = galois.GF(3**20)
    assert Domain.dtypes == [np.uint32, np.int64]
    assert field.dtypes == [np.object_]
    assert Domain._calculate_kernel_cache is not field._calculate_kernel_cache
