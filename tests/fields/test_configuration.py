"""
Regression tests for field initialization and arithmetic configuration.
"""

import numpy as np
import pytest

import galois


@pytest.mark.parametrize(
    "order, dtypes, default",
    [
        (2, [np.uint8, np.uint16, np.uint32, np.int8, np.int16, np.int32, np.int64], "jit-calculate"),
        (2**8, [np.uint8, np.uint16, np.uint32, np.int16, np.int32, np.int64], "jit-lookup"),
        (257, [np.uint16, np.uint32, np.int16, np.int32, np.int64], "jit-lookup"),
        (2**32, [np.uint32, np.int64], "jit-calculate"),
        (3**20, [np.object_], "python-calculate"),
        (2**100, [np.object_], "python-calculate"),
    ],
)
def test_storage_and_modes(order, dtypes, default):
    field = galois.GF(order)
    assert field.dtypes == dtypes
    assert field(1).dtype == dtypes[0]
    assert field.default_ufunc_mode == default
    if default == "python-calculate":
        assert field.ufunc_modes == ["python-calculate"]
    elif order == 2:
        assert field.ufunc_modes == ["jit-calculate", "python-calculate"]
    else:
        assert field.ufunc_modes == ["jit-lookup", "jit-calculate", "python-calculate"]


def test_array_hierarchy():
    assert galois.Array.__bases__ == (np.ndarray,)
    assert galois.FieldArray.__bases__ == (galois.Array,)
    for base in (galois.Array, galois.FieldArray):
        assert "_ufuncs" not in vars(base)
        assert "_functions" not in vars(base)
    for order in (2, 3, 11, 257, 16, 256, 9, 3**5, 2**100):
        field = galois.GF(order)
        assert field.__bases__ == (galois.FieldArray,)
        assert field.prime_subfield is galois.GF(field.characteristic)
        element = field(1)
        for base in (field, galois.FieldArray, galois.Array, np.ndarray):
            assert isinstance(element, base)
