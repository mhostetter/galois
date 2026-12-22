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
