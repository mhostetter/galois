"""
Keyword contracts for overridden NumPy ufuncs.
"""

import numpy as np
import pytest

import galois


def test_outputs_and_masks():
    field = galois.GF(7)
    a = field([1, 2, 3])
    for out in (None, (None,)):
        result = np.add(a, a, out=out, dtype=None)
        assert type(result) is field and result.dtype == a.dtype
        assert result.tolist() == [2, 4, 6]

    out = field.Ones(6)[::2]
    assert np.add(a, a, out, where=[True, False, True]) is out
    assert out.tolist() == [2, 1, 6]
    assert np.add(a, a, out=a, casting="unsafe") is a
    assert a.tolist() == [2, 4, 6]


@pytest.mark.parametrize("name, expected", [("sum", 6), ("prod", 6), ("cumsum", [1, 3, 6]), ("cumprod", [1, 2, 6])])
def test_wrappers(name, expected):
    field = galois.GF(7)
    a = field([1, 2, 3])
    for result in (getattr(np, name)(a), getattr(a, name)(dtype=None, out=None)):
        assert type(result) is field and result.dtype == a.dtype
        assert result.tolist() == expected
    out = field.Zeros(np.shape(expected))
    assert getattr(np, name)(a, axis=0, dtype=None, out=out) is out
    assert out.tolist() == expected


def test_indexed_methods():
    a = galois.GF(7)([1, 2, 3])
    assert np.add.reduceat(a, [0, 2], axis=0, dtype=None).tolist() == [3, 3]
    assert np.add.at(a, [0, 0], a[1:]) is None
    assert a.tolist() == [6, 2, 3]
