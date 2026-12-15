"""
Test Poly one behavior.
"""

import numpy as np
import pytest

import galois

from ._helpers import FIELDS


def test_exceptions():
    with pytest.raises(TypeError):
        galois.Poly(1, field=type(galois.Array))


@pytest.mark.parametrize("field", FIELDS)
def test_construction(field):
    p = galois.Poly(1, field=field)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == 0
    assert np.array_equal(p.nonzero_degrees, [0])
    assert np.array_equal(p.nonzero_coeffs, [1])
    assert np.array_equal(p.degrees, [0])
    assert np.array_equal(p.coeffs, [1])
    assert int(p) == 1
    assert str(p) == "1"
