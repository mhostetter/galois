"""
Test Poly from int behavior.
"""

import numpy as np
import pytest

import galois

from ._helpers import FIELDS


def test_exceptions():
    with pytest.raises(TypeError):
        galois.Poly.Int(5.0)
    with pytest.raises(TypeError):
        galois.Poly.Int(5, field=type(galois.Array))

    with pytest.raises(ValueError):
        galois.Poly.Int(-1)


@pytest.mark.parametrize("field", FIELDS)
def test_construction(field):
    integer = field.order + 1  # Corresponds to p(x) = x + 1
    p = galois.Poly.Int(integer, field=field)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == 1
    assert np.array_equal(p.nonzero_degrees, [1, 0])
    assert np.array_equal(p.nonzero_coeffs, [1, 1])
    assert np.array_equal(p.degrees, [1, 0])
    assert np.array_equal(p.coeffs, [1, 1])
    assert int(p) == integer
