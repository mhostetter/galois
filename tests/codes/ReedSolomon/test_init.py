"""
Test ReedSolomon construction and properties.
"""

import numpy as np
import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.ReedSolomon(15.0, 7)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, d=9.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, field=2**4)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, alpha=2.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, c=1.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, systematic=1)

    with pytest.raises(ValueError):
        galois.ReedSolomon(14, 7)
    with pytest.raises(ValueError):
        galois.ReedSolomon(15, 12, 3)
    with pytest.raises(ValueError):
        galois.ReedSolomon(15, 11, 4)
    with pytest.raises(ValueError):
        galois.ReedSolomon(15, 7, field=galois.GF(2**2))


def test_properties(reed_solomon_codes):
    rs = reed_solomon_codes["code"]

    assert rs.n == reed_solomon_codes["n"]
    assert rs.k == reed_solomon_codes["k"]
    assert rs.d == reed_solomon_codes["d"]

    assert rs.is_systematic == reed_solomon_codes["is_systematic"]
    assert rs.is_primitive == reed_solomon_codes["is_primitive"]
    assert rs.is_narrow_sense == reed_solomon_codes["is_narrow_sense"]

    assert isinstance(rs.alpha, rs.field)
    assert rs.alpha == reed_solomon_codes["alpha"]

    assert rs.c == reed_solomon_codes["c"]

    assert isinstance(rs.generator_poly, galois.Poly)
    assert rs.generator_poly == reed_solomon_codes["generator_poly"]
    assert rs.generator_poly.field is rs.field

    # Test roots are zeros of the generator polynomial in the extension field
    assert np.all(rs.generator_poly(rs.roots) == 0)

    assert isinstance(rs.G, rs.field)
    assert np.array_equal(rs.G, reed_solomon_codes["G"])

    assert isinstance(rs.H, rs.field)
    assert np.array_equal(rs.H, reed_solomon_codes["H"])
