"""
A pytest module to test helper verification functions.
"""

import pytest

import galois
from galois._helper import verify_polylike


def test_verify_polylike_conversion():
    GF3 = galois.GF(3)
    expected_gf2 = galois.Poly([1, 0, 1])
    expected_gf3 = galois.Poly([1, 2, 1], field=GF3)

    assert verify_polylike(5) == expected_gf2
    assert verify_polylike("x^2 + 1") == expected_gf2
    assert verify_polylike([1, 0, 1]) == expected_gf2
    assert verify_polylike((1, 0, 1)) == expected_gf2
    assert verify_polylike(expected_gf2) == expected_gf2

    assert verify_polylike("x^2 + 2x + 1", field=GF3) == expected_gf3
    assert verify_polylike([1, 2, 1], field=GF3) == expected_gf3
    assert verify_polylike(expected_gf3, field=GF3) == expected_gf3


def test_verify_polylike_optional():
    assert verify_polylike(None, optional=True) is None
    with pytest.raises(TypeError):
        verify_polylike(None)


def test_verify_polylike_invalid_type():
    with pytest.raises(TypeError):
        verify_polylike(1.5)


def test_verify_polylike_field():
    GF3 = galois.GF(3)
    p = galois.Poly([1, 0, 1])
    with pytest.raises(ValueError, match="'p'"):
        verify_polylike(
            p,
            field=GF3,
        )


def test_verify_polylike_degree():
    p = galois.Poly([1, 0, 1])
    assert verify_polylike(p, degree=2) == p
    assert verify_polylike(p, min_degree=2, max_degree=2) == p

    with pytest.raises(ValueError):
        verify_polylike(p, degree=3)
    with pytest.raises(ValueError):
        verify_polylike(p, min_degree=3)
    with pytest.raises(ValueError):
        verify_polylike(p, max_degree=1)


def test_verify_polylike_properties():
    GF3 = galois.GF(3)
    non_monic = galois.Poly([2, 0, 1], field=GF3)
    assert verify_polylike(non_monic, is_monic=False) == non_monic
    with pytest.raises(ValueError):
        verify_polylike(non_monic, is_monic=True)

    reducible = galois.Poly([1, 0, 1])  # (x + 1)^2 over GF(2)
    assert verify_polylike(reducible, is_irreducible=False) == reducible
    assert verify_polylike(reducible, is_square_free=False) == reducible
    with pytest.raises(ValueError):
        verify_polylike(reducible, is_irreducible=True)
    with pytest.raises(ValueError):
        verify_polylike(reducible, is_square_free=True)

    prim = galois.primitive_poly(2, 4)
    assert verify_polylike(prim, is_irreducible=True, is_primitive=True, is_monic=True, is_square_free=True) == prim
    with pytest.raises(ValueError):
        verify_polylike(prim, is_primitive=False)

    conway = galois.conway_poly(2, 4)
    assert verify_polylike(conway, is_conway=True, is_conway_consistent=True) == conway
    with pytest.raises(ValueError):
        verify_polylike(conway, is_conway=False)
    with pytest.raises(ValueError):
        verify_polylike(conway, is_conway_consistent=False)
