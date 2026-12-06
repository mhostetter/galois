"""
Test Poly add behavior.
"""

import pytest

import galois


def test_vectors(poly_add):
    GF, X, Y, Z = poly_add["GF"], poly_add["X"], poly_add["Y"], poly_add["Z"]
    for x, y, z_truth in zip(X, Y, Z):
        z = x + y
        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field is GF
        assert type(z.coeffs) is GF


def test_reflected(poly_add):
    GF = poly_add["GF"]
    a = GF.Random()
    b_poly = galois.Poly.Random(5, field=GF)
    assert a + b_poly == galois.Poly(a) + b_poly


def test_add_with_poly_like():
    GF = galois.GF(3)
    f = galois.Poly.Random(5, field=GF)
    e = GF.Random(low=1)  # Random field element
    g_e = galois.Poly(e)
    assert f + e == f + g_e
    assert e + f == g_e + f

    # Not a FieldArray
    with pytest.raises(TypeError):
        f + 1
    with pytest.raises(TypeError):
        1 + f

    # Not a 0-D FieldArray
    with pytest.raises(ValueError):
        f + GF.Random(3, low=1)
    with pytest.raises(ValueError):
        GF.Random(3, low=1) + f


def test_in_place_addition_preserves_original():
    GF = galois.GF(7)
    f = galois.Poly([1, 2, 3], field=GF)
    h = f
    f += GF(1)
    assert f == galois.Poly([1, 2, 4], field=GF)
    assert h == galois.Poly([1, 2, 3], field=GF)
