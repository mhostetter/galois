"""
Test Poly multiply behavior.
"""

import pytest

import galois


def test_vectors(poly_multiply):
    GF, X, Y, Z = poly_multiply["GF"], poly_multiply["X"], poly_multiply["Y"], poly_multiply["Z"]
    for x, y, z_truth in zip(X, Y, Z):
        z = x * y
        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field is GF
        assert type(z.coeffs) is GF


def test_reflected(poly_multiply):
    GF = poly_multiply["GF"]
    a = GF.Random()
    b_poly = galois.Poly.Random(5, field=GF)
    assert a * b_poly == galois.Poly(a) * b_poly


def test_scalar(poly_scalar_multiply):
    GF, X, Y, Z = (
        poly_scalar_multiply["GF"],
        poly_scalar_multiply["X"],
        poly_scalar_multiply["Y"],
        poly_scalar_multiply["Z"],
    )
    for x, y, z_truth in zip(X, Y, Z):
        z = x * y
        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field is GF
        assert type(z.coeffs) is GF

        z = y * x
        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field is GF
        assert type(z.coeffs) is GF


def test_multiply_with_poly_like():
    GF = galois.GF(3)
    f = galois.Poly.Random(5, field=GF)
    e = GF.Random(low=1)  # Random field element
    g_e = galois.Poly(e)
    assert f * e == f * g_e
    assert e * f == g_e * f

    # Not a 0-D FieldArray
    with pytest.raises(ValueError):
        f * GF.Random(3, low=1)
    with pytest.raises(ValueError):
        GF.Random(3, low=1) * f
