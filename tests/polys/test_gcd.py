"""
Test galois.gcd().
"""

import pytest

import galois


def test_exceptions():
    a = galois.Poly.Degrees([10, 9, 8, 6, 5, 4, 0])
    b = galois.Poly.Degrees([9, 6, 5, 3, 2, 0])

    with pytest.raises(TypeError):
        galois.gcd(a.coeffs, b)
    with pytest.raises(TypeError):
        galois.gcd(a, b.coeffs)

    with pytest.raises(ValueError):
        galois.gcd(a, galois.Poly(b.coeffs, field=galois.GF(3)))


def test_vectors(poly_egcd):
    GF, X, Y, D = poly_egcd["GF"], poly_egcd["X"], poly_egcd["Y"], poly_egcd["D"]
    for x, y, d_truth in zip(X, Y, D):
        d = galois.gcd(x, y)
        assert d == d_truth
        assert isinstance(d, galois.Poly)
        assert d.field is GF
        assert type(d.coeffs) is GF
