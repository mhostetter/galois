"""
Test galois.egcd().
"""

import pytest

import galois


def test_exceptions():
    a = galois.Poly.Degrees([10, 9, 8, 6, 5, 4, 0])
    b = galois.Poly.Degrees([9, 6, 5, 3, 2, 0])

    with pytest.raises(TypeError):
        galois.egcd(a.coeffs, b)
    with pytest.raises(TypeError):
        galois.egcd(a, b.coeffs)

    with pytest.raises(ValueError):
        galois.egcd(a, galois.Poly(b.coeffs, field=galois.GF(3)))


def test_vectors(poly_egcd):
    GF, X, Y, D, S, T = poly_egcd["GF"], poly_egcd["X"], poly_egcd["Y"], poly_egcd["D"], poly_egcd["S"], poly_egcd["T"]
    for x, y, d_truth, s_truth, t_truth in zip(X, Y, D, S, T):
        d, s, t = galois.egcd(x, y)

        assert d == d_truth
        assert isinstance(d, galois.Poly)
        assert d.field is GF
        assert type(d.coeffs) is GF

        assert s == s_truth
        assert isinstance(s, galois.Poly)
        assert s.field is GF
        assert type(s.coeffs) is GF

        assert t == t_truth
        assert isinstance(t, galois.Poly)
        assert t.field is GF
        assert type(t.coeffs) is GF
