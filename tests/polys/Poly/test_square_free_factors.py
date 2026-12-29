"""
Test Poly square free factors behavior.
"""

import pytest

import galois

from ._helpers import multiply_factors


def test_exceptions():
    GF = galois.GF(5)
    with pytest.raises(ValueError):
        galois.Poly([2, 0, 2, 4], field=GF).square_free_factors()
    with pytest.raises(ValueError):
        galois.Poly([2], field=GF).square_free_factors()


def test_known_factorizations():
    a = galois.irreducible_poly(2, 1, method="random")
    b = galois.irreducible_poly(2, 4, method="random")
    c = galois.irreducible_poly(2, 3, method="random")
    f = a * b * c**3
    assert f.square_free_factors() == ([a * b, c], [1, 3])

    a = galois.irreducible_poly(5, 1, method="random")
    b = galois.irreducible_poly(5, 4, method="random")
    c = galois.irreducible_poly(5, 3, method="random")
    f = a * b * c**3
    assert f.square_free_factors() == ([a * b, c], [1, 3])

    a = galois.irreducible_poly(2**2, 1, method="random")
    b = galois.irreducible_poly(2**2, 4, method="random")
    c = galois.irreducible_poly(2**2, 3, method="random")
    f = a * b * c**3
    assert f.square_free_factors() == ([a * b, c], [1, 3])

    a = galois.irreducible_poly(5**2, 1, method="random")
    b = galois.irreducible_poly(5**2, 4, method="random")
    c = galois.irreducible_poly(5**2, 3, method="random")
    f = a * b * c**3
    assert f.square_free_factors() == ([a * b, c], [1, 3])


def test_random_polynomials():
    GF = galois.GF(2)
    f = galois.Poly.Random(10, field=GF)
    f //= f.coeffs[0]  # Make monic
    factors, multiplicities = f.square_free_factors()
    assert f == multiply_factors(factors, multiplicities)

    GF = galois.GF(5)
    f = galois.Poly.Random(10, field=GF)
    f //= f.coeffs[0]  # Make monic
    factors, multiplicities = f.square_free_factors()
    assert f == multiply_factors(factors, multiplicities)

    GF = galois.GF(2**2)
    f = galois.Poly.Random(10, field=GF)
    f //= f.coeffs[0]  # Make monic
    factors, multiplicities = f.square_free_factors()
    assert f == multiply_factors(factors, multiplicities)

    GF = galois.GF(5**2)
    f = galois.Poly.Random(10, field=GF)
    f //= f.coeffs[0]  # Make monic
    factors, multiplicities = f.square_free_factors()
    assert f == multiply_factors(factors, multiplicities)
