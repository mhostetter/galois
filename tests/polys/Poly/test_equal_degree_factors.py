"""
Test Poly equal degree factors behavior.
"""

import random

import pytest

import galois


def test_exceptions():
    GF = galois.GF(5)
    a = galois.Poly([1, 0, 2, 1], field=GF)
    b = galois.Poly([1, 4, 4, 4], field=GF)
    f = a * b

    with pytest.raises(TypeError):
        f.equal_degree_factors(2.0)

    with pytest.raises(ValueError):
        galois.Poly([2], field=GF).equal_degree_factors(1)
    with pytest.raises(ValueError):
        galois.Poly([2, 0, 2, 4], field=GF).equal_degree_factors(2)
    with pytest.raises(ValueError):
        f.equal_degree_factors(4)
    for degree in (0, -1):
        with pytest.raises(ValueError, match="'degree' must be positive"):
            f.equal_degree_factors(degree)


def test_max_tries():
    f = galois.Poly([1, 1, 0])
    with pytest.raises(RuntimeError):
        f.equal_degree_factors(1, max_tries=0)


def test_random_polynomials():
    GF = galois.GF(2)
    f, d, factors = create_equal_degree_poly(GF, [5, 8], [2, 4])
    assert f.equal_degree_factors(d) == factors

    GF = galois.GF(5)
    f, d, factors = create_equal_degree_poly(GF, [1, 3], [2, 4])
    assert f.equal_degree_factors(d) == factors

    GF = galois.GF(2**2)
    f, d, factors = create_equal_degree_poly(GF, [1, 4], [2, 4])
    assert f.equal_degree_factors(d) == factors

    GF = galois.GF(5**2)
    f, d, factors = create_equal_degree_poly(GF, [1, 2], [2, 4])
    assert f.equal_degree_factors(d) == factors


def test_even_characteristic():
    GF = galois.GF(2, 32)

    # Over GF(2^32), this GF(2)-irreducible quadratic splits into two linear factors.
    f = galois.Poly(galois.primitive_poly(2, 2).coeffs, field=GF)
    factors = f.equal_degree_factors(1)

    assert len(factors) == 2
    assert all(g.degree == 1 for g in factors)
    assert all(g.is_monic for g in factors)
    assert all(g.is_irreducible() for g in factors)

    product = galois.prod(*factors)
    assert product == f


def create_equal_degree_poly(GF, degree_range, factor_range):
    """
    Create a polynomial that is a product of `r` irreducible polynomials with degrees `d`.
    """
    d = random.randint(*degree_range)  # The degree of the factors
    r = random.randint(*factor_range)  # The number of factors
    f, factors = galois.Poly(1, field=GF), []

    while len(factors) < r:
        fi = galois.irreducible_poly(GF.order, d, method="random")
        if fi not in factors:
            factors.append(fi)
            f *= fi
    factors = sorted(factors, key=int)

    return f, d, factors
