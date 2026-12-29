"""
Test Poly distinct degree factors behavior.
"""

import random

import pytest

import galois


def test_exceptions():
    GF = galois.GF(5)
    with pytest.raises(ValueError):
        galois.Poly([2, 0, 2, 4], field=GF).distinct_degree_factors()
    with pytest.raises(ValueError):
        galois.Poly([2], field=GF).distinct_degree_factors()


def test_random_polynomials():
    GF = galois.GF(2)
    f, factors, degrees = create_distinct_degree_poly(GF, [2, 2, 3])
    assert f.distinct_degree_factors() == (factors, degrees)

    GF = galois.GF(5)
    f, factors, degrees = create_distinct_degree_poly(GF, [5, 5, 5])
    assert f.distinct_degree_factors() == (factors, degrees)

    GF = galois.GF(2**2)
    f, factors, degrees = create_distinct_degree_poly(GF, [3, 5, 5])
    assert f.distinct_degree_factors() == (factors, degrees)

    GF = galois.GF(5**2)
    f, factors, degrees = create_distinct_degree_poly(GF, [3, 5, 5])
    assert f.distinct_degree_factors() == (factors, degrees)


def create_distinct_degree_poly(GF, max_factors):
    """
    Create a polynomial that is a product of irreducible polynomials with degrees 1, 3, and 4.
    """
    f1, factors_1 = galois.Poly(1, field=GF), []
    while len(factors_1) < random.randint(1, max_factors[0]):
        f = galois.irreducible_poly(GF.order, 1, method="random")
        if f not in factors_1:
            factors_1.append(f)
            f1 *= f

    f3, factors_3 = galois.Poly(1, field=GF), []
    while len(factors_3) < random.randint(1, max_factors[1]):
        f = galois.irreducible_poly(GF.order, 3, method="random")
        if f not in factors_3:
            factors_3.append(f)
            f3 *= f

    f4, factors_4 = galois.Poly(1, field=GF), []
    while len(factors_4) < random.randint(1, max_factors[2]):
        f = galois.irreducible_poly(GF.order, 4, method="random")
        if f not in factors_4:
            factors_4.append(f)
            f4 *= f

    factors = [f1, f3, f4]
    degrees = [1, 3, 4]
    f = f1 * f3 * f4

    return f, factors, degrees
