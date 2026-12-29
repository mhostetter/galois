"""
Test Poly factors behavior.
"""

import random

import pytest

import galois

from ..test_vectors.luts.poly_factors import POLY_FACTORS
from ._helpers import multiply_factors


def test_exceptions():
    GF = galois.GF(5)
    with pytest.raises(TypeError):
        galois.factors([1, 0, 2, 4])

    with pytest.raises(ValueError):
        galois.factors(galois.Poly([2, 0, 2, 4], field=GF))
    with pytest.raises(ValueError):
        galois.factors(galois.Poly([2], field=GF))

    with pytest.raises(ValueError):
        galois.Poly([2, 0, 2, 4], field=GF).factors()
    with pytest.raises(ValueError):
        galois.Poly([2], field=GF).factors()


def test_known_factorizations():
    g0, g1, g2 = galois.conway_poly(2, 3), galois.conway_poly(2, 4), galois.conway_poly(2, 5)
    k0, k1, k2 = 2, 3, 4
    f = g0**k0 * g1**k1 * g2**k2
    factors, multiplicities = galois.factors(f) if random.choice([True, False]) else f.factors()
    assert factors == [g0, g1, g2]
    assert multiplicities == [k0, k1, k2]

    g0, g1, g2 = galois.conway_poly(3, 3), galois.conway_poly(3, 4), galois.conway_poly(3, 5)
    k0, k1, k2 = 3, 4, 6
    f = g0**k0 * g1**k1 * g2**k2
    factors, multiplicities = galois.factors(f)
    assert factors == [g0, g1, g2]
    assert multiplicities == [k0, k1, k2]


def test_random_polynomials():
    for _ in range(5):
        f = galois.Poly.Random(random.randint(10, 50))
        factors, multiplicities = galois.factors(f) if random.choice([True, False]) else f.factors()
        assert f == multiply_factors(factors, multiplicities)

    GF = galois.GF(5)
    for _ in range(5):
        f = galois.Poly.Random(random.randint(10, 50), field=GF)
        f //= f.coeffs[0]  # Make monic
        factors, multiplicities = galois.factors(f) if random.choice([True, False]) else f.factors()
        assert f == multiply_factors(factors, multiplicities)


@pytest.mark.parametrize("characteristic,degree,lut", POLY_FACTORS)
def test_vectors(characteristic, degree, lut):
    GF = galois.GF(characteristic**degree)

    for item in lut:
        a = galois.Poly(item[0], field=GF)
        factors = [galois.Poly(f, field=GF) for f in item[1]]
        multiplicities = item[2]

        # Sort the Sage output to be ordered similarly to `galois`
        factors, multiplicities = zip(*sorted(zip(factors, multiplicities), key=lambda item: int(item[0])))
        factors, multiplicities = list(factors), list(multiplicities)

        if random.choice([True, False]):
            assert galois.factors(a) == (factors, multiplicities)
        else:
            assert a.factors() == (factors, multiplicities)
