"""
Test galois.irreducible_poly().
"""

import time

import pytest

import galois

from .test_vectors.luts.irreducible_polys import IRREDUCIBLE_POLYS
from .test_vectors.luts.irreducible_polys_min import IRREDUCIBLE_POLYS_MIN


def test_exceptions():
    with pytest.raises(TypeError):
        galois.irreducible_poly(2.0, 3)
    with pytest.raises(TypeError):
        galois.irreducible_poly(2, 3.0)
    with pytest.raises(TypeError):
        galois.irreducible_poly(2, 3, terms=2.0)

    with pytest.raises(ValueError):
        galois.irreducible_poly(2**2 * 3**2, 3)
    with pytest.raises(ValueError):
        galois.irreducible_poly(2, 0)
    with pytest.raises(ValueError):
        galois.irreducible_poly(2, 3, terms=6)
    with pytest.raises(ValueError):
        galois.irreducible_poly(2, 3, terms="invalid-argument")
    with pytest.raises(ValueError):
        galois.irreducible_poly(2, 3, method="invalid-argument")


@pytest.mark.parametrize("order,degree,polys", IRREDUCIBLE_POLYS)
def test_minimum(order, degree, polys):
    assert galois.irreducible_poly(order, degree).coeffs.tolist() == polys[0]


@pytest.mark.parametrize("order,degree,polys", IRREDUCIBLE_POLYS)
def test_maximum(order, degree, polys):
    assert galois.irreducible_poly(order, degree, method="max").coeffs.tolist() == polys[-1]


@pytest.mark.parametrize("order,degree,polys", IRREDUCIBLE_POLYS)
def test_random(order, degree, polys):
    assert galois.irreducible_poly(order, degree, method="random").coeffs.tolist() in polys


@pytest.mark.parametrize("order,degree,polys", IRREDUCIBLE_POLYS_MIN)
def test_minimum_terms_from_database(order, degree, polys):
    tick = time.time()
    p = galois.irreducible_poly(order, degree, terms="min")
    tock = time.time()
    assert tock - tick < 1.0
    db_degrees = p.nonzero_degrees.tolist()
    db_coeffs = p.nonzero_coeffs.tolist()
    exp_degrees, exp_coeffs = polys
    assert db_degrees == exp_degrees and db_coeffs == exp_coeffs


@pytest.mark.parametrize("order", [2**32, 2147483647, 36893488147419103183])
def test_random_terms_large_order(order):
    p = galois.irreducible_poly(order, 3, terms=3, method="random")
    assert p.field is galois.GF(order)
    assert p.degree == 3
    assert p.nonzero_coeffs.size == 3
    assert p.is_irreducible()
