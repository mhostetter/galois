"""
Test galois.irreducible_polys().
"""

import numpy as np
import pytest

import galois

from .test_vectors.luts.irreducible_polys import IRREDUCIBLE_POLYS


def test_exceptions():
    with pytest.raises(TypeError):
        next(galois.irreducible_polys(2.0, 3))
    with pytest.raises(TypeError):
        next(galois.irreducible_polys(2, 3.0))
    with pytest.raises(TypeError):
        next(galois.irreducible_polys(2, 3, terms=2.0))
    with pytest.raises(TypeError):
        next(galois.irreducible_polys(2, 3, reverse=1))

    with pytest.raises(ValueError):
        next(galois.irreducible_polys(2**2 * 3**2, 3))
    with pytest.raises(ValueError):
        next(galois.irreducible_polys(2, -1))
    with pytest.raises(ValueError):
        next(galois.irreducible_polys(2, 3, terms=6))
    with pytest.raises(ValueError):
        next(galois.irreducible_polys(2, 3, terms="invalid-argument"))


@pytest.mark.parametrize("order,degree,polys", IRREDUCIBLE_POLYS)
def test_vectors(order, degree, polys):
    assert [f.coeffs.tolist() for f in galois.irreducible_polys(order, degree)] == polys


@pytest.mark.parametrize("order,degree,polys", IRREDUCIBLE_POLYS)
def test_specific_terms(order, degree, polys):
    all_polys = []
    for terms in range(1, degree + 2):
        new_polys = list(galois.irreducible_polys(order, degree, terms=terms))
        assert all(p.nonzero_coeffs.size == terms for p in new_polys)
        all_polys += new_polys
    all_polys = [p.coeffs.tolist() for p in sorted(all_polys, key=int)]
    assert all_polys == polys


def test_no_match():
    with pytest.raises(RuntimeError):
        galois.irreducible_poly(2, 3, terms=2)

    assert not list(galois.irreducible_polys(2, 3, terms=2))


@pytest.mark.parametrize("order,degree,polys", IRREDUCIBLE_POLYS)
def test_minimum_terms(order, degree, polys):
    min_terms = min(np.count_nonzero(f) for f in polys)
    min_term_polys = [f for f in polys if np.count_nonzero(f) == min_terms]
    assert [f.coeffs.tolist() for f in galois.irreducible_polys(order, degree, terms="min")] == min_term_polys

    f = galois.irreducible_poly(order, degree, terms="min", method="random")
    assert f.coeffs.tolist() in min_term_polys
