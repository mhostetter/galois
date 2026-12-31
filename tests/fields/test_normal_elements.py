"""
A pytest module to test generating normal elements.
"""

import random

import pytest

import galois

from .test_vectors.luts.normal_elements import NORMAL_ELEMENTS


def test_exceptions():
    p = galois.conway_poly(2, 8)

    with pytest.raises(TypeError):
        galois.normal_element(p.coeffs)
    with pytest.raises(ValueError):
        galois.normal_element(galois.Poly.Random(0))
    with pytest.raises(ValueError):
        galois.normal_element(galois.Poly.Random(2) * galois.Poly.Random(2))
    with pytest.raises(ValueError):
        galois.normal_element(p, method="invalid")
    with pytest.raises(ValueError):
        galois.normal_element(galois.Poly("x^4"))


@pytest.mark.parametrize("characteristic,degree,elements", NORMAL_ELEMENTS)
def test_normal_element_min(characteristic, degree, elements):
    p = galois.GF(characteristic**degree).irreducible_poly
    assert galois.normal_element(p) == elements[0]


@pytest.mark.parametrize("characteristic,degree,elements", NORMAL_ELEMENTS)
def test_normal_element_max(characteristic, degree, elements):
    p = galois.GF(characteristic**degree).irreducible_poly
    assert galois.normal_element(p, method="max") == elements[-1]


@pytest.mark.parametrize("characteristic,degree,elements", NORMAL_ELEMENTS)
def test_normal_element_random(characteristic, degree, elements):
    p = galois.GF(characteristic**degree).irreducible_poly
    assert galois.normal_element(p, method="random") in elements


def test_normal_elements_exceptions():
    p = galois.conway_poly(2, 8)

    with pytest.raises(TypeError):
        galois.normal_elements(float(int(p)))
    with pytest.raises(ValueError):
        galois.normal_elements(galois.Poly.Random(0))
    with pytest.raises(ValueError):
        galois.normal_elements(galois.Poly.Random(2) * galois.Poly.Random(2))


@pytest.mark.parametrize("characteristic,degree,elements", NORMAL_ELEMENTS)
def test_normal_elements(characteristic, degree, elements):
    p = galois.GF(characteristic**degree).irreducible_poly
    assert galois.normal_elements(p) == elements


def test_is_normal_element_exceptions():
    e = galois.Poly([1, 0, 1, 1])
    f = galois.Poly([1, 0, 0, 0, 1, 1, 1, 0, 1])

    with pytest.raises(TypeError):
        galois.is_normal_element(float(int(e)), galois.Poly([1, 0, 0, 0, 1, 1, 1, 0, 1]))
    with pytest.raises(TypeError):
        galois.is_normal_element(e, f.coeffs)
    with pytest.raises(ValueError):
        galois.is_normal_element(
            galois.Poly([1, 0, 1, 1]), galois.Poly([1, 0, 0, 0, 1, 1, 1, 0, 1], field=galois.GF(3))
        )
    with pytest.raises(ValueError):
        galois.is_normal_element(galois.Poly([1, 0, 0, 0, 1, 1, 1, 0, 1]), galois.Poly([1, 0, 0, 0, 1, 1, 1, 0, 1]))


@pytest.mark.parametrize("characteristic,degree,elements", NORMAL_ELEMENTS)
def test_is_normal_element(characteristic, degree, elements):
    p = galois.GF(characteristic**degree).irreducible_poly
    assert all(galois.is_normal_element(e, p) for e in elements)


@pytest.mark.parametrize("characteristic,degree,elements", NORMAL_ELEMENTS)
def test_is_not_normal_element(characteristic, degree, elements):
    p = galois.GF(characteristic**degree).irreducible_poly
    while True:
        e = galois.Poly(random.randint(0, characteristic**degree - 1), field=galois.GF(characteristic))
        if e not in elements:
            break
    assert not galois.is_normal_element(e, p)


@pytest.mark.parametrize("characteristic,degree,elements", NORMAL_ELEMENTS)
def test_field_normal_elements(characteristic, degree, elements):
    GF = galois.GF(characteristic**degree)
    assert type(GF.normal_elements) is GF
    assert GF.normal_elements.tolist() == [int(galois.Poly(e, field=GF.prime_subfield)) for e in elements]
    assert GF.normal_element == GF.normal_elements[0]


def test_field_normal_elements_prime_field():
    GF = galois.GF(5)
    assert type(GF.normal_elements) is GF
    assert GF.normal_elements.size == 0
