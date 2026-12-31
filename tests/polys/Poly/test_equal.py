"""
Test Poly equal behavior.
"""

import numpy as np

import galois


def test_equal_with_poly_like():
    GF = galois.GF(7)
    f = galois.Poly([3, 0, 2, 5], field=GF)
    assert f == galois.Poly([3, 0, 2, 5], field=GF)
    assert f != galois.Poly([3, 0, 2, 5], field=galois.GF(11))
    assert f == GF([3, 0, 2, 5])
    assert f != galois.GF(11)([3, 0, 2, 5])
    assert f == [3, 0, 2, 5]
    assert f == "3x^3 + 2x + 5"
    assert f == "3x**3+2x+5"
    assert f == 1048


def test_matching_coefficients(field):
    c = field.Random(6)
    c[0] = field.Random(low=1)  # Ensure leading coefficient is non-zero
    p1 = galois.Poly(c)
    p2 = galois.Poly(c.tolist(), field=field)
    assert p1 == p2
    assert p2 == p1


def test_different_fields(field):
    # NOTE: GF(11) is not included in the `field` pytest fixture
    c = field.Ones(6)
    p1 = galois.Poly(c)
    p2 = galois.Poly(c.tolist(), field=galois.GF(11))
    assert p1 != p2
    assert p2 != p1


def test_unrelated_objects(field):
    f = galois.Poly([1, 0, 1], field=field)
    for other in (None, object(), 1.5, {}, "x + y", "", -1, [field.order], [[1, 0], [0, 1]]):
        assert (f == other) is False
        assert (f != other) is True
    assert f not in [None, "invalid"]


def test_numpy_integer():
    f = galois.Poly(5)
    assert f == np.int64(5)
    assert f != np.int64(4)


def test_hash_matches_integer(field):
    c = field.Random(40)
    for f in (galois.Poly(c), galois.Poly(int(galois.Poly(c)), field=field), galois.Poly(0, field=field)):
        assert hash(f) == hash(int(f))
    f = galois.Poly.Degrees([2000, 3, 0], [1, 1, 1], field=field)
    assert hash(f) == hash(int(f))
    assert {f: "value"}[int(f)] == "value"


def test_hash_of_huge_degree():
    f = galois.Poly.Degrees([10**12, 0], [1, 1], field=galois.GF(7))
    assert hash(f) == hash(galois.Poly.Degrees([0, 10**12], [1, 1], field=galois.GF(7)))
