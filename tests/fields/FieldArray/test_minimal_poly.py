"""
Test FieldArray minimal_poly().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions(field):
    with pytest.raises(ValueError):
        field.Ones(5).minimal_poly()


def test_element(field_minimal_poly_element):
    GF, X, Z = field_minimal_poly_element["GF"], field_minimal_poly_element["X"], field_minimal_poly_element["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = x.minimal_poly()
        assert z == z_truth


def test_binary_proper_subfield():
    GF = galois.GF(2**100)
    # An element of order 3 generates GF(4) inside GF(2^100).
    a = GF.primitive_element ** ((GF.order - 1) // 3)
    f = galois.Poly([1, 1, 1])
    assert a.minimal_poly() == f
    assert a.characteristic_poly() == f**50
    assert GF(0).minimal_poly() == galois.Poly([1, 0])
    assert GF(1).minimal_poly() == galois.Poly([1, 1])


@pytest.mark.parametrize(
    ("rows", "roots"),
    [
        ([[1, 0, 0], [0, 1, 0], [0, 0, 2]], [1, 2]),  # repeated eigenvalue, diagonalizable
        ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1]),  # identity
        ([[1, 1, 0], [0, 1, 0], [0, 0, 2]], [1, 1, 2]),  # Jordan block of size 2
        ([[3, 1, 0, 0], [0, 3, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]], [3, 3, 4]),
    ],
)
def test_matrix_repeated_eigenvalues(rows, roots):
    GF = galois.GF(5)
    A = GF(rows)
    assert A.minimal_poly() == galois.Poly.Roots(roots, field=GF)


def test_matrix_is_minimal():
    GF = galois.GF(3)
    for _ in range(50):
        A = GF.Random((4, 4))
        m = A.minimal_poly()
        assert np.all(m(A, elementwise=False) == 0)
        # Removing any irreducible factor once must leave a polynomial that no longer annihilates A
        for f in m.factors()[0]:
            assert not np.all((m // f)(A, elementwise=False) == 0)


def test_one_by_one_matrix():
    # A 1x1 matrix [[a]] has characteristic and minimal polynomial x - a. Exercises the
    # cofactor-expansion base case that previously raised IndexError for 1x1 matrices.
    fields = [galois.GF(2), galois.GF(5), galois.GF(7), galois.GF(2**4), galois.GF(3**3)]
    for GF in fields:
        x = galois.Poly("x", field=GF)
        for a in GF.elements:
            A = GF([[a]])
            c_poly = A.characteristic_poly()
            m_poly = A.minimal_poly()
            # det(x*I - [[a]]) = x - a for both the characteristic and minimal polynomial
            assert c_poly == x - a
            assert m_poly == x - a
            assert c_poly.degree == 1 and c_poly.coeffs[0] == GF(1)  # monic, degree 1
            # Cayley-Hamilton: the matrix is a root of its own characteristic polynomial
            assert np.array_equal(c_poly(A, elementwise=False), GF.Zeros((1, 1)))

    # The added base case leaves larger matrices unchanged: c(x) = x^2 - tr(A) x + det(A).
    GF = galois.GF(7)
    A = GF([[2, 3], [1, 4]])
    assert A.characteristic_poly() == galois.Poly([1, -np.trace(A), np.linalg.det(A)], field=GF)


# def test_minimal_poly_matrix(field_minimal_poly_matrix):
#     GF, X, Z = field_minimal_poly_matrix["GF"], field_minimal_poly_matrix["X"], field_minimal_poly_matrix["Z"]

#     for i in range(len(X)):
#         dtype = random.choice(GF.dtypes)
#         xi = X[i].astype(dtype)
#         zi = xi.minimal_poly()
#         assert zi == Z[i]

#     # Only 2-D square arrays are allowed
#     with pytest.raises(ValueError):
#         A = GF.Random(5)
#         A.minimal_poly()
#     with pytest.raises(ValueError):
#         A = GF.Random((2,3))
#         A.minimal_poly()
