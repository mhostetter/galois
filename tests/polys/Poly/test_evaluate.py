"""
Test Poly evaluate behavior.
"""

import numpy as np

import galois


def test_constant(poly_evaluate):
    GF, X, Y, Z = poly_evaluate["GF"], poly_evaluate["X"], poly_evaluate["Y"], poly_evaluate["Z"]
    for i in range(len(X)):
        j = np.random.default_rng().integers(0, Y.size)
        x = X[i]  # Polynomial
        y = Y[j]  # GF element
        z = x(y)  # GF element
        assert z == Z[i, j]
        assert type(z) is GF


def test_vector(poly_evaluate):
    GF, X, Y, Z = poly_evaluate["GF"], poly_evaluate["X"], poly_evaluate["Y"], poly_evaluate["Z"]
    for i in range(len(X)):
        x = X[i]  # Polynomial
        y = Y  # GF array
        z = x(y)  # GF array
        assert np.array_equal(z, Z[i, :])
        assert type(z) is GF


def test_matrix(poly_evaluate_matrix):
    GF, X, Y, Z = (
        poly_evaluate_matrix["GF"],
        poly_evaluate_matrix["X"],
        poly_evaluate_matrix["Y"],
        poly_evaluate_matrix["Z"],
    )
    for i in range(len(X)):
        x = X[i]  # Polynomial
        y = Y[i]  # GF square matrix
        z = x(y, elementwise=False)  # GF square matrix
        assert np.array_equal(z, Z[i])
        assert type(z) is GF


def test_polynomial(poly_evaluate_poly):
    GF, X, Y, Z = poly_evaluate_poly["GF"], poly_evaluate_poly["X"], poly_evaluate_poly["Y"], poly_evaluate_poly["Z"]
    for x, y, z_truth in zip(X, Y, Z):
        z = x(y)
        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field == GF
        assert type(z.coeffs) is GF
