"""
Test FieldArray characteristic_poly().
"""

import random

import pytest


def test_exceptions(field):
    with pytest.raises(ValueError):
        field.Ones(5).characteristic_poly()
    with pytest.raises(ValueError, match=r"shape \(2, 3\)"):
        field.Ones((2, 3)).characteristic_poly()


def test_element(field_characteristic_poly_element):
    GF, X, Z = (
        field_characteristic_poly_element["GF"],
        field_characteristic_poly_element["X"],
        field_characteristic_poly_element["Z"],
    )
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = x.characteristic_poly()
        assert z == z_truth


def test_matrix(field_characteristic_poly_matrix):
    GF, X, Z = (
        field_characteristic_poly_matrix["GF"],
        field_characteristic_poly_matrix["X"],
        field_characteristic_poly_matrix["Z"],
    )
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = x.characteristic_poly()
        assert z == z_truth
