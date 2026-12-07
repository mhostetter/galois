"""
Test FieldArray characteristic_poly().
"""

import random

import pytest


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

    # Only 0-D arrays are allowed
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.characteristic_poly()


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

    # Only 2-D square arrays are allowed
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.characteristic_poly()
    with pytest.raises(ValueError):
        A = GF.Random((2, 3))
        A.characteristic_poly()
