"""
A pytest conftest module that provides pytest fixtures for galois/fields/ tests.
"""

import json
import os
import pickle
import random

import numpy as np
import pytest

import galois

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_vectors")


def read_json(field_case, filename):
    GF, case_name = field_case
    with open(os.path.join(PATH, case_name, filename), "rb") as f:
        d = json.load(f)
    return GF, d


def read_pickle(field_case, filename):
    GF, case_name = field_case
    with open(os.path.join(PATH, case_name, filename), "rb") as f:
        d = pickle.load(f)
    return GF, d


###############################################################################
# Fixtures for arithmetic over finite fields
###############################################################################


@pytest.fixture(scope="session")
def field_properties(field_case):
    GF, d = read_json(field_case, "properties.json")
    d["GF"] = GF
    d["characteristic"] = d["characteristic"]
    d["degree"] = d["degree"]
    d["order"] = d["order"]
    d["primitive_element"] = d["primitive_element"]
    d["irreducible_poly"] = galois.Poly(d["irreducible_poly"], field=galois.GF(d["characteristic"]))
    return d


@pytest.fixture(scope="session")
def field_add(field_case):
    GF, d = read_pickle(field_case, "add.pkl")
    d["GF"] = GF
    X, Y = np.meshgrid(d["X"], d["Y"], indexing="ij")
    d["X"] = GF(X)
    d["Y"] = GF(Y)
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_subtract(field_case):
    GF, d = read_pickle(field_case, "subtract.pkl")
    d["GF"] = GF
    X, Y = np.meshgrid(d["X"], d["Y"], indexing="ij")
    d["X"] = GF(X)
    d["Y"] = GF(Y)
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_multiply(field_case):
    GF, d = read_pickle(field_case, "multiply.pkl")
    d["GF"] = GF
    X, Y = np.meshgrid(d["X"], d["Y"], indexing="ij")
    d["X"] = GF(X)
    d["Y"] = GF(Y)
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_divide(field_case):
    GF, d = read_pickle(field_case, "divide.pkl")
    d["GF"] = GF
    X, Y = np.meshgrid(d["X"], d["Y"], indexing="ij")
    d["X"] = GF(X)
    d["Y"] = GF(Y)
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_additive_inverse(field_case):
    GF, d = read_pickle(field_case, "additive_inverse.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_multiplicative_inverse(field_case):
    GF, d = read_pickle(field_case, "multiplicative_inverse.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_scalar_multiply(field_case):
    GF, d = read_pickle(field_case, "scalar_multiply.pkl")
    d["GF"] = GF
    X, Y = np.meshgrid(d["X"], d["Y"], indexing="ij")
    d["X"] = GF(X)
    d["Y"] = Y
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_power(field_case):
    GF, d = read_pickle(field_case, "power.pkl")
    d["GF"] = GF
    X, Y = np.meshgrid(d["X"], d["Y"], indexing="ij")
    d["X"] = GF(X)
    d["Y"] = Y
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_log(field_case):
    GF, d = read_pickle(field_case, "log.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = d["Z"]
    return d


###############################################################################
# Fixtures for advanced arithmetic over finite fields
###############################################################################


@pytest.fixture(scope="session")
def field_convolve(field_case):
    GF, d = read_pickle(field_case, "convolve.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Y"] = [GF(y) for y in d["Y"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


###############################################################################
# Fixtures for linear algebra over finite fields
###############################################################################


@pytest.fixture(scope="session")
def field_matrix_multiply(field_case):
    GF, d = read_pickle(field_case, "matrix_multiply.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Y"] = [GF(y) for y in d["Y"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_row_reduce(field_case):
    GF, d = read_pickle(field_case, "row_reduce.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_lu_decompose(field_case):
    GF, d = read_pickle(field_case, "lu_decompose.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["L"] = [GF(l) for l in d["L"]]
    d["U"] = [GF(u) for u in d["U"]]
    return d


@pytest.fixture(scope="session")
def field_plu_decompose(field_case):
    GF, d = read_pickle(field_case, "plu_decompose.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["P"] = [GF(p) for p in d["P"]]
    d["L"] = [GF(l) for l in d["L"]]
    d["U"] = [GF(u) for u in d["U"]]
    return d


@pytest.fixture(scope="session")
def field_matrix_inverse(field_case):
    GF, d = read_pickle(field_case, "matrix_inverse.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_matrix_determinant(field_case):
    GF, d = read_pickle(field_case, "matrix_determinant.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = GF(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_matrix_solve(field_case):
    GF, d = read_pickle(field_case, "matrix_solve.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Y"] = [GF(y) for y in d["Y"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_row_space(field_case):
    GF, d = read_pickle(field_case, "row_space.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_column_space(field_case):
    GF, d = read_pickle(field_case, "column_space.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_left_null_space(field_case):
    GF, d = read_pickle(field_case, "left_null_space.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_null_space(field_case):
    GF, d = read_pickle(field_case, "null_space.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = [GF(z) for z in d["Z"]]
    return d


###############################################################################
# Fixtures for arithmetic methods over finite fields
###############################################################################


@pytest.fixture(scope="session")
def field_additive_order(field_case):
    GF, d = read_pickle(field_case, "additive_order.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = d["Z"]
    return d


@pytest.fixture(scope="session")
def field_multiplicative_order(field_case):
    GF, d = read_pickle(field_case, "multiplicative_order.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = d["Z"]
    return d


@pytest.fixture(scope="session")
def field_characteristic_poly_element(field_case):
    GF, d = read_pickle(field_case, "characteristic_poly_element.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = [galois.Poly(p, field=GF.prime_subfield) for p in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_characteristic_poly_matrix(field_case):
    GF, d = read_pickle(field_case, "characteristic_poly_matrix.pkl")
    d["GF"] = GF
    d["X"] = [GF(x) for x in d["X"]]
    d["Z"] = [galois.Poly(p, field=GF) for p in d["Z"]]
    return d


@pytest.fixture(scope="session")
def field_minimal_poly_element(field_case):
    GF, d = read_pickle(field_case, "minimal_poly_element.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = [galois.Poly(p, field=GF.prime_subfield) for p in d["Z"]]
    return d


# @pytest.fixture(scope="session")
# def field_minimal_poly_matrix(field_case):
#     GF, d = read_pickle(field_case, "minimal_poly_matrix.pkl")
#     d["GF"] = GF
#     d["X"] = [GF(x) for x in d["X"]]
#     d["Z"] = [galois.Poly(p, field=GF) for p in d["Z"]]
#     return d


@pytest.fixture(scope="session")
def field_trace(field_case):
    GF, d = read_pickle(field_case, "field_trace.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = GF.prime_subfield(d["Z"])
    return d


@pytest.fixture(scope="session")
def field_norm(field_case):
    GF, d = read_pickle(field_case, "field_norm.pkl")
    d["GF"] = GF
    d["X"] = GF(d["X"])
    d["Z"] = GF.prime_subfield(d["Z"])
    return d


###############################################################################
# Helper functions
###############################################################################

DTYPES = [np.uint8, np.uint16, np.uint32, np.int8, np.int16, np.int32, np.int64, np.object_]


def array_equal(a, b):
    # Weird NumPy comparison bug, see https://github.com/mhostetter/galois/issues/37
    if a.dtype == np.object_:
        return np.array_equal(a, np.array(b, dtype=np.object_))
    return np.array_equal(a, b)


def randint(low, high, shape, dtype):
    if np.issubdtype(dtype, np.integer):
        array = np.random.default_rng().integers(low, high, shape, dtype=np.int64)
    else:
        # For dtype=object
        array = np.empty(shape, dtype=dtype)
        iterator = np.nditer(array, flags=["multi_index", "refs_ok"])
        for _ in iterator:
            array[iterator.multi_index] = random.randint(low, high - 1)
    if isinstance(shape, int) and shape == 1:
        return array.item()
    return array


def valid_dtype(GF):
    return random.choice(GF.dtypes)


def invalid_dtype(GF):
    return random.choice([dtype for dtype in DTYPES if dtype not in GF.dtypes])
