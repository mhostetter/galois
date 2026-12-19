"""
Report tested versions and provide shared finite-field fixtures.
"""

import numba
import numpy
import pytest

import galois

print("\nTested versions:")
print(f"  galois: {galois.__version__}")
print(f"  numpy: {numpy.__version__}")
print(f"  numba: {numba.__version__}")
print()


FIELDS = [
    # Binary field
    pytest.param("GF(2)"),
    # Binary extension fields
    pytest.param("GF(2^2)"),
    pytest.param("GF(2^3)"),
    pytest.param("GF(2^8)"),
    pytest.param("GF(2^32)"),
    pytest.param("GF(2^100)"),
    # Prime fields
    pytest.param("GF(5)"),
    pytest.param("GF(7)"),
    pytest.param("GF(31)"),
    pytest.param("GF(3191)"),
    pytest.param("GF(2147483647)"),
    pytest.param("GF(36893488147419103183)"),
    # Prime extension fields
    pytest.param("GF(7^3)"),
    pytest.param("GF(109987^4)"),
]

FIELDS_DIFF_MODES = [
    # Binary field
    pytest.param("GF(2)-jit-calculate"),
    pytest.param("GF(2)-python-calculate"),
    # Binary extension fields
    pytest.param("GF(2^2)-jit-lookup"),
    pytest.param("GF(2^2)-jit-calculate"),
    pytest.param("GF(2^3)-jit-lookup"),
    pytest.param("GF(2^3)-jit-calculate"),
    pytest.param("GF(2^8)-jit-lookup"),
    pytest.param("GF(2^8)-jit-calculate"),
    pytest.param("GF(2^8, 283, 19)-jit-lookup"),
    pytest.param("GF(2^8, 283, 19)-jit-calculate"),
    pytest.param("GF(2^32)-jit-calculate"),
    pytest.param("GF(2^100)-python-calculate"),
    # Prime fields
    pytest.param("GF(5)-jit-lookup"),
    pytest.param("GF(5)-jit-calculate"),
    pytest.param("GF(5)-python-calculate"),
    pytest.param("GF(7)-jit-lookup"),
    pytest.param("GF(7)-jit-calculate"),
    pytest.param("GF(7)-python-calculate"),
    pytest.param("GF(31)-jit-lookup"),
    pytest.param("GF(31)-jit-calculate"),
    pytest.param("GF(3191)-jit-lookup"),
    pytest.param("GF(3191)-jit-calculate"),
    pytest.param("GF(2147483647)-jit-calculate"),
    pytest.param("GF(36893488147419103183)-python-calculate"),
    # Prime extension fields
    pytest.param("GF(7^3)-jit-lookup"),
    pytest.param("GF(7^3)-jit-calculate"),
    pytest.param("GF(7^3, 643, 244)-jit-lookup"),
    pytest.param("GF(7^3, 643, 244)-jit-calculate"),
    pytest.param("GF(109987^4)-python-calculate"),
]


def construct_field(case):
    case_name, _, mode = case.partition("-")
    ufunc_mode = mode or "auto"

    if case_name == "GF(2)":
        GF = galois.GF(2, compile=ufunc_mode)

    elif case_name == "GF(5)":
        GF = galois.GF(5, compile=ufunc_mode)
    elif case_name == "GF(7)":
        GF = galois.GF(7, compile=ufunc_mode)
    elif case_name == "GF(31)":
        GF = galois.GF(31, compile=ufunc_mode)
    elif case_name == "GF(3191)":
        GF = galois.GF(3191, compile=ufunc_mode)
    elif case_name == "GF(2147483647)":
        GF = galois.GF(2147483647, compile=ufunc_mode)
    elif case_name == "GF(36893488147419103183)":
        GF = galois.GF(36893488147419103183, compile=ufunc_mode)

    elif case_name == "GF(2^2)":
        GF = galois.GF(2**2, compile=ufunc_mode)
    elif case_name == "GF(2^3)":
        GF = galois.GF(2**3, compile=ufunc_mode)
    elif case_name == "GF(2^8)":
        GF = galois.GF(2**8, compile=ufunc_mode)
    elif case_name == "GF(2^8, 283, 19)":
        GF = galois.GF(2**8, irreducible_poly=283, primitive_element=19, compile=ufunc_mode)
    elif case_name == "GF(2^32)":
        GF = galois.GF(2**32, compile=ufunc_mode)
    elif case_name == "GF(2^100)":
        GF = galois.GF(2**100, compile=ufunc_mode)

    elif case_name == "GF(7^3)":
        GF = galois.GF(7**3, compile=ufunc_mode)
    elif case_name == "GF(7^3, 643, 244)":
        GF = galois.GF(7**3, irreducible_poly=643, primitive_element=244, compile=ufunc_mode)
    elif case_name == "GF(109987^4)":
        GF = galois.GF(109987**4, compile=ufunc_mode)

    else:
        raise AssertionError(f"Unknown test field {case_name}")

    return GF, case_name


@pytest.fixture(scope="session", params=FIELDS)
def field(request):
    GF, _ = construct_field(request.param)
    return GF


@pytest.fixture(scope="session", params=FIELDS_DIFF_MODES)
def field_case(request):
    return construct_field(request.param)
