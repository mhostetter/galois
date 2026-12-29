"""
Test BCH str().
"""

import pytest

import galois


def test_exceptions():
    code = galois.BCH(15, 7)

    with pytest.raises(TypeError):
        code.__str__(None)


def test_str():
    bch = galois.BCH(15, 7)
    assert (
        str(bch)
        == "BCH Code:\n  [n, k, d]: [15, 7, 5]\n  field: GF(2)\n  extension_field: GF(2^4)\n  generator_poly: x^8 + x^7 + x^6 + x^4 + 1\n  is_primitive: True\n  is_narrow_sense: True\n  is_systematic: True"
    )
