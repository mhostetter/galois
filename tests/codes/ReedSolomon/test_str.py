"""
Test ReedSolomon str().
"""

import pytest

import galois


def test_exceptions():
    code = galois.ReedSolomon(15, 7)

    with pytest.raises(TypeError):
        code.__str__(None)


def test_str():
    rs = galois.ReedSolomon(15, 11)
    assert (
        str(rs)
        == "Reed-Solomon Code:\n  [n, k, d]: [15, 11, 5]\n  field: GF(2^4)\n  generator_poly: x^4 + 13x^3 + 12x^2 + 8x + 7\n  is_primitive: True\n  is_narrow_sense: True\n  is_systematic: True"
    )
