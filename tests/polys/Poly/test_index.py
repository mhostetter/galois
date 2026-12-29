"""
Test Poly index behavior.
"""

import galois


def test_bin():
    poly = galois.Poly([1, 0, 1, 1])
    assert bin(poly) == "0b1011"


def test_oct():
    GF = galois.GF(2**3)
    poly = galois.Poly([5, 0, 3, 4], field=GF)
    assert oct(poly) == "0o5034"


def test_hex():
    GF = galois.GF(2**8)
    poly = galois.Poly([0xF7, 0x00, 0xA2, 0x75], field=GF)
    assert hex(poly) == "0xf700a275"
