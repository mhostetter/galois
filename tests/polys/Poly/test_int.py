"""
Test Poly int behavior.
"""

import galois


def test_conversion():
    poly = galois.Poly(
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1]
    )
    assert int(poly) == 4295000729

    poly = galois.Poly.Degrees([32, 15, 9, 7, 4, 3, 0])
    assert int(poly) == 4295000729
