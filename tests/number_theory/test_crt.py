"""
Tests for galois.crt.
"""

import numpy as np
import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.crt(np.array([0, 3, 4]), [3, 4, 5])
    with pytest.raises(TypeError):
        galois.crt([0, 3, 4], np.array([3, 4, 5]))
    with pytest.raises(TypeError):
        galois.crt([0, 3.0, 4], [3, 4, 5])
    with pytest.raises(TypeError):
        galois.crt([0, 3, 4], [3, 4.0, 5])

    with pytest.raises(ValueError):
        galois.crt([0, 3, 4], [3, 4, 5, 7])
    with pytest.raises(ValueError):
        galois.crt([0, 3, 4], [3, 4, 6])
    with pytest.raises(ValueError):
        galois.crt([1], [3])
    with pytest.raises(ValueError):
        galois.crt([2, 3], [6, 8])


def test_known_values(crt):
    X, Y, Z = crt["X"], crt["Y"], crt["Z"]
    for x, y, z in zip(X, Y, Z):
        if z is not None:
            assert galois.crt(x, y) == z
        else:
            with pytest.raises(ValueError):
                galois.crt(x, y)


def test_non_coprime_consistent_moduli():
    assert galois.crt((2, 6, 5), (6, 8, 9)) == 14
    assert galois.crt((-1, 9), (6, 8)) == 17
