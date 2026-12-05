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


def test_known_values(crt):
    X, Y, Z = crt["X"], crt["Y"], crt["Z"]
    for x, y, z in zip(X, Y, Z):
        if z is not None:
            assert galois.crt(x, y) == z
        else:
            with pytest.raises(ValueError):
                galois.crt(x, y)
