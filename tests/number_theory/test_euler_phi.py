"""
Tests for galois.euler_phi.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.euler_phi(20.0)

    with pytest.raises(ValueError):
        galois.euler_phi(-1)


def test_known_values(euler_phi):
    X, Z = euler_phi["X"], euler_phi["Z"]
    for x, z in zip(X, Z):
        assert galois.euler_phi(x) == z


def test_oeis_a000010():
    # https://oeis.org/A000010
    N = list(range(1, 70))
    PHI = [1, 1, 2, 2, 4, 2, 6, 4, 6, 4, 10, 4, 12, 6, 8, 8, 16, 6, 18, 8, 12, 10, 22, 8, 20, 12, 18, 12, 28, 8, 30, 16, 20, 16, 24, 12, 36, 18, 24, 16, 40, 12, 42, 20, 24, 22, 46, 16, 42, 20, 32, 24, 52, 18, 40, 24, 36, 28, 58, 16, 60, 30, 36, 32, 48, 20, 66, 32, 44]  # fmt: skip
    for n, phi in zip(N, PHI):
        assert galois.euler_phi(n) == phi
