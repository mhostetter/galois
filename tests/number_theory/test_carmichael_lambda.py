"""
Tests for galois.carmichael_lambda.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.carmichael_lambda(20.0)

    with pytest.raises(ValueError):
        galois.carmichael_lambda(-1)


def test_known_values(carmichael_lambda):
    X, Z = carmichael_lambda["X"], carmichael_lambda["Z"]
    for x, z in zip(X, Z):
        assert galois.carmichael_lambda(x) == z


def test_oeis_a002322():
    # https://oeis.org/A002322
    N = list(range(1, 82))
    LAMBDA = [1, 1, 2, 2, 4, 2, 6, 2, 6, 4, 10, 2, 12, 6, 4, 4, 16, 6, 18, 4, 6, 10, 22, 2, 20, 12, 18, 6, 28, 4, 30, 8, 10, 16, 12, 6, 36, 18, 12, 4, 40, 6, 42, 10, 12, 22, 46, 4, 42, 20, 16, 12, 52, 18, 20, 6, 18, 28, 58, 4, 60, 30, 6, 16, 12, 10, 66, 16, 22, 12, 70, 6, 72, 36, 20, 18, 30, 12, 78, 4, 54]  # fmt: skip
    for n, lambda_ in zip(N, LAMBDA):
        assert galois.carmichael_lambda(n) == lambda_
