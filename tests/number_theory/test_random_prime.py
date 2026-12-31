"""
Tests for galois.random_prime.
"""

import random

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.random_prime(10.0)
    with pytest.raises(TypeError):
        galois.random_prime(10, seed=1.0)

    with pytest.raises(ValueError):
        galois.random_prime(0)
    with pytest.raises(ValueError):
        galois.random_prime(-10)


def test_known_values():
    for _ in range(5):
        bits = random.randint(1, 10)
        n = galois.random_prime(bits)
        assert galois.is_prime(n)


def test_deterministic():
    p1 = galois.random_prime(10, seed=1)
    p2 = galois.random_prime(10, seed=1)
    assert p1 == 1153
    assert p2 == 1153


@pytest.mark.parametrize("seed", [None, 1])
def test_global_state_is_preserved(seed):
    state = random.getstate()
    galois.random_prime(10, seed=seed)
    assert random.getstate() == state
