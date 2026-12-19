"""
Tests for galois.perfect_power.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.perfect_power(9.0)


def test_known_values():
    assert galois.perfect_power(5) == (5, 1)
    assert galois.perfect_power(6) == (6, 1)
    assert galois.perfect_power(6 * 16) == (6 * 16, 1)
    assert galois.perfect_power(16 * 125) == (16 * 125, 1)


def test_perfect_powers():
    assert galois.perfect_power(9) == (3, 2)
    assert galois.perfect_power(36) == (6, 2)
    assert galois.perfect_power(125) == (5, 3)
    assert galois.perfect_power(216) == (6, 3)


def test_negative_perfect_powers():
    assert galois.perfect_power(-64) == (-4, 3)
    assert galois.perfect_power(-729) == (-9, 3)
