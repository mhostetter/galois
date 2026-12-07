"""
Tests for galois.trial_division.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.trial_division(12.0)
    with pytest.raises(TypeError):
        galois.trial_division(12, B=3.0)

    with pytest.raises(ValueError):
        galois.trial_division(1, B=3)
    with pytest.raises(ValueError):
        galois.trial_division(12, B=2)


def test_known_values():
    n = 2**4 * 17**3 * 113 * 15013
    assert galois.trial_division(n) == ([2, 17, 113, 15013], [4, 3, 1, 1], 1)
    assert galois.trial_division(n, B=500) == ([2, 17, 113], [4, 3, 1], 15013)
    assert galois.trial_division(n, B=100) == ([2, 17], [4, 3], 113 * 15013)
