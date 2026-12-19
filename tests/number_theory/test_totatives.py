"""
Tests for galois.totatives.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.totatives(20.0)

    with pytest.raises(ValueError):
        galois.totatives(-1)
    with pytest.raises(ValueError):
        galois.totatives(0)


@pytest.mark.parametrize(
    "n, expected",
    [(1, [0]), (2, [1]), (7, [1, 2, 3, 4, 5, 6]), (12, [1, 5, 7, 11])],
)
def test_known_values(n, expected):
    assert galois.totatives(n) == expected


def test_oeis_a000010():
    # https://oeis.org/A000010
    N = list(range(1, 70))
    PHI = [1, 1, 2, 2, 4, 2, 6, 4, 6, 4, 10, 4, 12, 6, 8, 8, 16, 6, 18, 8, 12, 10, 22, 8, 20, 12, 18, 12, 28, 8, 30, 16, 20, 16, 24, 12, 36, 18, 24, 16, 40, 12, 42, 20, 24, 22, 46, 16, 42, 20, 32, 24, 52, 18, 40, 24, 36, 28, 58, 16, 60, 30, 36, 32, 48, 20, 66, 32, 44]  # fmt: skip
    for n, phi in zip(N, PHI):
        assert len(galois.totatives(n)) == phi
