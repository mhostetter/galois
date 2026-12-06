"""
Tests for galois.primitive_roots.
"""

import math

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        next(galois.primitive_roots(31.0))
    with pytest.raises(TypeError):
        next(galois.primitive_roots(31, start=1.0))
    with pytest.raises(TypeError):
        next(galois.primitive_roots(31, stop=31.0))
    with pytest.raises(TypeError):
        next(galois.primitive_roots(31, reverse=1))

    with pytest.raises(ValueError):
        next(galois.primitive_roots(0))
    with pytest.raises(ValueError):
        next(galois.primitive_roots(-2))
    with pytest.raises(ValueError):
        next(galois.primitive_roots(7, start=0))
    with pytest.raises(ValueError):
        next(galois.primitive_roots(7, start=7))
    with pytest.raises(ValueError):
        next(galois.primitive_roots(7, stop=1))
    with pytest.raises(ValueError):
        next(galois.primitive_roots(7, start=6, stop=6))


def test_known_values():
    # https://en.wikipedia.org/wiki/Primitive_root_modulo_n
    assert list(galois.primitive_roots(1)) == [0]
    assert list(galois.primitive_roots(2)) == [1]
    assert list(galois.primitive_roots(3)) == [2]
    assert list(galois.primitive_roots(4)) == [3]
    assert list(galois.primitive_roots(5)) == [2, 3]
    assert list(galois.primitive_roots(6)) == [5]
    assert list(galois.primitive_roots(7)) == [3, 5]
    assert list(galois.primitive_roots(8)) == []
    assert list(galois.primitive_roots(9)) == [2, 5]
    assert list(galois.primitive_roots(10)) == [3, 7]
    assert list(galois.primitive_roots(11)) == [2, 6, 7, 8]
    assert list(galois.primitive_roots(12)) == []
    assert list(galois.primitive_roots(13)) == [2, 6, 7, 11]
    assert list(galois.primitive_roots(14)) == [3, 5]
    assert list(galois.primitive_roots(15)) == []
    assert list(galois.primitive_roots(16)) == []
    assert list(galois.primitive_roots(17)) == [3, 5, 6, 7, 10, 11, 12, 14]
    assert list(galois.primitive_roots(18)) == [5, 11]
    assert list(galois.primitive_roots(19)) == [2, 3, 10, 13, 14, 15]
    assert list(galois.primitive_roots(20)) == []
    assert list(galois.primitive_roots(21)) == []
    assert list(galois.primitive_roots(22)) == [7, 13, 17, 19]
    assert list(galois.primitive_roots(23)) == [5, 7, 10, 11, 14, 15, 17, 19, 20, 21]
    assert list(galois.primitive_roots(24)) == []
    assert list(galois.primitive_roots(25)) == [2, 3, 8, 12, 13, 17, 22, 23]
    assert list(galois.primitive_roots(26)) == [7, 11, 15, 19]
    assert list(galois.primitive_roots(27)) == [2, 5, 11, 14, 20, 23]
    assert list(galois.primitive_roots(28)) == []
    assert list(galois.primitive_roots(29)) == [2, 3, 8, 10, 11, 14, 15, 18, 19, 21, 26, 27]
    assert list(galois.primitive_roots(30)) == []


@pytest.mark.parametrize(
    "n, start, stop, expected",
    [(17, 3, 11, [3, 5, 6, 7, 10]), (14, 3, 5, [3]), (14, 4, 6, [5]), (17, 8, 10, [])],
)
def test_search_range_and_reverse(n, start, stop, expected):
    assert list(galois.primitive_roots(n, start=start, stop=stop)) == expected
    assert list(galois.primitive_roots(n, start=start, stop=stop, reverse=True)) == expected[::-1]


def test_oeis_a046144():
    # https://oeis.org/A046144
    ns = list(range(1, 92))
    num_roots = [1, 1, 1, 1, 2, 1, 2, 0, 2, 2, 4, 0, 4, 2, 0, 0, 8, 2, 6, 0, 0, 4, 10, 0, 8, 4, 6, 0, 12, 0, 8, 0, 0, 8, 0, 0, 12, 6, 0, 0, 16, 0, 12, 0, 0, 10, 22, 0, 12, 8, 0, 0, 24, 6, 0, 0, 0, 12, 28, 0, 16, 8, 0, 0, 0, 0, 20, 0, 0, 0, 24, 0, 24, 12, 0, 0, 0, 0, 24, 0, 18, 16, 40, 0, 0, 12, 0, 0, 40, 0, 0]  # fmt: skip
    for n, num in zip(ns, num_roots):
        assert len(list(galois.primitive_roots(n))) == num


def test_oeis_a008330():
    # https://oeis.org/A008330
    ns = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353]  # fmt: skip
    num_roots = [1, 1, 2, 2, 4, 4, 8, 6, 10, 12, 8, 12, 16, 12, 22, 24, 28, 16, 20, 24, 24, 24, 40, 40, 32, 40, 32, 52, 36, 48, 36, 48, 64, 44, 72, 40, 48, 54, 82, 84, 88, 48, 72, 64, 84, 60, 48, 72, 112, 72, 112, 96, 64, 100, 128, 130, 132, 72, 88, 96, 92, 144, 96, 120, 96, 156, 80, 96, 172, 112]  # fmt: skip
    for n, num in zip(ns, num_roots):
        assert len(list(galois.primitive_roots(n))) == num


def test_oeis_a088144():
    # https://oeis.org/A088144
    ns = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199]  # fmt: skip
    sums = [1, 2, 5, 8, 23, 26, 68, 57, 139, 174, 123, 222, 328, 257, 612, 636, 886, 488, 669, 1064, 876, 1105, 1744, 1780, 1552, 2020, 1853, 2890, 1962, 2712, 2413, 3536, 4384, 3335, 5364, 3322, 3768, 4564, 7683, 7266, 8235, 4344, 8021, 6176, 8274]  # fmt: skip
    for n, s in zip(ns, sums):
        assert sum(galois.primitive_roots(n)) == s


@pytest.mark.parametrize("n", [2, 4, 7**2, 2 * 257])
def test_are_generators(n):
    n = int(n)
    congruences = [a for a in range(1, n) if math.gcd(n, a) == 1]
    phi = galois.euler_phi(n)
    assert len(congruences) == phi

    roots = list(galois.primitive_roots(n))
    for root in roots:
        elements = [pow(root, i, n) for i in range(1, n)]
        assert set(congruences) == set(elements)

    assert len(roots) == galois.euler_phi(phi)
