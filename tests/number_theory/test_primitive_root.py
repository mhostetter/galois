"""
Tests for galois.primitive_root.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.primitive_root(31.0)
    with pytest.raises(TypeError):
        galois.primitive_root(31, start=1.0)
    with pytest.raises(TypeError):
        galois.primitive_root(31, stop=31.0)

    with pytest.raises(ValueError):
        galois.primitive_root(0)
    with pytest.raises(ValueError):
        galois.primitive_root(-2)
    with pytest.raises(ValueError):
        galois.primitive_root(7, start=0)
    with pytest.raises(ValueError):
        galois.primitive_root(7, start=7)
    with pytest.raises(ValueError):
        galois.primitive_root(7, stop=1)
    with pytest.raises(ValueError):
        galois.primitive_root(7, start=6, stop=6)
    with pytest.raises(ValueError):
        galois.primitive_root(31, method="invalid")


def test_search_range_and_methods():
    assert galois.primitive_root(17, start=3, stop=11) == 3
    assert galois.primitive_root(17, start=3, stop=11, method="max") == 10
    assert galois.primitive_root(17, start=6, stop=7, method="random") == 6


@pytest.mark.parametrize("method", ["min", "max", "random"])
def test_no_root_in_range(method):
    with pytest.raises(RuntimeError):
        galois.primitive_root(17, start=4, stop=5, method=method)
    with pytest.raises(RuntimeError):
        galois.primitive_root(8, method=method)


def test_oeis_a046145():
    # https://oeis.org/A046145
    ns = range(1, 101)
    roots = [0, 1, 2, 3, 2, 5, 3, None, 2, 3, 2, None, 2, 3, None, None, 3, 5, 2, None, None, 7, 5, None, 2, 7, 2, None, 2, None, 3, None, None, 3, None, None, 2, 3, None, None, 6, None, 3, None, None, 5, 5, None, 3, 3, None, None, 2, 5, None, None, None, 3, 2, None, 2, 3, None, None, None, None, 2, None, None, None, 7, None, 5, 5, None, None, None, None, 3, None, 2, 7, 2, None, None, 3, None, None, 3, None, None, None, None, 5, None, None, 5, 3, None, None]  # fmt: skip
    for n, root in zip(ns, roots):
        try:
            assert galois.primitive_root(n) == root
        except RuntimeError:
            assert root is None


def test_oeis_a046146():
    # https://oeis.org/A046146
    ns = range(1, 101)
    roots = [0, 1, 2, 3, 3, 5, 5, None, 5, 7, 8, None, 11, 5, None, None, 14, 11, 15, None, None, 19, 21, None, 23, 19, 23, None, 27, None, 24, None, None, 31, None, None, 35, 33, None, None, 35, None, 34, None, None, 43, 45, None, 47, 47, None, None, 51, 47, None, None, None, 55, 56, None, 59, 55, None, None, None, None, 63, None, None, None, 69, None, 68, 69, None, None, None, None, 77, None, 77, 75, 80, None, None]  # fmt: skip
    for n, root in zip(ns, roots):
        try:
            assert galois.primitive_root(n, method="max") == root
        except RuntimeError:
            assert root is None


def test_oeis_a001918():
    # https://oeis.org/A001918
    ns = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569, 571]  # fmt: skip
    roots = [1, 2, 2, 3, 2, 2, 3, 2, 5, 2, 3, 2, 6, 3, 5, 2, 2, 2, 2, 7, 5, 3, 2, 3, 5, 2, 5, 2, 6, 3, 3, 2, 3, 2, 2, 6, 5, 2, 5, 2, 2, 2, 19, 5, 2, 3, 2, 3, 2, 6, 3, 7, 7, 6, 3, 5, 2, 6, 5, 3, 3, 2, 5, 17, 10, 2, 3, 10, 2, 2, 3, 7, 6, 2, 2, 5, 2, 5, 3, 21, 2, 2, 7, 5, 15, 2, 3, 13, 2, 3, 2, 13, 3, 2, 7, 5, 2, 3, 2, 2, 2, 2, 2, 3]  # fmt: skip
    for n, root in zip(ns, roots):
        assert galois.primitive_root(n) == root


def test_oeis_a071894():
    # https://oeis.org/A071894
    ns = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281]  # fmt: skip
    roots = [1, 2, 3, 5, 8, 11, 14, 15, 21, 27, 24, 35, 35, 34, 45, 51, 56, 59, 63, 69, 68, 77, 80, 86, 92, 99, 101, 104, 103, 110, 118, 128, 134, 135, 147, 146, 152, 159, 165, 171, 176, 179, 189, 188, 195, 197, 207, 214, 224, 223, 230, 237, 234, 248, 254, 261, 267, 269, 272]  # fmt: skip
    for n, root in zip(ns, roots):
        assert galois.primitive_root(n, method="max") == root
