"""
Test Poly roots behavior.
"""

import numpy as np
import pytest

import galois


def test_exceptions():
    p = galois.Poly.Random(5)
    with pytest.raises(TypeError):
        p.roots(return_multiplicities=1)


def test_vectors(poly_roots):
    GF, X, R, M = poly_roots["GF"], poly_roots["X"], poly_roots["R"], poly_roots["M"]

    # FIXME: Skip large fields because they're too slow
    if GF.order > 2**16:
        return

    for x, r_truth, m_truth in zip(X, R, M):
        r = x.roots()
        assert np.array_equal(r, r_truth)
        assert type(r) is GF

        r, m = x.roots(return_multiplicities=True)
        assert np.array_equal(r, r_truth)
        assert type(r) is GF
        assert np.array_equal(m, m_truth)
        assert type(m) is np.ndarray
