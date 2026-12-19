"""
Test galois.crt().
"""

import numpy as np
import pytest

import galois


def test_exceptions():
    a = [galois.Poly([1, 1]), galois.Poly([1, 1, 1])]
    m = [galois.Poly([1, 0, 1]), galois.Poly([1, 1, 0, 1])]

    with pytest.raises(TypeError):
        galois.crt(np.array(a, dtype=object), m)
    with pytest.raises(TypeError):
        galois.crt(a, np.array(m, dtype=object))
    with pytest.raises(TypeError):
        aa = a.copy()
        aa[0] = a[0].coeffs
        galois.crt(aa, m)
    with pytest.raises(TypeError):
        mm = m.copy()
        mm[0] = m[0].coeffs
        galois.crt(a, mm)

    with pytest.raises(ValueError):
        aa = a.copy()
        aa.append(galois.Poly([1, 1, 1]))
        galois.crt(aa, m)
    with pytest.raises(ValueError):
        mm = m.copy()
        mm.append(galois.Poly([1, 1, 0, 1]))
        galois.crt(a, mm)


def test_vectors(poly_crt):
    GF, X, Y, Z = poly_crt["GF"], poly_crt["X"], poly_crt["Y"], poly_crt["Z"]
    for x, y, z_truth in zip(X, Y, Z):
        if z_truth is not None:
            z = galois.crt(x, y)
            assert z == z_truth
            assert isinstance(z, galois.Poly)
            assert z.field is GF
            assert type(z.coeffs) is GF
        else:
            with pytest.raises(ValueError):
                galois.crt(x, y)
