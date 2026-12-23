"""
Test ReedSolomon construction and properties.
"""

import pickle

import numpy as np
import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.ReedSolomon(15.0, 7)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, d=9.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, field=2**4)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, alpha=2.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, c=1.0)
    with pytest.raises(TypeError):
        galois.ReedSolomon(15, 7, systematic=1)

    with pytest.raises(ValueError):
        galois.ReedSolomon(14, 7)
    with pytest.raises(ValueError):
        galois.ReedSolomon(15, 12, 3)
    with pytest.raises(ValueError):
        galois.ReedSolomon(15, 11, 4)
    with pytest.raises(ValueError):
        galois.ReedSolomon(15, 7, field=galois.GF(2**2))


def test_properties(reed_solomon_codes):
    rs = reed_solomon_codes["code"]

    assert rs.n == reed_solomon_codes["n"]
    assert rs.k == reed_solomon_codes["k"]
    assert rs.d == reed_solomon_codes["d"]

    assert rs.is_systematic == reed_solomon_codes["is_systematic"]
    assert rs.is_primitive == reed_solomon_codes["is_primitive"]
    assert rs.is_narrow_sense == reed_solomon_codes["is_narrow_sense"]

    assert isinstance(rs.alpha, rs.field)
    assert rs.alpha == reed_solomon_codes["alpha"]

    assert rs.c == reed_solomon_codes["c"]

    assert isinstance(rs.generator_poly, galois.Poly)
    assert rs.generator_poly == reed_solomon_codes["generator_poly"]
    assert rs.generator_poly.field is rs.field

    # Test roots are zeros of the generator polynomial in the extension field
    assert np.all(rs.generator_poly(rs.roots) == 0)

    assert isinstance(rs.G, rs.field)
    assert np.array_equal(rs.G, reed_solomon_codes["G"])

    assert isinstance(rs.H, rs.field)
    assert np.array_equal(rs.H, reed_solomon_codes["H"])


def test_systematic_memory_optimization():
    rs = galois.ReedSolomon(1023, 991)
    assert rs._G is None
    assert rs._P.shape == (rs.k, rs.n - rs.k)

    # Serialized size should avoid storing the k x k identity block of G
    payload = pickle.dumps(rs)
    full_g_bytes = rs.k * rs.n * rs.field.dtypes[0]().itemsize
    assert len(payload) < full_g_bytes // 5

    # Round-trip serialization, G property, and encode/decode still work
    rs_loaded = pickle.loads(payload)
    assert rs_loaded._G is None
    m = rs.field.Random(rs.k)
    c = rs.encode(m)
    assert np.array_equal(c, rs.encode(m))
    assert np.array_equal(rs_loaded.decode(c), m)
    assert np.array_equal(rs.G[:, : rs.k], rs.field.Identity(rs.k))
    assert np.array_equal(rs.G[:, rs.k :], rs._P)

    # Degenerate systematic code (n == k)
    rs_deg = galois.ReedSolomon(15, 15)
    assert rs_deg._G is None
    assert rs_deg._P.shape == (15, 0)
    assert np.array_equal(rs_deg.G, rs_deg.field.Identity(15))
    m_deg = rs_deg.field.Random(15)
    assert np.array_equal(rs_deg.encode(m_deg), m_deg)

    # Non-systematic code still stores _G and does not store _P
    rs_nonsys = galois.ReedSolomon(15, 7, systematic=False)
    assert rs_nonsys._P is None
    assert rs_nonsys._G.shape == (7, 15)
