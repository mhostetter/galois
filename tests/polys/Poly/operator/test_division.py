"""
Test Poly division behavior.
"""

import pytest

import galois


def test_exceptions():
    GF = galois.GF(7)
    f = galois.Poly.Random(10, field=GF)
    g = galois.Poly.Random(7, field=GF)

    with pytest.raises(NotImplementedError):
        f / g


@pytest.mark.parametrize("order", [2, 7, 2**3])
def test_exceptions_zero_divisor(order):
    GF = galois.GF(order)
    f = galois.Poly([1, 0, 1, 1], field=GF)
    zero = galois.Poly([0], field=GF)

    with pytest.raises(ZeroDivisionError):
        f // zero
    with pytest.raises(ZeroDivisionError):
        f % zero
    with pytest.raises(ZeroDivisionError):
        divmod(f, zero)
    with pytest.raises(ZeroDivisionError):
        pow(f, 1, zero)
    with pytest.raises(ZeroDivisionError):
        pow(f, 5, zero)


def test_floor_division(poly_divmod):
    GF, X, Y, Q = poly_divmod["GF"], poly_divmod["X"], poly_divmod["Y"], poly_divmod["Q"]
    for x, y, q_truth in zip(X, Y, Q):
        q = x // y
        assert q == q_truth
        assert isinstance(q, galois.Poly)
        assert q.field is GF
        assert type(q.coeffs) is GF


def test_reflected_floor_division(poly_divmod):
    GF = poly_divmod["GF"]
    a = GF.Random()
    b_poly = galois.Poly.Random(5, field=GF)
    assert a // b_poly == galois.Poly(a) // b_poly


def test_modulo(poly_divmod):
    # NOTE: Test modulo separately because there's a separate method to compute it without the quotient for
    #       space spacings.
    GF, X, Y, R = poly_divmod["GF"], poly_divmod["X"], poly_divmod["Y"], poly_divmod["R"]
    for x, y, r_truth in zip(X, Y, R):
        r = x % y
        assert r == r_truth
        assert isinstance(r, galois.Poly)
        assert r.field is GF
        assert type(r.coeffs) is GF


def test_reflected_modulo(poly_divmod):
    GF = poly_divmod["GF"]
    a = GF.Random()
    b_poly = galois.Poly.Random(5, field=GF)
    assert a % b_poly == galois.Poly(a) % b_poly


def test_divmod(poly_divmod):
    GF, X, Y, Q, R = poly_divmod["GF"], poly_divmod["X"], poly_divmod["Y"], poly_divmod["Q"], poly_divmod["R"]
    for x, y, q_truth, r_truth in zip(X, Y, Q, R):
        q, r = divmod(x, y)

        assert q == q_truth
        assert isinstance(q, galois.Poly)
        assert q.field is GF
        assert type(q.coeffs) is GF

        assert r == r_truth
        assert isinstance(r, galois.Poly)
        assert r.field is GF
        assert type(r.coeffs) is GF


def test_reflected_divmod(poly_divmod):
    GF = poly_divmod["GF"]
    a = GF.Random()
    b_poly = galois.Poly.Random(5, field=GF)
    assert divmod(a, b_poly) == divmod(galois.Poly(a), b_poly)


def test_floor_divide_with_poly_like():
    GF = galois.GF(3)
    f = galois.Poly.Random(5, field=GF)
    e = GF.Random(low=1)  # Random field element
    g_e = galois.Poly(e)
    assert f // e == f // g_e
    assert e // f == g_e // f

    # Not a FieldArray
    with pytest.raises(TypeError):
        f // 1
    with pytest.raises(TypeError):
        1 // f

    # Not a 0-D FieldArray
    with pytest.raises(ValueError):
        f // GF.Random(3, low=1)
    with pytest.raises(ValueError):
        GF.Random(3, low=1) // f


def test_mod_with_poly_like():
    GF = galois.GF(3)
    f = galois.Poly.Random(5, field=GF)
    e = GF.Random(low=1)  # Random field element
    g_e = galois.Poly(e)
    assert f % e == f % g_e
    assert e % f == g_e % f

    # Not a FieldArray
    with pytest.raises(TypeError):
        f % 1
    with pytest.raises(TypeError):
        1 % f

    # Not a 0-D FieldArray
    with pytest.raises(ValueError):
        f % GF.Random(3, low=1)
    with pytest.raises(ValueError):
        GF.Random(3, low=1) % f
