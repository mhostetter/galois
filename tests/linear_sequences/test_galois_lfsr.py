"""
A pytest module to test the Galois LFSR implementation.
"""

import numpy as np
import pytest

import galois

# These two polys allow for testing JIT compiled and pure-Python implementations
CHARACTERISTIC_POLYS = [
    galois.primitive_poly(7, 4),
    galois.Poly.Str(
        "x^4 + 414029366129716807589746234643x^3 + 713840634647528950143955598853x^2 + 178965232760409569156590479285x + 574717025925479275195710910921",
        field=galois.GF(2**100),
    ),
]


def test_exceptions():
    c = galois.primitive_poly(7, 4)

    with pytest.raises(TypeError):
        galois.GLFSR(c.reverse().coeffs)
    with pytest.raises(TypeError):
        galois.GLFSR(c.reverse(), state=1)
    with pytest.raises(TypeError):
        galois.GLFSR.Taps([1, 2, 3, 4])

    with pytest.raises(ValueError):
        f_coeffs = c.reverse().coeffs
        f_coeffs[-1] = 2  # Needs to be 1
        f = galois.Poly(f_coeffs)
        galois.GLFSR(f)
    with pytest.raises(ValueError):
        galois.GLFSR(c.reverse(), state=[1, 2, 3, 4, 5])


def test_from_taps():
    GF = galois.GF(7)
    T = GF([1, 2, 3, 4])
    lfsr = galois.GLFSR.Taps(T)
    assert lfsr.characteristic_poly == galois.Poly([1, -1, -2, -3, -4], field=GF)
    assert lfsr.feedback_poly == galois.Poly([-4, -3, -2, -1, 1], field=GF)


def test_repr():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())
    assert repr(lfsr) == "<Galois LFSR: f(x) = 1 + x^2 + 3x^3 + 5x^4 over GF(7)>"


def test_str():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())
    assert (
        str(lfsr)
        == "Galois LFSR:\n  field: GF(7)\n  feedback_poly: 1 + x^2 + 3x^3 + 5x^4\n  characteristic_poly: x^4 + x^2 + 3x + 5\n  taps: [2 4 6 0]\n  order: 4\n  state: [1 1 1 1]\n  initial_state: [1 1 1 1]"
    )


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_initial_state(c):
    default_state = [1, 1, 1, 1]
    lfsr = galois.GLFSR(c.reverse())
    assert np.array_equal(lfsr.initial_state, default_state)
    assert np.array_equal(lfsr.state, default_state)

    state = [1, 2, 3, 4]
    lfsr = galois.GLFSR(c.reverse(), state=state)
    assert np.array_equal(lfsr.initial_state, state)
    assert np.array_equal(lfsr.state, state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_feedback_and_characteristic_poly(c):
    f = c.reverse()
    lfsr = galois.GLFSR(f)
    assert lfsr.feedback_poly == f
    assert lfsr.characteristic_poly == c
    assert lfsr.feedback_poly == lfsr.characteristic_poly.reverse()


def test_reset_exceptions():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())

    with pytest.raises(TypeError):
        lfsr.reset(1)

    with pytest.raises(ValueError, match="must have size"):
        lfsr.reset([1, 2, 3])


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_reset_initial_state(c):
    lfsr = galois.GLFSR(c.reverse())

    assert np.array_equal(lfsr.state, lfsr.initial_state)
    lfsr.step(10)
    assert not np.array_equal(lfsr.state, lfsr.initial_state)
    lfsr.reset()
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_reset_specific_state(c):
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())
    state = [1, 2, 3, 4]

    assert not np.array_equal(lfsr.state, state)
    lfsr.reset(state)
    assert np.array_equal(lfsr.state, state)


def test_step_exceptions():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())

    with pytest.raises(TypeError):
        lfsr.step(10.0)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_step_zero(c):
    lfsr = galois.GLFSR(c.reverse())

    y = lfsr.step(0)
    assert y.size == 0
    assert type(y) is lfsr.field
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_state_snapshots(c):
    state = c.field([1, 2, 3, 4])
    lfsr = galois.GLFSR(c.reverse(), state=state)
    state[:] = 0
    lfsr.initial_state[:] = 0
    lfsr.state[:] = 0

    assert np.array_equal(lfsr.initial_state, [1, 2, 3, 4])
    assert np.array_equal(lfsr.state, [1, 2, 3, 4])

    lfsr.reset([4, 3, 2, 1])
    assert np.array_equal(lfsr.initial_state, [1, 2, 3, 4])
    lfsr.reset()
    lfsr.step()
    assert np.array_equal(lfsr.initial_state, [1, 2, 3, 4])


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_step_forwards_backwards(c):
    lfsr = galois.GLFSR(c.reverse())

    y_forward = lfsr.step(10)
    y_reverse = lfsr.step(-10)
    assert np.array_equal(y_forward, y_reverse[::-1])
    assert np.array_equal(lfsr.state, lfsr.initial_state)

    # Step forward and backward by 1 step
    assert lfsr.step(1) == lfsr.step(-1)
    assert lfsr.step(1) == lfsr.step(-1)
    assert lfsr.step(1) == lfsr.step(-1)
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_step_backwards_forwards(c):
    lfsr = galois.GLFSR(c.reverse())

    y_reverse = lfsr.step(-10)
    y_forward = lfsr.step(10)
    assert np.array_equal(y_reverse, y_forward[::-1])
    assert np.array_equal(lfsr.state, lfsr.initial_state)

    # Step backward and forward by 1 step
    assert lfsr.step(-1) == lfsr.step(1)
    assert lfsr.step(-1) == lfsr.step(1)
    assert lfsr.step(-1) == lfsr.step(1)
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("order", [2, 3])
def test_step_extension_field(order):
    c = galois.conway_poly(order, 4)
    lfsr = galois.GLFSR(c.reverse(), state=[1, 0, 0, 0])

    GF = galois.GF(order**4, irreducible_poly=c)
    alpha = GF.primitive_element

    for i in range(50):
        assert np.array_equal(lfsr.state[::-1], (alpha**i).vector())
        lfsr.step()


def test_step_over_extension_field():
    GF = galois.GF(2**3)
    c = galois.Poly([1, 2, 3], field=GF)
    x = galois.Poly.Identity(GF)
    state = galois.Poly([5, 4], field=GF)
    lfsr = galois.GLFSR(c.reverse(), state=[4, 5])

    for _ in range(10):
        quotient, state = divmod(x * state, c)
        assert lfsr.step() == quotient.coeffs[0]
        assert np.array_equal(lfsr.state, state.coefficients(c.degree, order="asc"))


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_to_fibonacci_lfsr(c):
    galois_lfsr = galois.GLFSR(c.reverse(), state=[1, 2, 3, 4])
    galois_lfsr.step(3)
    state = galois_lfsr.state

    fibonacci_lfsr = galois_lfsr.to_fibonacci_lfsr()

    assert np.array_equal(galois_lfsr.state, state)
    assert fibonacci_lfsr.feedback_poly == galois_lfsr.feedback_poly

    y1 = galois_lfsr.step(100)
    y2 = fibonacci_lfsr.step(100)

    assert np.array_equal(y1, y2)


@pytest.mark.xfail(raises=IndexError, strict=True, reason="A one-step output is scalar and cannot be reversed")
def test_to_fibonacci_lfsr_order_one():
    GF = galois.GF(7)
    c = galois.Poly([1, 2], field=GF)
    galois_lfsr = galois.GLFSR(c.reverse(), state=[3])

    fibonacci_lfsr = galois_lfsr.to_fibonacci_lfsr()

    assert np.array_equal(galois_lfsr.state, [3])
    assert np.array_equal(fibonacci_lfsr.step(8), galois_lfsr.step(8))
