"""
Compose domain arithmetic using the requested execution mode. Powers assume
that the integer 1 represents the multiplicative identity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._array import Array
    from ._dispatch import ExecutionMode


def divide(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for division.
    """
    MULTIPLY = domain._multiply.kernel.resolve(mode)
    RECIPROCAL = domain._reciprocal.kernel.resolve_scalar(mode)

    def calculate(a: int, b: int) -> int:
        # Even a zero numerator requires an invertible denominator.
        return MULTIPLY(a, RECIPROCAL(b))

    return calculate


def positive_power_square_and_multiply(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for exponentiation (nonnegative exponents) using the Square and Multiply algorithm.

    Algorithm:
        a^13 = (1) * (a)^13
             = (a) * (a)^12
             = (a) * (a^2)^6
             = (a) * (a^4)^3
             = (a * a^4) * (a^4)^2
             = (a * a^4) * (a^8)
           c = c_m * c_s
    """
    MULTIPLY = domain._multiply.kernel.resolve(mode)

    def calculate(a: int, b: int) -> int:
        assert b >= 0

        if b == 0:
            return 1

        c_square = a  # The "squaring" part
        c_mult = 1  # The "multiplicative" part

        while b > 1:
            if b % 2 == 0:
                c_square = MULTIPLY(c_square, c_square)
                b //= 2
            else:
                c_mult = MULTIPLY(c_mult, c_square)
                b -= 1
        c = MULTIPLY(c_mult, c_square)

        return c

    return calculate


def power_square_and_multiply(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for exponentiation using the Square and Multiply algorithm.

    Negative exponents require a unit. The domain's reciprocal enforces this.

    Algorithm:
        a^13 = (1) * (a)^13
             = (a) * (a)^12
             = (a) * (a^2)^6
             = (a) * (a^4)^3
             = (a * a^4) * (a^4)^2
             = (a * a^4) * (a^8)
             = result_m * result_s
    """
    RECIPROCAL = domain._reciprocal.kernel.resolve_scalar(mode)
    POSITIVE_POWER = domain._positive_power.resolve(mode)

    def calculate(a: int, b: int) -> int:
        if b == 0:
            c = 1
        elif b > 0:
            c = POSITIVE_POWER(a, b)
        else:
            a_inv = RECIPROCAL(a)
            c = POSITIVE_POWER(a_inv, abs(b))

        return c

    return calculate
