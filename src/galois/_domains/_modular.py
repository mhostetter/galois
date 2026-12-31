"""
Integer arithmetic on canonical residues in [0, n), where domain.characteristic
is the modulus n. This representation works for prime fields and integer residue
rings. Extension field elements require different arithmetic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._kernel import _cacheable

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._array import Array
    from ._dispatch import ExecutionMode


@_cacheable
def add(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for addition modulo n.
    """
    MODULUS = domain.characteristic

    def calculate(a: int, b: int) -> int:
        c = a + b
        if c >= MODULUS:
            c -= MODULUS
        return c

    return calculate


@_cacheable
def negative(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for additive inverse modulo n.
    """
    MODULUS = domain.characteristic

    def calculate(a: int) -> int:
        if a == 0:
            c = 0
        else:
            c = MODULUS - a
        return c

    return calculate


@_cacheable
def subtract(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for subtraction modulo n.
    """
    MODULUS = domain.characteristic

    def calculate(a: int, b: int) -> int:
        if a >= b:
            c = a - b
        else:
            c = MODULUS + a - b

        return c

    return calculate


@_cacheable
def multiply(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for multiplication modulo n.
    """
    MODULUS = domain.characteristic

    def calculate(a: int, b: int) -> int:
        c = (a * b) % MODULUS

        return c

    return calculate


@_cacheable
def reciprocal(domain: type[Array], mode: ExecutionMode) -> Callable:
    """
    Return a scalar function for the multiplicative inverse modulo n.
    """
    MODULUS = domain.characteristic
    ZERO_ERROR = getattr(
        domain, "_zero_inverse_error", f"Cannot compute the multiplicative inverse of 0 modulo {MODULUS}."
    )
    NONUNIT_ERROR = f"The element is not invertible modulo {MODULUS}."

    def calculate(a: int) -> int:
        """
        At termination, r2 = gcd(n, a) and t2 * a is congruent to r2 modulo n.
        Only units (r2 = 1) have a multiplicative inverse.
        """
        if a == 0:
            raise ZeroDivisionError(ZERO_ERROR)

        r2, r1 = MODULUS, a
        t2, t1 = 0, 1

        while r1 != 0:
            q = r2 // r1
            r2, r1 = r1, r2 - q * r1
            t2, t1 = t1, t2 - q * t1

        if r2 != 1:
            raise ZeroDivisionError(NONUNIT_ERROR)

        if t2 < 0:
            t2 += MODULUS

        return t2

    return calculate
