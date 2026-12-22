"""
Select finite field arithmetic once during class construction. FieldArrayMeta
calls configure_arithmetic before Array registers these operations with NumPy.
Kernel compilation remains lazy and independent of the selected field family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

import numpy as np

from .._domains import _calculate, _lookup, _ufunc
from .._prime import is_prime

if TYPE_CHECKING:
    from ._array import FieldArray


def configure_arithmetic(field: Type[FieldArray]) -> None:
    """
    Bind arithmetic for the field family without resolving any kernels.
    """
    field._divmod = _ufunc.divmod_ufunc(field)
    field._remainder = _ufunc.remainder_ufunc(field)
    field._square = _ufunc.square_ufunc(field)
    field._matmul = _ufunc.matmul_ufunc(field)

    if field.order == 2:
        _configure_gf2(field)
    elif field.degree == 1:
        _configure_prime(field)
    elif field.characteristic == 2:
        _configure_binary_extension(field)
    else:
        _configure_odd_extension(field)


def _configure_gf2(field: Type[FieldArray]) -> None:
    # In GF(2), addition modulo two is XOR and multiplication is AND.
    field._add = _lookup.add_ufunc(field, override=np.bitwise_xor)
    field._negative = _lookup.negative_ufunc(field, override=np.positive)
    field._subtract = _lookup.subtract_ufunc(field, override=np.bitwise_xor)
    field._multiply = _lookup.multiply_ufunc(field, override=np.bitwise_and)
    field._reciprocal = reciprocal(field)
    field._divide = divide(field)
    field._power = power(field)
    field._log = log(field)
    field._sqrt = sqrt(field)
    field._default_ufunc_mode = "jit-calculate"
    field._ufunc_modes = ["jit-calculate", "python-calculate"]


def _configure_prime(field: Type[FieldArray]) -> None:
    # Prime fields use integer arithmetic modulo p, even in lookup mode for additive operations.
    field._add = _calculate.add_modular(field, always_calculate=True)
    field._negative = _calculate.negative_modular(field, always_calculate=True)
    field._subtract = _calculate.subtract_modular(field, always_calculate=True)
    field._multiply = _calculate.multiply_modular(field)
    field._reciprocal = _calculate.reciprocal_modular_egcd(field)
    field._divide = _calculate.divide(field)
    field._power = _calculate.power_square_and_multiply(field)
    field._log = _calculate.log_pohlig_hellman(field)
    field._sqrt = _calculate.sqrt(field)

    field._positive_power = _calculate.positive_power_square_and_multiply(field)


def _configure_binary_extension(field: Type[FieldArray]) -> None:
    # Each bit represents one binary coefficient, so both addition and subtraction use XOR.
    field._add = _lookup.add_ufunc(field, override=np.bitwise_xor)
    field._negative = _lookup.negative_ufunc(field, override=np.positive)
    field._subtract = _lookup.subtract_ufunc(field, override=np.bitwise_xor)
    field._multiply = _calculate.multiply_binary(field)
    field._reciprocal = _calculate.reciprocal_itoh_tsujii(field)
    field._divide = _calculate.divide(field)
    field._power = _calculate.power_square_and_multiply(field)
    if is_prime(field.order - 1):
        # When the order of the multiplicative group GF(p^m)* is prime, then the Pollard-rho discrete logarithm
        # algorithm is most efficient.
        field._log = _calculate.log_pollard_rho(field)
    else:
        field._log = _calculate.log_pohlig_hellman(field)
    field._sqrt = _calculate.sqrt_binary(field)

    field._positive_power = _calculate.positive_power_square_and_multiply(field)


def _configure_odd_extension(field: Type[FieldArray]) -> None:
    # Operate on vectors of base-p coefficients to avoid carries between coefficients.
    field._add = _calculate.add_vector(field)
    field._negative = _calculate.negative_vector(field)
    field._subtract = _calculate.subtract_vector(field)
    field._multiply = _calculate.multiply_vector(field)
    field._reciprocal = _calculate.reciprocal_itoh_tsujii(field)
    field._divide = _calculate.divide(field)
    field._power = _calculate.power_square_and_multiply(field)
    field._log = _calculate.log_pohlig_hellman(field)
    field._sqrt = _calculate.sqrt(field)

    field._positive_power = _calculate.positive_power_square_and_multiply(field)


# Specialized GF(2) dispatchers
class reciprocal(_lookup.reciprocal_ufunc):
    """
    A ufunc dispatcher for the multiplicative inverse in GF(2).
    """

    _CACHE_ON_DISK = True

    @staticmethod
    def calculate(a: int) -> int:  # pragma: no cover
        if a == 0:
            raise ZeroDivisionError("Cannot compute the multiplicative inverse of 0 in a Galois field.")
        return 1


class divide(_lookup.divide_ufunc):
    """
    A ufunc dispatcher for division in GF(2).
    """

    _CACHE_ON_DISK = True

    @staticmethod
    def calculate(a: int, b: int) -> int:  # pragma: no cover
        if b == 0:
            raise ZeroDivisionError("Cannot compute the multiplicative inverse of 0 in a Galois field.")
        return a & b


class power(_lookup.power_ufunc):
    """
    A ufunc dispatcher for exponentiation in GF(2).
    """

    _CACHE_ON_DISK = True

    @staticmethod
    def calculate(a: int, b: int) -> int:  # pragma: no cover
        if a == 0 and b < 0:
            raise ZeroDivisionError("Cannot compute the multiplicative inverse of 0 in a Galois field.")
        if b == 0:
            return 1
        return a


class log(_lookup.log_ufunc):
    """
    A ufunc dispatcher for the logarithm in GF(2).
    """

    _CACHE_ON_DISK = True

    @staticmethod
    def calculate(a: int, b: int) -> int:  # pragma: no cover
        if a == 0:
            raise ArithmeticError("Cannot compute the discrete logarithm of 0 in a Galois field.")
        if b != 1:
            raise ArithmeticError("In GF(2), 1 is the only multiplicative generator.")
        return 0


class sqrt(_lookup.sqrt_ufunc):
    """
    A ufunc dispatcher for the square root in GF(2).
    """

    def implementation(self, a: FieldArray) -> FieldArray:
        return a.copy()
