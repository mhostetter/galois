"""
Select finite field arithmetic once during class construction. FieldArrayMeta
calls configure_arithmetic before Array registers these operations with NumPy.
Kernel compilation remains lazy and independent of the selected field family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

import numpy as np

from .._domains import _calculate, _lookup, _ufunc
from .._domains._kernel import ScalarKernel
from .._prime import is_prime

if TYPE_CHECKING:
    from ._array import FieldArray


def configure_arithmetic(field: Type[FieldArray]) -> None:
    """
    Bind arithmetic for the field family without resolving any kernels.
    """
    field._divmod = _ufunc.Divmod(field)
    field._remainder = _ufunc.Remainder(field)
    field._square = _ufunc.Square(field)
    field._matmul = _ufunc.Matmul(field)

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
    field._add = _ufunc.Add(field, native=np.bitwise_xor)
    field._negative = _ufunc.Negative(field, native=np.positive)
    field._subtract = _ufunc.Subtract(field, native=np.bitwise_xor)
    field._multiply = _ufunc.Multiply(field, native=np.bitwise_and)
    field._reciprocal = _ufunc.Reciprocal(field, calculate=_calculate.reciprocal_gf2)
    field._divide = _ufunc.Divide(field, calculate=_calculate.divide_gf2)
    field._power = _ufunc.Power(field, calculate=_calculate.power_gf2)
    field._log = _ufunc.Log(field, calculate=_calculate.log_gf2)
    field._sqrt = _ufunc.Sqrt(field, implementation=_calculate.sqrt_gf2)
    field._default_ufunc_mode = "jit-calculate"
    field._ufunc_modes = ["jit-calculate", "python-calculate"]


def _configure_prime(field: Type[FieldArray]) -> None:
    # Prime fields use integer arithmetic modulo p, even in lookup mode for additive operations.
    field._add = _ufunc.Add(field, calculate=_calculate.add_modular)
    field._negative = _ufunc.Negative(field, calculate=_calculate.negative_modular)
    field._subtract = _ufunc.Subtract(field, calculate=_calculate.subtract_modular)
    field._multiply = _ufunc.Multiply(field, calculate=_calculate.multiply_modular, lookup=_lookup.multiply)
    field._reciprocal = _ufunc.Reciprocal(
        field, calculate=_calculate.reciprocal_modular_egcd, lookup=_lookup.reciprocal
    )
    field._divide = _ufunc.Divide(field, calculate=_calculate.divide, lookup=_lookup.divide)
    field._power = _ufunc.Power(field, calculate=_calculate.power_square_and_multiply, lookup=_lookup.power)
    field._log = _ufunc.Log(field, calculate=_calculate.log_pohlig_hellman, lookup=_lookup.log)
    field._sqrt = _ufunc.Sqrt(field, implementation=_calculate.sqrt)

    field._positive_power = ScalarKernel(field, arity=2, calculate=_calculate.positive_power_square_and_multiply)


def _configure_binary_extension(field: Type[FieldArray]) -> None:
    # Each bit represents one binary coefficient, so both addition and subtraction use XOR.
    field._add = _ufunc.Add(field, native=np.bitwise_xor)
    field._negative = _ufunc.Negative(field, native=np.positive)
    field._subtract = _ufunc.Subtract(field, native=np.bitwise_xor)
    field._multiply = _ufunc.Multiply(field, calculate=_calculate.multiply_binary, lookup=_lookup.multiply)
    field._reciprocal = _ufunc.Reciprocal(field, calculate=_calculate.reciprocal_itoh_tsujii, lookup=_lookup.reciprocal)
    field._divide = _ufunc.Divide(field, calculate=_calculate.divide, lookup=_lookup.divide)
    field._power = _ufunc.Power(field, calculate=_calculate.power_square_and_multiply, lookup=_lookup.power)
    if is_prime(field.order - 1):
        # When the order of the multiplicative group GF(p^m)* is prime, then the Pollard-rho discrete logarithm
        # algorithm is most efficient.
        field._log = _ufunc.Log(field, calculate=_calculate.log_pollard_rho, lookup=_lookup.log)
    else:
        field._log = _ufunc.Log(field, calculate=_calculate.log_pohlig_hellman, lookup=_lookup.log)
    field._sqrt = _ufunc.Sqrt(field, implementation=_calculate.sqrt_binary)

    field._positive_power = ScalarKernel(field, arity=2, calculate=_calculate.positive_power_square_and_multiply)


def _configure_odd_extension(field: Type[FieldArray]) -> None:
    # Operate on vectors of base-p coefficients to avoid carries between coefficients.
    field._add = _ufunc.Add(
        field, calculate=_calculate.add_vector, lookup=_lookup.add, array_call=_calculate.vector_arithmetic
    )
    field._negative = _ufunc.Negative(
        field, calculate=_calculate.negative_vector, lookup=_lookup.negative, array_call=_calculate.vector_arithmetic
    )
    field._subtract = _ufunc.Subtract(
        field, calculate=_calculate.subtract_vector, lookup=_lookup.subtract, array_call=_calculate.vector_arithmetic
    )
    field._multiply = _ufunc.Multiply(field, calculate=_calculate.multiply_vector, lookup=_lookup.multiply)
    field._reciprocal = _ufunc.Reciprocal(field, calculate=_calculate.reciprocal_itoh_tsujii, lookup=_lookup.reciprocal)
    field._divide = _ufunc.Divide(field, calculate=_calculate.divide, lookup=_lookup.divide)
    field._power = _ufunc.Power(field, calculate=_calculate.power_square_and_multiply, lookup=_lookup.power)
    field._log = _ufunc.Log(field, calculate=_calculate.log_pohlig_hellman, lookup=_lookup.log)
    field._sqrt = _ufunc.Sqrt(field, implementation=_calculate.sqrt)

    field._positive_power = ScalarKernel(field, arity=2, calculate=_calculate.positive_power_square_and_multiply)
