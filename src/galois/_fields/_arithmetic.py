"""
Select finite field arithmetic once during class construction. FieldArrayMeta
calls configure_arithmetic before register_operations binds the NumPy entry points.
Kernel compilation remains lazy and independent of the selected field family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

import numpy as np

from .._domains import _calculate as _generic
from .._domains import _linalg, _modular
from .._domains import _ufunc as _domain_ufunc
from .._domains._kernel import ScalarKernel
from .._prime import is_prime
from . import _calculate, _gf2_linalg, _lookup
from . import _ufunc as _field_ufunc

if TYPE_CHECKING:
    from ._array import FieldArray


def integer_modulus(field: Type[FieldArray]) -> int | None:
    """
    Only prime fields use canonical integer residues for both addition and multiplication.
    """
    return field.characteristic if field.is_prime_field else None


def configure_arithmetic(field: Type[FieldArray]) -> None:
    """
    Bind arithmetic for the field family without resolving any kernels.
    """
    _configure_modes(field)
    field._divmod = _field_ufunc.Divmod(field)
    field._remainder = _field_ufunc.Remainder(field)
    field._square = _domain_ufunc.Square(field)
    matrix_product = _gf2_linalg.GF2MatrixProduct if field.order == 2 else _linalg.MatrixProduct
    product = matrix_product(field, modulus=integer_modulus(field))
    field._matmul = _domain_ufunc.Matmul(field, product=product)

    if field.order == 2:
        _configure_gf2(field)
    elif field.degree == 1:
        _configure_prime(field)
    elif field.characteristic == 2:
        _configure_binary_extension(field)
    else:
        _configure_odd_extension(field)


def _configure_modes(field: Type[FieldArray]) -> None:
    """
    Select available modes without building tables or compiling kernels.
    """
    if field.order == 2:
        field._ufunc_modes = ["jit-calculate", "python-calculate"]
        field._default_ufunc_mode = "jit-calculate"
    elif field.dtypes == [np.object_]:
        field._ufunc_modes = ["python-calculate"]
        field._default_ufunc_mode = "python-calculate"
    else:
        field._ufunc_modes = ["jit-lookup", "jit-calculate", "python-calculate"]
        field._default_ufunc_mode = "jit-lookup" if field.order <= 2**20 else "jit-calculate"


def _configure_gf2(field: Type[FieldArray]) -> None:
    # In GF(2), addition modulo two is XOR and multiplication is AND.
    field._add = _domain_ufunc.Add(field, native=np.bitwise_xor)
    field._negative = _domain_ufunc.Negative(field, native=np.positive)
    field._subtract = _domain_ufunc.Subtract(field, native=np.bitwise_xor)
    field._multiply = _domain_ufunc.Multiply(field, native=np.bitwise_and)
    field._reciprocal = _domain_ufunc.Reciprocal(field, calculate=_calculate.reciprocal_gf2)
    field._divide = _domain_ufunc.Divide(field, calculate=_calculate.divide_gf2)
    field._power = _domain_ufunc.Power(field, calculate=_calculate.power_gf2)
    field._log = _field_ufunc.Log(field, calculate=_calculate.log_gf2)
    field._sqrt = _field_ufunc.Sqrt(field, implementation=_calculate.sqrt_gf2)


def _configure_prime(field: Type[FieldArray]) -> None:
    # Prime fields use integer arithmetic modulo p, even in lookup mode for additive operations.
    field._add = _domain_ufunc.Add(field, calculate=_modular.add)
    field._negative = _domain_ufunc.Negative(field, calculate=_modular.negative)
    field._subtract = _domain_ufunc.Subtract(field, calculate=_modular.subtract)
    field._multiply = _domain_ufunc.Multiply(field, calculate=_modular.multiply, lookup=_lookup.multiply)
    field._reciprocal = _domain_ufunc.Reciprocal(field, calculate=_modular.reciprocal, lookup=_lookup.reciprocal)
    field._divide = _domain_ufunc.Divide(field, calculate=_generic.divide, lookup=_lookup.divide)
    field._power = _domain_ufunc.Power(field, calculate=_generic.power_square_and_multiply, lookup=_lookup.power)
    field._log = _field_ufunc.Log(field, calculate=_calculate.log_pohlig_hellman, lookup=_lookup.log)
    field._sqrt = _field_ufunc.Sqrt(field, implementation=_calculate.sqrt)

    field._positive_power = ScalarKernel(field, arity=2, calculate=_generic.positive_power_square_and_multiply)


def _configure_binary_extension(field: Type[FieldArray]) -> None:
    # Each bit represents one binary coefficient, so both addition and subtraction use XOR.
    field._add = _domain_ufunc.Add(field, native=np.bitwise_xor)
    field._negative = _domain_ufunc.Negative(field, native=np.positive)
    field._subtract = _domain_ufunc.Subtract(field, native=np.bitwise_xor)
    field._multiply = _domain_ufunc.Multiply(field, calculate=_calculate.multiply_binary, lookup=_lookup.multiply)
    field._reciprocal = _domain_ufunc.Reciprocal(
        field, calculate=_calculate.reciprocal_itoh_tsujii, lookup=_lookup.reciprocal
    )
    field._divide = _domain_ufunc.Divide(field, calculate=_generic.divide, lookup=_lookup.divide)
    field._power = _domain_ufunc.Power(field, calculate=_generic.power_square_and_multiply, lookup=_lookup.power)
    if is_prime(field.order - 1):
        # When the order of the multiplicative group GF(p^m)* is prime, then the Pollard-rho discrete logarithm
        # algorithm is most efficient.
        field._log = _field_ufunc.Log(field, calculate=_calculate.log_pollard_rho, lookup=_lookup.log)
    else:
        field._log = _field_ufunc.Log(field, calculate=_calculate.log_pohlig_hellman, lookup=_lookup.log)
    field._sqrt = _field_ufunc.Sqrt(field, implementation=_calculate.sqrt_binary)

    field._positive_power = ScalarKernel(field, arity=2, calculate=_generic.positive_power_square_and_multiply)


def _configure_odd_extension(field: Type[FieldArray]) -> None:
    # Operate on vectors of base-p coefficients to avoid carries between coefficients.
    field._add = _domain_ufunc.Add(
        field, calculate=_calculate.add_vector, lookup=_lookup.add, array_call=_calculate.vector_arithmetic
    )
    field._negative = _domain_ufunc.Negative(
        field, calculate=_calculate.negative_vector, lookup=_lookup.negative, array_call=_calculate.vector_arithmetic
    )
    field._subtract = _domain_ufunc.Subtract(
        field, calculate=_calculate.subtract_vector, lookup=_lookup.subtract, array_call=_calculate.vector_arithmetic
    )
    field._multiply = _domain_ufunc.Multiply(field, calculate=_calculate.multiply_vector, lookup=_lookup.multiply)
    field._reciprocal = _domain_ufunc.Reciprocal(
        field, calculate=_calculate.reciprocal_itoh_tsujii, lookup=_lookup.reciprocal
    )
    field._divide = _domain_ufunc.Divide(field, calculate=_generic.divide, lookup=_lookup.divide)
    field._power = _domain_ufunc.Power(field, calculate=_generic.power_square_and_multiply, lookup=_lookup.power)
    field._log = _field_ufunc.Log(field, calculate=_calculate.log_pohlig_hellman, lookup=_lookup.log)
    field._sqrt = _field_ufunc.Sqrt(field, implementation=_calculate.sqrt)

    field._positive_power = ScalarKernel(field, arity=2, calculate=_generic.positive_power_square_and_multiply)
