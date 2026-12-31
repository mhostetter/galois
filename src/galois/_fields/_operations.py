"""
Register finite-field NumPy operations after arithmetic selection. Each concrete
field owns its maps and operation instances for the lifetime of the class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

import numpy as np

from .._domains import _convolution
from .._domains import _linalg as _domain_linalg
from .._domains._operations import initialize_operations
from . import _fft, _gf2_linalg
from . import _linalg as _field_linalg
from ._arithmetic import integer_modulus

if TYPE_CHECKING:
    from ._array import FieldArray


def register_operations(field: Type[FieldArray]) -> None:
    """
    Bind the configured arithmetic and numerical functions before polynomial construction.
    """
    ufuncs = {
        np.add: field._add,
        np.negative: field._negative,
        np.subtract: field._subtract,
        np.multiply: field._multiply,
        np.reciprocal: field._reciprocal,
        np.floor_divide: field._divide,
        np.true_divide: field._divide,
        np.divmod: field._divmod,
        np.remainder: field._remainder,
        np.power: field._power,
        np.square: field._square,
        np.log: field._log,
        np.sqrt: field._sqrt,
        np.matmul: field._matmul,
    }

    modulus = integer_modulus(field)
    field._convolve = _convolution.Convolve(field, modulus=modulus)
    field._fft = _fft.FFT(field)
    field._ifft = _fft.IFFT(field)
    functions = {
        np.convolve: field._convolve,
        np.fft.fft: field._fft,
        np.fft.ifft: field._ifft,
        np.dot: _domain_linalg.Dot(field, modulus=modulus),
        np.vdot: _domain_linalg.VDot(field, modulus=modulus),
        np.inner: _domain_linalg.Inner(field, modulus=modulus),
        np.outer: _domain_linalg.Outer(field, modulus=modulus),
        np.kron: _domain_linalg.Kron(field),
        np.linalg.det: _field_linalg.Determinant(field),
        np.linalg.matrix_rank: _field_linalg.MatrixRank(field),
        np.linalg.solve: _field_linalg.Solve(field),
        np.linalg.inv: _gf2_linalg.GF2Inverse(field) if field.order == 2 else _field_linalg.Inverse(field),
    }
    initialize_operations(field, ufuncs, functions)
