"""
A module that defines the bit-packed GF(2) array class.
"""

from __future__ import annotations

import numbers
import sys
from math import ceil, copysign, floor
from typing import Any, Sequence

import numba
import numpy as np
from numba import int64, uint64
from typing_extensions import Final, Literal, Self

from .._domains._array import Array
from .._domains._function import Function
from .._domains._linalg import _check_square
from .._domains._ufunc import UFunc
from .._helper import export, verify_isinstance
from ..typing import ArrayLike, DTypeLike, ElementLike
from ._array import FieldArray
from ._gf2 import GF2
from ._ufunc import Matmul

_HAS_BITWISE_COUNT = np.lib.NumpyVersion(np.__version__) >= "2.0.0"

###############################################################################
# Conversions
###############################################################################


def packbits(a: GF2, axis: int = None, bitorder: str = "big"):
    if isinstance(a, GF2BP):
        return a

    verify_isinstance(a, GF2)
    if bitorder != "big":
        raise NotImplementedError(f"Bit-packed GF(2) arrays only support bitorder='big', not {bitorder!r}.")

    axis = GF2BP.DEFAULT_AXIS if axis is None else axis
    axis_element_count = 1 if a.ndim == 0 else a.shape[axis]
    return GF2BP(np.packbits(a.view(np.ndarray), axis=axis), axis, axis_element_count)


def unpackbits(a: GF2BP, axis: int = None, count: int = None, bitorder: str = "big"):
    if isinstance(a, GF2):
        return a

    if bitorder != "big":
        raise NotImplementedError(f"Bit-packed GF(2) arrays only support bitorder='big', not {bitorder!r}.")

    if axis is None:
        axis = a._axis

    if count is None:
        count = a._axis_element_count

    if axis != a._axis:
        raise ValueError(f"You are requesting to unpack along a different axis ({axis} vs {a._axis})!")

    if count != a._axis_element_count:
        raise ValueError(
            "You are requesting a different axis element count than what was used "
            f"({count} vs {a._axis_element_count})!"
        )

    return GF2._view(np.unpackbits(a.view(np.ndarray), axis=axis, count=count))


def _unpack(x):
    """
    Unpack bit-packed arrays, including those nested in sequences, and leave other arguments unchanged.
    """
    if isinstance(x, GF2BP):
        return unpackbits(x)
    if isinstance(x, (list, tuple)):
        return type(x)(_unpack(i) for i in x)
    return x


def _pack(x, axis: int = -1):
    """
    Pack GF(2) arrays, including those nested in tuples. Scalars and integer results are left unchanged.
    """
    if isinstance(x, tuple):
        return tuple(_pack(i, axis) for i in x)
    if isinstance(x, GF2) and x.ndim > 0:
        return packbits(x, axis=axis)
    return x


###############################################################################
# Compiled kernels
#
# Rows of packed bytes are padded to whole 64-bit words, so one XOR adds 64 elements.
# np.packbits() stores the first element in the most significant bit of each byte. Within
# a native word, element j is therefore at bit (j % 64) ^ _BIT_ORDER.
###############################################################################

_BIT_ORDER = 7 if sys.byteorder == "little" else 63


def _to_words(rows: np.ndarray, copies: int = 1) -> np.ndarray:
    """
    Copy packed rows into the first of `copies` equally sized blocks of zeroed 64-bit words.
    """
    m, n_bytes = rows.shape
    words = np.zeros((m, copies * ((n_bytes + 7) // 8)), dtype=np.uint64)
    words.view(np.uint8)[:, :n_bytes] = rows
    return words


def _to_bytes(words: np.ndarray, n_bytes: int) -> np.ndarray:
    return words.view(np.uint8)[:, :n_bytes]


class matmul_words_jit(Function):
    """
    Multiply matrices with packed rows. Row i of the product is the sum of the rows of B selected by row i of A.
    """

    def __call__(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        C = self.function(_to_words(A), _to_words(B))
        return _to_bytes(C, B.shape[1])

    _SIGNATURE = numba.types.FunctionType(uint64[:, ::1](uint64[:, ::1], uint64[:, ::1]))

    def _make_implementation(self, mode):
        BIT_ORDER = _BIT_ORDER

        def implementation(A, B):
            M, N = A.shape[0], B.shape[1]
            C = np.zeros((M, N), dtype=np.uint64)
            for i in range(M):
                for j in range(B.shape[0]):
                    if (A[i, j // 64] >> np.uint64((j % 64) ^ BIT_ORDER)) & np.uint64(1):
                        for k in range(N):
                            C[i, k] ^= B[j, k]
            return C

        return implementation


class inv_words_jit(Function):
    """
    Invert a matrix with packed rows by reducing [A | I] to [I | A^-1].
    """

    def __call__(self, A: np.ndarray) -> np.ndarray:
        n, n_bytes = A.shape
        AI = _to_words(A, copies=2)
        rows = np.arange(n)
        identity = AI.view(np.uint8)[:, AI.shape[1] * 4 :]  # The second half of each row
        identity[rows, rows // 8] = 128 >> (rows % 8)
        if self.function(AI) != n:
            raise np.linalg.LinAlgError("Singular matrix")
        return identity[:, :n_bytes]

    _SIGNATURE = numba.types.FunctionType(int64(uint64[:, ::1]))

    def _make_implementation(self, mode):
        BIT_ORDER = _BIT_ORDER

        def implementation(A):
            """
            Reduce A in place and return the number of pivots found before the first column without one.
            """
            M = A.shape[0]
            for j in range(M):
                word = j // 64
                bit = np.uint64((j % 64) ^ BIT_ORDER)

                # Find the first available pivot and swap it into row j. Earlier words are already zero in both rows.
                i = j
                while i < M and not (A[i, word] >> bit) & np.uint64(1):
                    i += 1
                if i == M:
                    return j
                # Loops over slices start at zero, which lets Numba omit negative index checks and vectorize them.
                pivot = A[j, word:]
                if i != j:
                    row = A[i, word:]
                    for k in range(pivot.size):
                        value = row[k]
                        row[k] = pivot[k]
                        pivot[k] = value

                for i in range(M):
                    if i != j and (A[i, word] >> bit) & np.uint64(1):
                        row = A[i, word:]
                        for k in range(pivot.size):
                            row[k] ^= pivot[k]
            return M

        return implementation


###############################################################################
# NumPy operations
###############################################################################


class BitpackedUFunc(UFunc):
    """
    Operate directly on packed bytes when a bitwise equivalent exists and the operands
    share a layout. Otherwise, compute on unpacked GF(2) arrays and pack the result.
    """

    _MASKED_FALLBACK = False

    def __init__(self, domain, *, bitwise: np.ufunc | None = None):
        super().__init__(domain)
        self.bitwise = bitwise

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        if "where" in kwargs or method == "at":
            raise NotImplementedError(
                f"The NumPy ufunc {ufunc.__name__!r} does not support 'where' or 'at' on bit-packed arrays."
            )
        # Array.__array_ufunc__() adds these loop options. They are chosen again for the unpacked arrays.
        kwargs = {key: value for key, value in kwargs.items() if key not in ("casting", "dtype")}
        outputs = kwargs.pop("out", (None,))
        if len(outputs) > 1:
            raise NotImplementedError(
                f"The NumPy ufunc {ufunc.__name__!r} does not support 'out' on bit-packed arrays."
            )

        output = self._call_packed(method, inputs)
        if output is None:
            output = self._call_unpacked(ufunc, method, inputs, kwargs)
        return output if outputs[0] is None else self._write(output, outputs[0])

    def _call_packed(self, method, inputs):
        """
        Return the packed result, or None if the operation needs unpacked operands.
        """
        first = inputs[0]
        if self.bitwise is None or method != "__call__" or not all(isinstance(x, GF2BP) for x in inputs):
            return None
        if any(x.shape != first.shape or x._axis % x.ndim != first._axis % first.ndim for x in inputs):
            # Broadcasting may expand the packed axis
            return None
        output = self.bitwise(*(x.view(np.ndarray) for x in inputs))
        return GF2BP(output, first._axis, first._axis_element_count)

    def _call_unpacked(self, ufunc, method, inputs, kwargs):
        packed = next(x for x in inputs if isinstance(x, GF2BP))
        output = getattr(ufunc, method)(*_unpack(tuple(inputs)), **kwargs)
        ndim = np.ndim(output[0] if isinstance(output, tuple) else output)
        return _pack(output, packed._axis if ndim == packed.ndim else GF2BP.DEFAULT_AXIS)

    @staticmethod
    def _write(output, out):
        if np.shape(output) != out.shape:
            raise ValueError(f"Output shape {out.shape} does not match the result shape {np.shape(output)}.")
        output = _unpack(output)
        if isinstance(out, GF2BP):
            output = packbits(output, axis=out._axis)
        np.copyto(out.view(np.ndarray), output.view(np.ndarray), casting="unsafe")
        return out


class BitpackedMultiply(BitpackedUFunc):
    """
    Multiplication with support for outer products of packed arrays.
    """

    def _call_packed(self, method, inputs):
        if method == "outer" and all(isinstance(x, GF2BP) for x in inputs):
            # Unpack the first argument and propagate the bit-packed second argument
            a, b = inputs
            output = np.multiply.outer(unpackbits(a).view(np.ndarray), b.view(np.ndarray))
            return GF2BP(output, b._axis % b.ndim - b.ndim, b._axis_element_count)
        return super()._call_packed(method, inputs)


class BitpackedDivide(BitpackedUFunc):
    """
    Division and reciprocal. The only valid divisor in GF(2) is 1, so the result is always a copy of the first operand.
    """

    def _call_packed(self, method, inputs):
        first, divisor = inputs[0], inputs[-1]
        if method != "__call__" or not all(isinstance(x, GF2BP) for x in inputs):
            return None
        if np.broadcast_shapes(first.shape, divisor.shape) != first.shape:
            return None

        # Leave zeros in the divisor to the unpacked operation, which raises the appropriate error
        shape = [1] * divisor.ndim
        shape[divisor._axis] = -1
        ones = np.packbits(np.ones(divisor._axis_element_count, dtype=np.uint8)).reshape(shape)
        if not np.all(divisor.view(np.ndarray) == ones):
            return None
        return first.copy()


class BitpackedLog(BitpackedUFunc):
    """
    The only logarithm in GF(2) is log(1) = 0, so the exponents can also be packed.
    """

    def _call_unpacked(self, ufunc, method, inputs, kwargs):
        (a,) = inputs
        output = getattr(ufunc, method)(unpackbits(a), **kwargs)
        return packbits(GF2._view(output.astype(np.uint8)), axis=a._axis)


class BitpackedMatmul(Matmul, BitpackedUFunc):
    """
    Matrix multiplication with compiled matrix-matrix products of packed arrays.
    """

    def __init__(self, domain):
        BitpackedUFunc.__init__(self, domain)
        self._product = matmul_words_jit(domain)

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        return BitpackedUFunc.__call__(self, ufunc, method, inputs, kwargs, meta)

    def _call_packed(self, method, inputs):
        a, b = inputs
        if not (isinstance(a, GF2BP) and isinstance(b, GF2BP) and a.ndim == 2 and b.ndim in (1, 2)):
            return None
        if a.shape[1] != b.shape[0] or 0 in a.shape + b.shape:
            return None

        axis = a._axis % a.ndim
        if b.ndim == 1:
            if axis != 1:
                return None
            return packbits(GF2._view(self._parity(a.view(np.ndarray) & b.view(np.ndarray))))

        if b._axis % b.ndim != axis:
            b = packbits(unpackbits(b), axis=axis)
        n = b.shape[1] if axis == 1 else a.shape[0]
        a_packed, b_packed = a.view(np.ndarray), b.view(np.ndarray)
        if axis == 1:
            output = self._product(a_packed, b_packed)
        else:
            # Packed columns are the packed rows of the transpose, and (A B)^T = B^T A^T
            output = self._product(b_packed.T, a_packed.T).T
        return GF2BP(output, a._axis, n)

    @staticmethod
    def _parity(x: np.ndarray) -> np.ndarray:
        if _HAS_BITWISE_COUNT:
            return np.bitwise_xor.reduce(np.bitwise_count(x), axis=-1) % 2
        return np.bitwise_xor.reduce(np.unpackbits(x, axis=-1), axis=-1)


class BitpackedInverse(Function):
    """
    Invert a single packed matrix with a compiled kernel. Stacks of matrices are inverted unpacked.
    """

    def __init__(self, field):
        super().__init__(field)
        self._inverse = inv_words_jit(field)

    def __call__(self, A: GF2BP) -> GF2BP:
        verify_isinstance(A, self.field)
        n = _check_square(A)
        if A.ndim != 2 or n == 0:
            return _pack(np.linalg.inv(unpackbits(A)))

        A_packed = A.view(np.ndarray)
        if A._axis % A.ndim == 1:
            output = self._inverse(A_packed)
        else:
            # Packed columns are the packed rows of the transpose, and (A^T)^-1 = (A^-1)^T
            output = self._inverse(A_packed.T).T
        return GF2BP(output, A._axis, n)


class BitpackedFunction:
    """
    Compute a NumPy function on unpacked arrays and pack the result.
    """

    def __init__(self, func):
        self.func = func

    def __call__(self, *args, **kwargs):
        # Unpacking an output buffer would write the result to a temporary array
        if isinstance(kwargs.get("out"), GF2BP) or any(isinstance(x, GF2BP) for x in args[2:]):
            raise NotImplementedError(f"np.{self.func.__name__}() cannot write to a bit-packed array.")
        return _pack(self.func(*_unpack(args), **{key: _unpack(value) for key, value in kwargs.items()}))


class BitpackedConcatenate(BitpackedFunction):
    """
    Join packed arrays that share a packed axis without unpacking them.
    """

    def __call__(self, arrays, axis=0, *args, **kwargs):
        if not args and not kwargs and axis is not None and all(isinstance(x, GF2BP) for x in arrays):
            output = self._concatenate_packed(arrays, axis)
            if output is not None:
                return output
        return super().__call__(arrays, axis, *args, **kwargs)

    @staticmethod
    def _concatenate_packed(arrays, axis):
        """
        Return the packed result, or None if the arrays are incompatible or need unpacking.
        """
        first = arrays[0]
        ndim, packed_axis = first.ndim, first._axis % first.ndim
        if not -ndim <= axis < ndim or any(x.ndim != ndim or x._axis % ndim != packed_axis for x in arrays):
            return None
        axis %= ndim
        # Compare unpacked shapes, since different lengths can occupy the same number of bytes
        if any(x.shape[:axis] + x.shape[axis + 1 :] != first.shape[:axis] + first.shape[axis + 1 :] for x in arrays):
            return None

        count = first._axis_element_count if axis != packed_axis else sum(x._axis_element_count for x in arrays)
        if axis != packed_axis or all(x._axis_element_count % 8 == 0 for x in arrays[:-1]):
            # Every array starts on a byte boundary
            output = np.concatenate([x.view(np.ndarray) for x in arrays], axis=axis)
            return GF2BP(output, first._axis, count)

        rows = [np.moveaxis(x.view(np.ndarray), axis, -1) for x in arrays]
        output = np.zeros(rows[0].shape[:-1] + ((count + 7) // 8,), dtype=np.uint8)
        offset = 0
        for x, row in zip(arrays, rows):
            # Each byte straddles two output bytes unless the preceding elements fill whole bytes
            start, shift = divmod(offset, 8)
            output[..., start : start + row.shape[-1]] |= row >> shift
            if shift:
                spill = output[..., start + 1 : start + 1 + row.shape[-1]]
                spill |= (row << (8 - shift))[..., : spill.shape[-1]]
            offset += x._axis_element_count
        return GF2BP(np.moveaxis(output, -1, axis), first._axis, count)


class BitpackedConversion:
    """
    Convert between GF(2) arrays and their bit-packed representation.
    """

    def __init__(self, field, func):
        self.field = field
        self.func = func

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)


def _unsupported(func):
    def raise_unsupported(*args, **kwargs):
        raise NotImplementedError(f"The NumPy function {func.__name__!r} is not supported on bit-packed arrays.")

    return raise_unsupported


def _register_operations() -> None:
    """
    Replace operations inherited from GF(2), whose kernels would misinterpret packed bytes as field elements.
    """
    GF2BP._ufuncs = {ufunc: BitpackedUFunc(GF2BP) for ufunc in GF2._ufuncs}
    for ufunc, bitwise in {
        np.add: np.bitwise_xor,
        np.subtract: np.bitwise_xor,
        np.negative: np.positive,
        np.bitwise_and: np.bitwise_and,
        np.bitwise_or: np.bitwise_or,
        np.bitwise_xor: np.bitwise_xor,
    }.items():
        GF2BP._ufuncs[ufunc] = BitpackedUFunc(GF2BP, bitwise=bitwise)
    GF2BP._ufuncs[np.multiply] = BitpackedMultiply(GF2BP, bitwise=np.bitwise_and)
    for ufunc in (np.true_divide, np.floor_divide, np.reciprocal):
        GF2BP._ufuncs[ufunc] = BitpackedDivide(GF2BP)
    GF2BP._ufuncs[np.log] = BitpackedLog(GF2BP)
    GF2BP._ufuncs[np.matmul] = BitpackedMatmul(GF2BP)

    GF2BP._functions = {func: BitpackedFunction(func) for func in GF2._functions}
    GF2BP._functions[np.concatenate] = BitpackedConcatenate(np.concatenate)
    GF2BP._functions[np.linalg.inv] = BitpackedInverse(GF2BP)
    for field in (GF2, GF2BP):
        field._functions[np.packbits] = BitpackedConversion(field, packbits)
        field._functions[np.unpackbits] = BitpackedConversion(field, unpackbits)
    for func in (np.take_along_axis, np.put_along_axis):
        GF2BP._functions[func] = _unsupported(func)


###############################################################################
# Array class
###############################################################################


@export
class GF2BP(
    FieldArray,
    characteristic=2,
    degree=1,
    order=2,
    irreducible_poly_int=3,
    is_primitive_poly=True,
    primitive_element=1,
):
    r"""
    A :class:`~galois.FieldArray` subclass over $\mathrm{GF}(2)$ with a bit-packed representation.

    .. info::

        This class is a pre-generated :class:`~galois.FieldArray` subclass generated with `galois.GF(2)` and is
        included in the API for convenience.

    Examples:
        This class is equivalent, and in fact identical, to the :class:`~galois.FieldArray` subclass returned from the
        class factory :func:`~galois.GF`.

        .. ipython::

            In [2]: galois.GF2 is galois.GF(2)

            @verbatim
            In [3]: issubclass(galois.GF2, galois.FieldArray)
            Out[3]: True

            In [4]: print(galois.GF2.properties)

        Create a :class:`~galois.FieldArray` instance using :class:`~galois.GF2`'s constructor.

        .. ipython:: python

            x = galois.GF2([1, 0, 1, 1]); x
            isinstance(x, galois.GF2)

    Group:
        galois-fields
    """

    DEFAULT_AXIS = -1  # The last axis
    BIT_WIDTH = 8

    def __new__(
        cls,
        x: ElementLike | ArrayLike,
        axis: int = DEFAULT_AXIS,
        axis_element_count: int | None = None,
        dtype: DTypeLike | None = None,
        copy: bool = True,
        order: Literal["K", "A", "C", "F"] = "K",
        ndmin: int = 0,
    ) -> Self:
        dtype = cls._get_dtype(dtype)

        # The axis_element_count argument is required, but by making it optional it allows us to catch uses of the class
        # that are not supported (e.g. Random) since the argument will not be supplied.
        if isinstance(x, (tuple, list, np.ndarray, FieldArray)) and axis_element_count is not None:
            array = cls._view(np.array(x, dtype=dtype, copy=copy, order=order, ndmin=ndmin))
            array._axis = axis
            array._axis_element_count = axis_element_count

            return array

        raise NotImplementedError(
            "GF2BP is a custom bit-packed GF2 class with limited functionality. "
            "If you were using an alternate constructor (e.g. Random), then use the GF2 class and convert it to the "
            "bit-packed version by using `np.packbits`."
        )

    def __init__(
        self,
        x: ElementLike | ArrayLike,
        axis: int = DEFAULT_AXIS,
        axis_element_count: int | None = None,
        dtype: DTypeLike | None = None,
        copy: bool = True,
        order: Literal["K", "A", "C", "F"] = "K",
        ndmin: int = 0,
    ):
        pass

    def __array_finalize__(self, obj):
        """
        A NumPy dunder method that is called after "new", "view", or "new from template". It is used here to ensure
        that view casting to a Galois field array has the appropriate dtype and that the values are in the field.
        """
        super().__array_finalize__(obj)

        # Pass along attribute if they have been set already
        try:
            self._axis = obj._axis
            self._axis_element_count = obj._axis_element_count
        except AttributeError:
            pass

    def take(self, indices: ArrayLike, **kwargs: Any) -> Array:
        raise NotImplementedError(  # pragma: no cover
            "The NumPy function take is not supported on GF2BP. "
            "If you believe this scheme should be supported, "
            "please submit a GitHub issue at https://github.com/mhostetter/galois/issues.\n\n"
            "If you'd like to perform this operation on the data, you should first call "
            "`array = array.view(np.ndarray)` and then call the function."
        )

    def put(self, indices: ArrayLike, **kwargs: Any) -> Array:
        raise NotImplementedError(  # pragma: no cover
            "The NumPy function put is not supported on GF2BP. "
            "If you believe this scheme should be supported, "
            "please submit a GitHub issue at https://github.com/mhostetter/galois/issues.\n\n"
            "If you'd like to perform this operation on the data, you should first call "
            "`array = array.view(np.ndarray)` and then call the function."
        )

    @classmethod
    def Identity(cls, size: int, dtype: DTypeLike | None = None) -> Self:
        r"""
        Creates an $n \times n$ identity matrix.

        Arguments:
            size: The size $n$ along one dimension of the identity matrix.
            dtype: The :class:`numpy.dtype` of the array elements. The default is `None` which represents the smallest
                unsigned data type for this :class:`~galois.Array` subclass (the first element in
                :class:`~galois.Array.dtypes`).

        Returns:
            A 2-D identity matrix with shape `(size, size)`.
        """
        array = GF2.Identity(size, dtype=dtype)
        return np.packbits(array)

    def row_reduce(self, ncols: int | None = None, eye: Literal["left", "right"] = "left") -> Self:
        return _pack(unpackbits(self).row_reduce(ncols=ncols, eye=eye))

    def lu_decompose(self) -> tuple[Self, Self]:
        return _pack(unpackbits(self).lu_decompose())

    def plu_decompose(self) -> tuple[Self, Self, Self]:
        return _pack(unpackbits(self).plu_decompose())

    def row_space(self) -> Self:
        return _pack(unpackbits(self).row_space())

    def column_space(self) -> Self:
        return _pack(unpackbits(self).column_space())

    def left_null_space(self) -> Self:
        return _pack(unpackbits(self).left_null_space())

    def null_space(self) -> Self:
        return _pack(unpackbits(self).null_space())

    @staticmethod
    def _normalize_indexing_to_tuple(index, shape, axis=0):
        """
        Normalize indexing into a tuple of positive-only slices, integers, and/or new axes.
        NOTE: Ellipsis indexing is converted to slice indexing.

        Args:
            index: The indexing expression (int, slice, list, etc.).
            shape: Tuple of integers representing the shape of the object being indexed.

        Returns:
            A tuple of positive integers, slices, and/or new axes.
        """
        ndim = len(shape)

        if isinstance(index, numbers.Integral):
            if index < 0:
                index += shape[axis]
            return (index,)
        elif isinstance(index, slice):
            start, stop, step = index.start, index.stop, index.step
            step = step if step is not None else 1

            if step > 0:
                start = start if start is not None else 0
                stop = stop if stop is not None else shape[axis]

                # Ensure positive start and stop values if we are ascending
                if start < 0:
                    start += shape[axis]
                if stop < 0:
                    stop += shape[axis]
            else:
                # Negative steps don't work as simply as positive steps:
                # (e.g. np.arange(10)[slice(-1, -11, -1)] != np.arange(10)[slice(9, -1, -1)])
                start = start if start is not None else -1
                stop = stop if stop is not None else -shape[axis] - 1

            return (slice(start, stop, step),)
        elif isinstance(index, list):
            for i, value in enumerate(index):
                # Nested lists end up being converted to a tuple, so that section handles the recursion
                if value < 0:
                    index[i] += shape[axis]
            return (index,)
        elif index is np.newaxis:
            return (index,)
        elif isinstance(index, tuple):
            normalized = []

            num_explicit_dims = sum(1 for i in index if i is not Ellipsis)
            for i in index:
                if i is Ellipsis:
                    span = ndim - num_explicit_dims
                    expanded_dims = [slice(None)] * span
                    for e_axis, e in enumerate(expanded_dims):
                        expanded_dims[e_axis] = GF2BP._normalize_indexing_to_tuple(e, shape, axis)[0]
                        axis += 1
                    normalized.extend(expanded_dims)
                else:
                    i_normalized = GF2BP._normalize_indexing_to_tuple(i, shape, axis)
                    normalized.extend(i_normalized)
                    if i_normalized is not (np.newaxis,):
                        axis += 1

            return tuple(normalized)
        elif isinstance(index, (Sequence, np.ndarray)):
            # Boolean mask or fancy indexing can remain as-is
            return (index,)
        else:
            raise TypeError(f"Unsupported indexing type: {type(index)}")  # pragma: no cover

    def get_index_parameters(self, index):
        normalized_index = self._normalize_indexing_to_tuple(index, self.shape)

        assert isinstance(normalized_index, tuple)

        bit_width: Final[int] = self.BIT_WIDTH
        packed_shape = self.view(np.ndarray).shape
        packed_axis = len(packed_shape) + self._axis if self._axis < 0 else self._axis
        packed_index = tuple()
        unpacked_index = tuple()
        shape = tuple()
        axes_in_index = len(normalized_index)
        axis = 0
        for i in normalized_index:
            is_unpacked_axis = axis != packed_axis
            if isinstance(i, numbers.Integral):
                if is_unpacked_axis and self.ndim > 1:
                    packed_index += (i,)

                    # If we have multidimensional indexing, then we will need to re-index the same way after reshaping
                    if axes_in_index > 1:
                        unpacked_index = (0,)
                        shape += (1,)
                else:
                    packed_index += (i // bit_width,)
                    unpacked_index += (i % bit_width,)

                    if axes_in_index > 1:
                        shape += (1,)
            elif isinstance(i, slice):
                calculate_shape = True

                if is_unpacked_axis:
                    packed_index += (i,)
                    # the packed index will already filter, so we just select everything after
                    unpacked_index += (slice(None),)
                else:
                    if i.step < 0:
                        # If we have negative stepping, then it's necessary to unpack fully and use the unpacked
                        # indexing. Otherwise, we can end up with an odd situation where we reverse the packed version
                        # and the last element unpacks to a different width than what was originally packed.
                        unpacked_index += (i,)
                        packed_index += (slice(None),)
                        shape += (packed_shape[axis],)
                        calculate_shape = False
                    else:
                        packed_start = int(floor(i.start / bit_width))

                        if i.stop >= 0:
                            packed_stop = int(ceil(i.stop / bit_width))
                            packed_stop = max(packed_stop, packed_start + 1)
                        else:
                            packed_stop = int(floor(i.stop / bit_width)) - 1

                        if i.step >= 0:
                            packed_step = int(ceil(i.step / bit_width))
                        else:
                            packed_step = int(floor(i.step / bit_width))

                        packed_index += (slice(packed_start, packed_stop, packed_step),)
                        unpacked_index += (
                            slice(
                                int(copysign(abs(i.start) % bit_width, i.start)),
                                int(
                                    copysign(
                                        abs(i.start) % bit_width + abs(i.stop - i.start),
                                        i.stop,
                                    )
                                ),
                                i.step,
                            ),
                        )

                if calculate_shape:
                    packed_slice = packed_index[-1]
                    abs_step = abs(packed_slice.step)
                    slice_size = max(0, abs(packed_slice.stop - packed_slice.start) // abs_step)
                    shape += (slice_size,)
            elif isinstance(i, (Sequence, np.ndarray)):
                if is_unpacked_axis:
                    shape += (len(i),)
                    packed_index += (i,)
                    if not isinstance(i, np.ndarray) or i.ndim == 1:
                        # The packed_index will select the specific elements, so we can just select in order afterwards
                        unpacked_index += (np.arange(len(i)),)
                    else:
                        unpacked_index += (slice(None),)
                else:
                    if isinstance(index, np.ndarray) and index.dtype == bool:
                        mask_packed = [False] * packed_shape[axis]
                        for j, _ in enumerate(i):
                            mask_packed[j // bit_width] |= True
                        packed_index = mask_packed
                        unpacked_index = i
                        shape += (max(len(mask_packed), 1),)
                    else:
                        # Adjust indexing for this packed axis.
                        data = np.array([s // bit_width for s in i], dtype=self.dtype)
                        # Remove duplicate entries, including nested arrays.
                        if data.ndim > 1:
                            rows = []
                            for _, row_data in enumerate(data):
                                _, unique_indices = np.unique(row_data, return_index=True)
                                # Maintain the original order.
                                rows.append(row_data[np.sort(unique_indices)])
                            data = np.vstack(rows)
                        else:
                            _, unique_indices = np.unique(data, return_index=True)
                            # Maintain the original order.
                            data = data[np.sort(unique_indices)]

                        packed_index += (data,)
                        shape += (packed_shape[axis],)
                        if data.ndim == 1:
                            unpacked_index += ([s % bit_width for s in i],)
            elif i is np.newaxis:
                unpacked_index += (i,)
                axis -= 1  # Don't count new axes
            else:
                raise NotImplementedError(  # pragma: no cover
                    f"The following indexing scheme is not supported:\n{index}\n"
                    "If you believe this scheme should be supported, "
                    "please submit a GitHub issue at https://github.com/mhostetter/galois/issues.\n\n"
                    "If you'd like to perform this operation on the data, you should first call "
                    "`array = array.view(np.ndarray)` and then call the function."
                )

            axis += 1

        # Catch any remaining indexing for the rest of the shape if not all axes were specified.
        if axis < len(packed_shape):
            shape += (-1,)

        return packed_index, unpacked_index, shape

    @property
    def shape(self):
        # A cast to np.ndarray is needed to get the packed shape
        packed_shape = list(self.view(np.ndarray).shape)
        packed_shape[self._axis] = self._axis_element_count
        unpacked_shape = tuple(packed_shape)
        return unpacked_shape

    def get_unpacked_value(self, index):
        # Numpy indexing is handled primarily in
        # https://github.com/numpy/numpy/blob/maintenance/1.26.x/numpy/core/src/multiarray/mapping.c#L1435
        packed_index, unpacked_index, shape = self.get_index_parameters(index)

        packed = self.view(np.ndarray)[packed_index]

        if np.isscalar(packed):
            packed = GF2BP([packed], self._axis, self._axis_element_count).view(np.ndarray)

        if len(packed) > 0:
            if len(shape) > 0:
                packed = packed.reshape(shape)

            unpacked = np.unpackbits(packed, axis=self._axis, count=self._axis_element_count)
            value = unpacked[unpacked_index]
            if np.isscalar(value):
                value_gf2 = GF2(value, dtype=self.dtype)
            else:
                value_gf2 = GF2._view(value)

            if any([i for i, x in enumerate(unpacked_index) if x is np.newaxis]):
                # If we are adding dimensions to the array, then it will be a copy, so prevent writes to the array in case
                # the user is expecting to have a view on the same data.
                value_gf2.flags.writeable = False
        else:
            value_gf2 = GF2([], dtype=self.dtype)

        return value_gf2

    def __getitem__(self, item):
        return self.get_unpacked_value(item)

    def set_unpacked_value(self, index, value):
        assert not isinstance(value, GF2BP)

        packed_index, unpacked_index, shape = self.get_index_parameters(index)

        packed = self.view(np.ndarray)[packed_index]

        if np.isscalar(packed):
            packed = GF2BP([packed], self._axis, self._axis_element_count).view(np.ndarray)

        if len(packed) > 0:
            if len(shape) > 0:
                packed = packed.reshape(shape)

            unpacked = np.unpackbits(packed, axis=self._axis, count=self._axis_element_count)
            unpacked[unpacked_index] = value

            repacked = np.packbits(unpacked.view(np.ndarray), axis=self._axis)
            # Map the unpacked index back to a packed index, but for the subportion of packed (i.e. repacked)
            repacked_index, _, _ = self.get_index_parameters(unpacked_index)

            self.view(np.ndarray)[packed_index] = repacked[repacked_index]

    def __setitem__(self, item, value):
        self.set_unpacked_value(item, value)


_register_operations()
GF2BP.compile("auto")
