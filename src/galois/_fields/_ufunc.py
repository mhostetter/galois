"""
Finite-field ufuncs reuse the domain layer's NumPy validation and output handling.
Field arithmetic configuration selects the logarithm kernel and square root algorithm.
Matrix products delegate to the existing linear algebra implementation.
"""

from __future__ import annotations

import numpy as np

from .._domains._linalg import _lapack_result_dtype, matmul_jit
from .._domains._ufunc import ScalarUFunc, UFunc
from ._gf2_linalg import matmul_gf2_jit


class Divmod(UFunc):
    """
    Compute the field quotient and a zero remainder.
    """

    _MASKED_FALLBACK = False

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_domain(ufunc, inputs, meta)
        outputs = kwargs.pop("out", (None, None))
        quotient, remainder = outputs
        where = kwargs.get("where", True)
        shape = self._broadcast_shape(method, inputs, where, outputs)
        if quotient is None:
            quotient = self.domain.Zeros(shape, dtype=meta["dtype"])
        kwargs["out"] = (quotient,)
        meta["out"] = quotient
        # Read both operands before clearing the remainder, which may alias either one.
        divide = self.domain._divide
        if "where" in kwargs:
            q = divide._call_masked(np.divide, method, inputs, kwargs, meta)
        else:
            q = divide(np.divide, method, inputs, kwargs, meta)
        r = self.domain._remainder.zeros(shape, meta["dtype"], remainder, where)
        return q, r


class Remainder(UFunc):
    """
    A field division has remainder zero.
    """

    _MASKED_FALLBACK = False

    def zeros(self, shape, dtype, out, where):
        if out is None:
            return self.domain.Zeros(shape, dtype=dtype)
        np.copyto(out.view(np.ndarray), 0, where=where, casting="unsafe")
        return out

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_domain(ufunc, inputs, meta)
        if method in ("__call__", "outer"):
            where = kwargs.get("where", True)
            shape = self._broadcast_shape(method, inputs, where, kwargs.get("out", ()))
            return self.zeros(shape, meta["dtype"], meta.get("out"), where)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        # frompyfunc has only an object loop. NumPy 1.21 otherwise looks for the storage dtype.
        if method != "at":
            kwargs["dtype"] = np.object_
        output = getattr(self._zero, method)(*inputs, **kwargs)
        return self._view_output_as_domain(output, meta)

    _zero = np.frompyfunc(lambda a, b: 0, 2, 1)


class Log(ScalarUFunc):
    """
    Return integer exponents relative to the field's primitive element.
    """

    arity = 2
    _INTEGER_OUTPUT = True

    def _output_maximum(self) -> int:
        # The multiplicative group has order q - 1, so exponents range from 0 to q - 2.
        return self.domain.order - 2

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        inputs = list(inputs) + [int(self.domain.primitive_element)]
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        # A 0-D input with the object dtype returns a Python int, which has no dtype. NumPy scalars from the
        # JIT-compiled ufuncs are returned unchanged.
        if "out" in meta:
            return meta["out"]
        if isinstance(output, np.ndarray) and output.dtype == np.object_ and meta["dtype"] != np.object_:
            output = output.astype(int)
        return output


class Sqrt(UFunc):
    """
    Apply the configured square root algorithm to selected field elements.
    """

    _MASKED_FALLBACK = False

    def _result_dtype(self, inputs, kwargs, meta):
        # Odd fields with q = 1 mod 4 collect roots in a default-dtype field.Zeros array.
        if self.domain.order % 4 == 1:
            return np.dtype(self.domain.dtypes[0])
        return meta["dtype"]

    def __init__(self, field, *, implementation):
        super().__init__(field)
        self.implementation = implementation

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        a = inputs[0]
        if "where" in kwargs:
            # Masked non-squares must not trigger an arithmetic error.
            a = self.domain._view(np.where(kwargs["where"], a.view(np.ndarray), 0))
        if a.ndim == 0:
            # The implementations use fancy indexing, which 0-D arrays do not support
            roots = self.implementation(self.domain, a.reshape(1))[0]
        else:
            roots = self.implementation(self.domain, a)
        out = meta.get("out")
        if out is None:
            return roots
        np.copyto(out.view(np.ndarray), roots.view(np.ndarray), where=kwargs.get("where", True), casting="unsafe")
        return out


class Matmul(UFunc):
    """
    Validate NumPy matrix product options before dispatching to field linear algebra.
    """

    _MASKED_FALLBACK = False

    _CALL_KWARGS = frozenset(("out", "dtype"))

    def _result_dtype(self, inputs, kwargs, meta):
        if kwargs.get("dtype") is not None:
            return self.domain._get_dtype(kwargs["dtype"])
        if self.domain._is_prime_field and all(isinstance(x, self.domain) for x in inputs):
            return _lapack_result_dtype(*inputs)
        return meta["dtype"]

    def _normalize_kwargs(self, ufunc, method, inputs, kwargs, meta):
        if "axes" in kwargs:
            # NumPy passes explicit trailing core dimensions for ndarray.__imatmul__.
            axes = kwargs.pop("axes")
            left = (-1,) if np.ndim(inputs[0]) == 1 else (-2, -1)
            right = (-1,) if np.ndim(inputs[1]) == 1 else (-2, -1)
            core_dims = int(len(left) == 2) + int(len(right) == 2)
            result = tuple(range(-core_dims, 0))
            if not (
                isinstance(axes, list)
                and all(isinstance(axis, tuple) and all(isinstance(i, int) for i in axis) for axis in axes)
                and axes == [left, right, result]
            ):
                raise NotImplementedError(f"np.matmul() does not support axes={axes!r} on finite-field arrays.")
        super()._normalize_kwargs(ufunc, method, inputs, kwargs, meta)

    def __init__(self, field):
        super().__init__(field)
        self._product = matmul_gf2_jit(field) if field.order == 2 else matmul_jit(field)

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        return self._product(*inputs, **kwargs)
