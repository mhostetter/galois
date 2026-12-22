"""
NumPy operations own validation, array conversion and output handling. Field
configuration supplies native ufuncs or scalar factories. Only kernel construction
calls factories, binding nested arithmetic to the same execution mode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Type

import numba
import numpy as np
from typing_extensions import Literal

from ._dispatch import Dispatcher, ExecutionMode
from ._linalg import matmul_jit
from ._meta import ArrayMeta

_NUMPY_121 = np.lib.NumpyVersion(np.__version__) < "1.22.0"

if TYPE_CHECKING:
    from ._array import Array


class UFunc(Dispatcher):
    """
    Bind a NumPy operation to native arithmetic or scalar factories at field creation.
    Calculation is the fallback for missing lookup arithmetic. Composite operations
    can delegate directly without declaring a scalar arity or building a kernel.
    """

    # Only scalar operations declare a kernel arity.
    arity: Literal[1, 2] | None = None
    _INTEGER_OUTPUT = False
    _MASKED_FALLBACK = True

    def __init__(self, field: Type[Array], *, native=None, calculate=None, lookup=None, array_call=None):
        super().__init__(field)
        if native is not None and (calculate is not None or lookup is not None):
            raise ValueError("Native arithmetic cannot be combined with scalar factories.")
        if calculate is None and (lookup is not None or (self.arity and native is None)):
            raise ValueError("Scalar arithmetic requires a calculation factory or a native ufunc.")
        self.native = native
        self.calculate = calculate
        self.lookup = lookup
        self.array_call = array_call
        if calculate is not None:
            # Reuse immutable keys on the unlocked warm path.
            self._keys = {
                "python-calculate": (type(self), calculate, "python-calculate"),
                "jit-calculate": (type(self), calculate, "jit-calculate"),
                "jit-lookup": (type(self), lookup, "jit-lookup"),
            }

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        """
        Invokes the ufunc, either JIT-compiled or pure-Python, performing necessary verification and conversions.
        """
        raise NotImplementedError

    def _call_additive(self, ufunc, method, inputs, kwargs, meta):
        # Coefficient-vector conversion copies out and adds an axis to mask shapes.
        if (
            self.array_call is not None
            and meta["mode"] != "jit-lookup"
            and method == "__call__"
            and "out" not in kwargs
            and "where" not in kwargs
        ):
            return self.array_call(self.field, ufunc, inputs, kwargs, meta["dtype"])
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        return self._view_output_as_field(output, meta)

    @property
    def ufunc(self):
        return self.resolve(self.field.ufunc_mode)

    def resolve(self, mode: ExecutionMode) -> Callable:
        # Native ufuncs serve all modes. Normalize missing lookup implementations
        # before Dispatcher selects the owning cache and specialization key.
        if self.native is not None:
            return self.native
        if mode == "jit-lookup" and self.lookup is None:
            mode = "jit-calculate"
        return super().resolve(mode)

    def _cache_key(self, mode: ExecutionMode) -> tuple:
        # A single operation may have multiple algorithms, including private helpers.
        # The domain fixes their nested dependencies, independent of the generator.
        return self._keys[mode]

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        _, factory, _ = self._cache_key(mode)
        scalar = factory(self.field, mode)
        if mode == "python-calculate":
            return np.frompyfunc(scalar, self.arity, 1)

        signature = "int64(int64)" if self.arity == 1 else "int64(int64, int64)"
        cache = mode == "jit-calculate" and getattr(factory, "_cache_on_disk", False)
        return numba.vectorize([signature], nopython=True, cache=cache)(scalar)

    @property
    def jit_calculate(self):
        return self.resolve("jit-calculate")

    @property
    def jit_lookup(self):
        return self.resolve("jit-lookup")

    @property
    def python_calculate(self):
        return self.resolve("python-calculate")

    @property
    def ufunc_call_only(self):
        """
        Force Python integers for NumPy overrides in Python kernels (issue #358).
        """
        return self.call_only(self.field.ufunc_mode)

    def call_only(self, mode: ExecutionMode) -> Callable:
        if self.native is not None and mode == "python-calculate":
            return lambda *args, **kwargs: self.native(*args, **kwargs, dtype=np.object_)
        return self.resolve(mode)

    ###############################################################################
    # Input/output verification
    ###############################################################################

    def _verify_unary_method_not_reduction(self, ufunc, method):
        if method in ["reduce", "accumulate", "reduceat", "outer"]:
            raise ValueError(
                f"Ufunc method {method!r} is not supported on {ufunc.__name__!r}. "
                "Reduction methods are only supported on binary functions."
            )

    def _verify_binary_method_not_reduction(self, ufunc, method):
        if method in ["reduce", "accumulate", "reduceat"]:
            raise ValueError(
                f"Ufunc method {method!r} is not supported on {ufunc.__name__!r} because it takes inputs "
                f"with type {self.field!r} array and integer array. Different types do not support reduction."
            )

    def _verify_method_only_call(self, ufunc, method):
        if not method == "__call__":
            raise ValueError(
                f"Ufunc method {method!r} is not supported on {ufunc.__name__!r}. Only '__call__' is supported."
            )

    def _verify_operands_in_same_field(self, ufunc, inputs, meta):
        if len(meta["non_field_operands"]) > 0:
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires both operands to be instances of {self.field!r}, "
                f"not {[type(inputs[i]) for i in meta['operands']]}."
            )

    def _verify_operands_in_field_or_int(self, ufunc, inputs, meta):
        for i in meta["non_field_operands"]:
            if isinstance(inputs[i], (int, np.integer)):
                pass
            elif isinstance(inputs[i], np.ndarray):
                if self.field.dtypes == [np.object_]:
                    if not (inputs[i].dtype == np.object_ or np.issubdtype(inputs[i].dtype, np.integer)):
                        raise ValueError(
                            f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have "
                            f"integer dtype, not {inputs[i].dtype}."
                        )
                else:
                    if not np.issubdtype(inputs[i].dtype, np.integer):
                        raise ValueError(
                            f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have "
                            f"integer dtype, not {inputs[i].dtype}."
                        )
            else:
                raise TypeError(
                    f"Operation {ufunc.__name__!r} requires operands that are not {self.field!r} arrays to be "
                    f"integers or an integer np.ndarray, not {type(inputs[i])}."
                )

    def _verify_operands_first_field_second_int(self, ufunc, inputs, meta):
        if len(meta["operands"]) == 1:
            return

        if not isinstance(inputs[0], self.field):
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires the first operand to be a {self.field!r} array, "
                f"not {type(inputs[0])}."
            )
        if isinstance(inputs[meta["operands"][1]], self.field):
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires the second operand to be an integer array, "
                f"not {type(inputs[meta['operands'][1]])}."
            )

        second = inputs[meta["operands"][1]]
        if isinstance(second, (int, np.integer)):
            return

        if isinstance(second, np.ndarray):
            if self.field.dtypes == [np.object_]:
                if not (second.dtype == np.object_ or np.issubdtype(second.dtype, np.integer)):
                    raise ValueError(
                        f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have integer dtype, "
                        f"not {second.dtype}."
                    )
            else:
                if not np.issubdtype(second.dtype, np.integer):
                    raise ValueError(
                        f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have integer dtype, "
                        f"not {second.dtype}."
                    )
        else:
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires the second operand to be an integer or integer np.ndarray, "
                f"not {type(second)}."
            )

    ###############################################################################
    # Input/output conversion
    ###############################################################################

    @staticmethod
    def _broadcast_shape(method, inputs, where, outputs=()):
        shapes = [np.shape(x) for x in inputs]
        if method == "outer":
            shapes = [shapes[0] + shapes[1]]
        shapes.extend(out.shape for out in outputs if out is not None)
        shape = np.broadcast_shapes(*shapes, np.shape(where))
        for out in outputs:
            if out is not None and out.shape != shape:
                raise ValueError(f"Output shape {out.shape} does not match the broadcast shape {shape}.")
        return shape

    def _call_masked(self, ufunc, method, inputs, kwargs, meta):
        # Numba vectorize rejects NumPy's masked iterator. Native overrides already support it.
        if self.native is None:
            meta["mode"] = "python-calculate"
        if "out" not in kwargs:
            shape = self._broadcast_shape(method, inputs, kwargs["where"])
            if self._INTEGER_OUTPUT:
                dtype = object if meta["dtype"] == np.object_ else np.int64
                kwargs["out"] = (np.zeros(shape, dtype=dtype),)
            else:
                kwargs["out"] = (self.field.Zeros(shape, dtype=meta["dtype"]),)

        out = kwargs["out"][0]
        meta["out"] = out
        # NumPy 1.21.0 can segfault casting masked frompyfunc results into numeric
        # buffers, even for ordinary broadcast calls with explicitly reshaped inputs.
        if _NUMPY_121 and self.native is None and out.dtype != np.object_:
            buffer = np.zeros(out.shape, dtype=object)
            kwargs["out"] = (buffer,)
            self(ufunc, method, inputs, kwargs, meta)
            np.copyto(np.asarray(out), buffer, where=kwargs["where"], casting="unsafe")
            return out
        return self(ufunc, method, inputs, kwargs, meta)

    def _validate_outputs(self, ufunc, outputs, inputs, meta=None):
        if not isinstance(inputs[0], self.field) and not any(isinstance(x, self.field) for x in inputs[1:]):
            raise TypeError(f"Operation {ufunc.__name__!r} requires a {self.field!r} input.")
        for out in outputs:
            if out is None:
                continue
            if type(out) is self.field and not self._INTEGER_OUTPUT:
                pass
            elif not isinstance(out, np.ndarray):
                raise TypeError("The output must be a NumPy array.")
            elif isinstance(type(out), ArrayMeta):
                expected = "an ordinary integer array" if self._INTEGER_OUTPUT else repr(self.field)
                raise TypeError(f"Operation {ufunc.__name__!r} requires output of type {expected}, not {type(out)!r}.")
            elif out.dtype.kind != "O":
                maximum = self.field.order - (2 if self._INTEGER_OUTPUT else 1)
                if out.dtype.kind not in "iu" or np.iinfo(out.dtype).max < maximum:
                    raise TypeError(f"Output dtype {out.dtype} must represent integers from 0 to {maximum}.")
            # Numba can ignore output strides when buffering narrower inputs for an int64 loop.
            if not out.flags.c_contiguous and meta is not None and out.dtype == np.int64:
                meta["mode"] = "python-calculate"
            if not out.flags.writeable:
                raise ValueError("The output array is read-only.")

    def _view_inputs_as_ndarray(self, inputs, kwargs):
        # Strip domain types to prevent recursive NumPy dispatch.
        inputs = [x.view(np.ndarray) if isinstance(x, self.field) else x for x in inputs]
        if "out" in kwargs:
            # Composite dispatchers split multiple outputs before invoking scalar kernels.
            out = kwargs["out"][0]
            if isinstance(out, self.field):
                kwargs["out"] = (out.view(np.ndarray),)
        return inputs, kwargs

    def _view_output_as_field(self, output, meta):
        if output is None:
            return None
        if "out" in meta:
            return meta["out"]
        if isinstance(output, np.ndarray):
            return self.field._view(output.astype(meta["dtype"], copy=False))
        return self.field(output, dtype=meta["dtype"])


###############################################################################
# Arithmetic operations
###############################################################################


class Add(UFunc):
    """
    Default addition ufunc dispatcher.
    """

    arity = 2

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_field(ufunc, inputs, meta)
        return self._call_additive(ufunc, method, inputs, kwargs, meta)


class Negative(UFunc):
    """
    Default additive inverse ufunc dispatcher.
    """

    arity = 1

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_unary_method_not_reduction(ufunc, method)
        return self._call_additive(ufunc, method, inputs, kwargs, meta)


class Subtract(UFunc):
    """
    Default subtraction ufunc dispatcher.
    """

    arity = 2

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_field(ufunc, inputs, meta)
        return self._call_additive(ufunc, method, inputs, kwargs, meta)


class Multiply(UFunc):
    """
    Default multiplication ufunc dispatcher.
    """

    arity = 2

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        if len(meta["non_field_operands"]) > 0:
            # Scalar multiplication
            self._verify_operands_in_field_or_int(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        if meta["non_field_operands"]:
            i = meta["non_field_operands"][0]  # Scalar multiplicand
            if meta["dtype"] == np.object_:
                # Need to explicitly cast to np.object_ in NumPy v2.0 or the integer will overflow
                inputs[i] = np.mod(inputs[i], self.field.characteristic, dtype=np.object_)
            else:
                inputs[i] = np.mod(inputs[i], self.field.characteristic)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class Reciprocal(UFunc):
    """
    Default multiplicative inverse ufunc dispatcher.
    """

    arity = 1

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_unary_method_not_reduction(ufunc, method)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class Divide(UFunc):
    """
    Default division ufunc dispatcher.
    """

    arity = 2

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_field(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        if method == "__call__" and "where" not in kwargs:
            # When dividing two arrays, instead multiply by the reciprocal. This is vastly
            # more efficient when the denominator is a scalar or smaller (broadcasted) array.
            inputs[1] = self.field._reciprocal.resolve(meta["mode"])(inputs[1])
            output = getattr(self.field._multiply.resolve(meta["mode"]), method)(*inputs, **kwargs)
        else:
            output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class Divmod(UFunc):
    """
    Default division with remainder ufunc dispatcher.

    NOTE: This does not need its own implementation. Instead, it invokes other ufuncs.
    """

    _MASKED_FALLBACK = False

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_field(ufunc, inputs, meta)
        outputs = kwargs.pop("out", (None, None))
        quotient, remainder = outputs
        where = kwargs.get("where", True)
        shape = self._broadcast_shape(method, inputs, where, outputs)
        if quotient is None:
            quotient = self.field.Zeros(shape, dtype=meta["dtype"])
        kwargs["out"] = (quotient,)
        meta["out"] = quotient
        # Read both operands before clearing the remainder, which may alias either one.
        divide = self.field._divide
        if "where" in kwargs:
            q = divide._call_masked(np.divide, method, inputs, kwargs, meta)
        else:
            q = divide(np.divide, method, inputs, kwargs, meta)
        r = self.field._remainder.zeros(shape, meta["dtype"], remainder, where)
        return q, r


class Remainder(UFunc):
    """
    A field division has remainder zero.
    """

    _MASKED_FALLBACK = False

    def zeros(self, shape, dtype, out, where):
        if out is None:
            return self.field.Zeros(shape, dtype=dtype)
        np.copyto(out.view(np.ndarray), 0, where=where, casting="unsafe")
        return out

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_field(ufunc, inputs, meta)
        if method in ("__call__", "outer"):
            where = kwargs.get("where", True)
            shape = self._broadcast_shape(method, inputs, where, kwargs.get("out", ()))
            return self.zeros(shape, meta["dtype"], meta.get("out"), where)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        # frompyfunc has only an object loop. NumPy 1.21 otherwise looks for the storage dtype.
        if method != "at":
            kwargs["dtype"] = np.object_
        output = getattr(self._zero, method)(*inputs, **kwargs)
        return self._view_output_as_field(output, meta)

    _zero = np.frompyfunc(lambda a, b: 0, 2, 1)


class Power(UFunc):
    """
    Default exponentiation ufunc dispatcher.
    """

    arity = 2

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_binary_method_not_reduction(ufunc, method)
        self._verify_operands_first_field_second_int(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class Square(UFunc):
    """
    Default squaring ufunc dispatcher.

    NOTE: This does not need its own implementation. Instead, it invokes other ufuncs.
    """

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_unary_method_not_reduction(ufunc, method)
        inputs = list(inputs) + [2]
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.field._power.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class Log(UFunc):
    """
    Default logarithm ufunc dispatcher.
    """

    arity = 2
    _INTEGER_OUTPUT = True

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        inputs = list(inputs) + [int(self.field.primitive_element)]
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        # A 0-D input with the object dtype returns a Python int, which has no dtype. NumPy scalars from the
        # JIT-compiled ufuncs are returned unchanged.
        if "out" in meta:
            return meta["out"]
        if isinstance(output, np.ndarray) and output.dtype == np.object_ and meta["dtype"] != np.object_:
            output = output.astype(int)
        return output


class Sqrt(UFunc):
    """
    Default square root ufunc dispatcher.
    """

    _MASKED_FALLBACK = False

    def __init__(self, field, *, implementation):
        super().__init__(field)
        self.implementation = implementation

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        a = inputs[0]
        if "where" in kwargs:
            # Masked non-squares must not trigger an arithmetic error.
            a = self.field._view(np.where(kwargs["where"], a.view(np.ndarray), 0))
        if a.ndim == 0:
            # The implementations use fancy indexing, which 0-D arrays do not support
            roots = self.implementation(self.field, a.reshape(1))[0]
        else:
            roots = self.implementation(self.field, a)
        out = meta.get("out")
        if out is None:
            return roots
        np.copyto(out.view(np.ndarray), roots.view(np.ndarray), where=kwargs.get("where", True), casting="unsafe")
        return out


class Matmul(UFunc):
    """
    Default matrix multiplication ufunc dispatcher.
    """

    _MASKED_FALLBACK = False

    def __init__(self, field):
        super().__init__(field)
        self._product = matmul_jit(field)

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        return self._product(*inputs, **kwargs)
