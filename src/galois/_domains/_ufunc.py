"""
A module that contains a NumPy ufunc dispatcher and an Array mixin class that override NumPy ufuncs. The ufunc
dispatcher classes have snake_case naming because they act like functions.

The ufunc dispatchers (eg `add_ufunc`) and the UFuncMixin will be subclassed in `_lookup.py` to add the lookup
arithmetic and lookup table construction. Then in `_calculate.py` the ufunc dispatchers will be subclassed to add
unique explicit calculation algorithms.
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
    A ufunc dispatcher for Array objects. The dispatcher will invoke a JIT-compiled or pure-Python ufunc depending
    on the size of the Galois field or Galois ring.
    """

    type: Literal["unary", "binary"]

    # Opt in only for scalar kernels with stable, self-contained closures.
    # Numba hashes closure values but cannot track all transitive dependencies.
    _CACHE_ON_DISK = False
    _INTEGER_OUTPUT = False
    _MASKED_FALLBACK = True

    def __init__(self, field: Type[Array], override=None, always_calculate=False):
        super().__init__(field)
        self.override = override  # A NumPy ufunc used instead of a custom one
        self.always_calculate = always_calculate  # Indicates to never use lookup tables for this ufunc

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        """
        Invokes the ufunc, either JIT-compiled or pure-Python, performing necessary verification and conversions.
        """
        raise NotImplementedError

    def _make_calculate(self, python: bool) -> Callable:
        """
        Bind explicit arithmetic dependencies. GF(2) kernels need no bindings.
        """
        return self.calculate

    @property
    def ufunc(self):
        return self.resolve(self.field.ufunc_mode)

    def resolve(self, mode: ExecutionMode) -> Callable:
        if self.override is not None:
            return self.override
        if mode == "jit-lookup" and self.always_calculate:
            mode = "jit-calculate"
        return super().resolve(mode)

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        unary = self.type == "unary"
        if mode == "python-calculate":
            kernel = np.frompyfunc(self._make_calculate(True), 1 if unary else 2, 1)
        else:
            scalar = self._make_lookup() if mode == "jit-lookup" else self._make_calculate(False)
            signature = "int64(int64)" if unary else "int64(int64, int64)"
            cache = mode == "jit-calculate" and self._CACHE_ON_DISK
            kernel = numba.vectorize([signature], nopython=True, cache=cache)(scalar)
        return kernel

    def _calculate(self, python):
        return self.resolve("python-calculate" if python else "jit-calculate")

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
        if self.override is not None and mode == "python-calculate":
            return lambda *args, **kwargs: self.override(*args, **kwargs, dtype=np.object_)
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
        if self.override is None:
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
        if _NUMPY_121 and self.override is None and out.dtype != np.object_:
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
            elif isinstance(out, UFuncMixin):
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
# Basic ufunc dispatchers, but they still need lookup and calculate
# arithmetic implemented
###############################################################################


class add_ufunc(UFunc):
    """
    Default addition ufunc dispatcher.
    """

    type = "binary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_field(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class negative_ufunc(UFunc):
    """
    Default additive inverse ufunc dispatcher.
    """

    type = "unary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_unary_method_not_reduction(ufunc, method)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class subtract_ufunc(UFunc):
    """
    Default subtraction ufunc dispatcher.
    """

    type = "binary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_operands_in_same_field(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class multiply_ufunc(UFunc):
    """
    Default multiplication ufunc dispatcher.
    """

    type = "binary"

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


class reciprocal_ufunc(UFunc):
    """
    Default multiplicative inverse ufunc dispatcher.
    """

    type = "unary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_unary_method_not_reduction(ufunc, method)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class divide_ufunc(UFunc):
    """
    Default division ufunc dispatcher.
    """

    type = "binary"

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


class divmod_ufunc(UFunc):
    """
    Default division with remainder ufunc dispatcher.

    NOTE: This does not need its own implementation. Instead, it invokes other ufuncs.
    """

    _MASKED_FALLBACK = False
    type = "binary"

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


class remainder_ufunc(UFunc):
    """
    A field division has remainder zero.
    """

    _MASKED_FALLBACK = False
    type = "binary"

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


class power_ufunc(UFunc):
    """
    Default exponentiation ufunc dispatcher.
    """

    type = "binary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_binary_method_not_reduction(ufunc, method)
        self._verify_operands_first_field_second_int(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class square_ufunc(UFunc):
    """
    Default squaring ufunc dispatcher.

    NOTE: This does not need its own implementation. Instead, it invokes other ufuncs.
    """

    type = "unary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_unary_method_not_reduction(ufunc, method)
        inputs = list(inputs) + [2]
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.field._power.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_field(output, meta)
        return output


class log_ufunc(UFunc):
    """
    Default logarithm ufunc dispatcher.
    """

    type = "binary"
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


class sqrt_ufunc(UFunc):
    """
    Default square root ufunc dispatcher.
    """

    _MASKED_FALLBACK = False
    type = "unary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        a = inputs[0]
        if "where" in kwargs:
            # Masked non-squares must not trigger an arithmetic error.
            a = self.field._view(np.where(kwargs["where"], a.view(np.ndarray), 0))
        if a.ndim == 0:
            # The implementations use fancy indexing, which 0-D arrays do not support
            roots = self.implementation(a.reshape(1))[0]
        else:
            roots = self.implementation(a)
        out = meta.get("out")
        if out is None:
            return roots
        np.copyto(out.view(np.ndarray), roots.view(np.ndarray), where=kwargs.get("where", True), casting="unsafe")
        return out

    def implementation(self, a: Array) -> Array:
        """
        Computes the square root of an element in a Galois field or Galois ring.
        """
        raise NotImplementedError


class matmul_ufunc(UFunc):
    """
    Default matrix multiplication ufunc dispatcher.
    """

    _MASKED_FALLBACK = False
    type = "binary"

    def __call__(self, ufunc, method, inputs, kwargs, meta):
        self._verify_method_only_call(ufunc, method)
        return matmul_jit(self.field)(*inputs, **kwargs)


###############################################################################
# Array mixin class
###############################################################################


class UFuncMixin(np.ndarray, metaclass=ArrayMeta):
    """
    An Array mixin class that overrides the invocation of NumPy ufuncs on Array objects.
    """

    _UNSUPPORTED_UFUNCS = [
        # Unary
        np.invert,
        np.log2,
        np.log10,
        np.exp,
        np.expm1,
        np.exp2,
        np.sin,
        np.cos,
        np.tan,
        np.sinh,
        np.cosh,
        np.tanh,
        np.arcsin,
        np.arccos,
        np.arctan,
        np.arcsinh,
        np.arccosh,
        np.arctanh,
        np.degrees,
        np.radians,
        np.deg2rad,
        np.rad2deg,
        np.floor,
        np.ceil,
        np.trunc,
        np.rint,
        # Binary
        np.hypot,
        np.arctan2,
        np.logaddexp,
        np.logaddexp2,
        np.fmod,
        np.modf,
        np.fmin,
        np.fmax,
    ]

    _UFUNCS_REQUIRING_VIEW = [
        np.bitwise_and,
        np.bitwise_or,
        np.bitwise_xor,
        np.left_shift,
        np.right_shift,
        np.positive,
    ]

    _OVERRIDDEN_UFUNCS = {
        np.add: "_add",
        np.negative: "_negative",
        np.subtract: "_subtract",
        np.multiply: "_multiply",
        np.reciprocal: "_reciprocal",
        np.floor_divide: "_divide",
        np.true_divide: "_divide",
        np.divmod: "_divmod",
        np.remainder: "_remainder",
        np.power: "_power",
        np.square: "_square",
        np.log: "_log",
        np.sqrt: "_sqrt",
        np.matmul: "_matmul",
    }

    # These need to be set in subclasses. Depending on the type of Galois field, different arithmetic must be used.
    _add: UFunc
    _negative: UFunc
    _subtract: UFunc
    _multiply: UFunc
    _reciprocal: UFunc
    _divide: UFunc
    _power: UFunc
    _log: UFunc
    _sqrt: UFunc

    # Special helper ufunc dispatchers that are used in other ufuncs
    _positive_power: UFunc

    # These ufuncs are implementation independent
    _divmod: UFunc
    _remainder: UFunc
    _square: UFunc
    _matmul: UFunc

    @classmethod
    def _assign_ufuncs(cls):
        cls._divmod = divmod_ufunc(cls)
        cls._remainder = remainder_ufunc(cls)
        cls._square = square_ufunc(cls)
        cls._matmul = matmul_ufunc(cls)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """
        Override the standard NumPy ufunc calls with the new finite field ufuncs.
        """
        field = type(self)

        if ufunc in field._OVERRIDDEN_UFUNCS:
            # The second input to at/reduceat contains indices, not operands.
            operands = range(len(inputs))
            if method in ("at", "reduceat"):
                operands = (0, 2) if len(inputs) == 3 else (0,)
            meta = {
                "operands": operands,
                "non_field_operands": [i for i in operands if not isinstance(inputs[i], field)],
                "dtype": self.dtype,
                "mode": field.ufunc_mode,
            }
            dispatcher = getattr(field, field._OVERRIDDEN_UFUNCS[ufunc])
            if "out" in kwargs:
                dispatcher._validate_outputs(ufunc, kwargs["out"], inputs, meta)
                meta["out"] = kwargs["out"][0]

            # Set all ufuncs with "casting" keyword argument to "unsafe" so we can cast unsigned integers
            # to integers. We know this is safe because we already verified the inputs.
            if method not in ["reduce", "accumulate", "at", "reduceat"]:
                kwargs["casting"] = "unsafe"
                if "where" in kwargs and dispatcher._MASKED_FALLBACK:
                    return dispatcher._call_masked(ufunc, method, inputs, kwargs, meta)

            elif method != "at":
                # Resolve the reduction loop independently of the destination dtype.
                # JIT kernels operate on int64 and frompyfunc offers only an object loop.
                if method == "reduce" and kwargs.get("initial") is not None:
                    kwargs["initial"] = int(field(kwargs["initial"]))
                kwargs["dtype"] = np.object_ if meta["mode"] == "python-calculate" else np.int64

            return dispatcher(ufunc, method, inputs, kwargs, meta)

        if ufunc in field._UNSUPPORTED_UFUNCS:
            raise NotImplementedError(
                f"The NumPy ufunc {ufunc.__name__!r} is not supported on {field.name} arrays. "
                "If you believe this ufunc should be supported, "
                "please submit a GitHub issue at https://github.com/mhostetter/galois/issues."
            )

        # Process with our custom ufuncs
        if ufunc in [np.bitwise_and, np.bitwise_or, np.bitwise_xor] and method not in [
            "reduce",
            "accumulate",
            "at",
            "reduceat",
        ]:
            kwargs["casting"] = "unsafe"

        # Native bit operations can leave the field. Stage writes until the result is validated.
        destination = None
        as_field = ufunc in field._UFUNCS_REQUIRING_VIEW
        if "out" in kwargs:
            if as_field:
                UFunc(field)._validate_outputs(ufunc, kwargs["out"], inputs)
                out = kwargs["out"][0]
                if isinstance(out, field):
                    destination = out
                    kwargs["out"] = (np.asarray(out).copy(),)
                else:
                    as_field = False
            elif any(isinstance(out, UFuncMixin) for out in kwargs["out"]):
                raise TypeError(f"Cannot write {ufunc.__name__!r} into a field array.")
        elif as_field and "where" in kwargs and method in ("__call__", "outer"):
            shape = UFunc._broadcast_shape(method, inputs, kwargs["where"])
            kwargs["out"] = (np.zeros(shape, dtype=self.dtype),)
        if method == "at" and isinstance(inputs[0], field):
            destination = inputs[0]
            inputs = (np.asarray(destination).copy(), *inputs[1:])
        inputs, kwargs = UFunc(field)._view_inputs_as_ndarray(inputs, kwargs)
        output = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)

        if destination is not None:
            destination[...] = inputs[0] if method == "at" else output
            return None if method == "at" else destination
        if as_field and output is not None:
            output = output.view(field) if not np.isscalar(output) else field(output, dtype=self.dtype)

        return output

    def __pow__(self, other):
        # We call power here instead of `super().__pow__(other)` because when doing so `x ** GF(2)` will invoke
        # `np.square(x)` and not throw a TypeError. This way `np.power(x, GF(2))` is called which correctly checks
        # whether the second argument is an integer.
        return np.power(self, other)
