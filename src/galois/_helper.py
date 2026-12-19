"""
A module containing various helper functions for the library.
"""

from __future__ import annotations

import builtins
import inspect
import linecache
import sys
import textwrap
from typing import TYPE_CHECKING, Any, Callable, Type, overload

import numpy as np
import numpy.typing as npt
from typing_extensions import Literal

if TYPE_CHECKING:
    from ._domains._array import Array
    from ._polys._poly import Poly
    from .typing import PolyLike

SPHINX_BUILD = hasattr(builtins, "__sphinx_build__")


def _argument_names() -> tuple[str, ...]:
    """
    Finds the source code argument names from the function that called a verification function.
    """
    frame = inspect.currentframe()
    caller = inspect.getouterframes(frame)[2]  # function() -> verify() -> _argument_names()
    lines = linecache.getlines(caller.filename)
    if not lines or not 1 <= caller.lineno <= len(lines):
        return ("argument",)

    start_idx = caller.lineno - 1
    if "(" not in lines[start_idx]:
        balance = lines[start_idx].count("(") - lines[start_idx].count(")")
        while start_idx > 0 and balance < 0:
            start_idx -= 1
            balance += lines[start_idx].count("(") - lines[start_idx].count(")")

    snippet = ""
    depth = 0
    started = False
    for line in lines[start_idx:]:
        for ch in line:
            if ch == "(":
                depth += 1
                started = True
            elif ch == ")" and started:
                depth -= 1
        snippet += line
        if started and depth <= 0:
            break

    open_idx = snippet.find("(")
    close_idx = snippet.rfind(")")
    if open_idx == -1 or close_idx <= open_idx:
        return ("argument",)

    inner = snippet[open_idx + 1 : close_idx]
    args: list[str] = []
    current: list[str] = []
    paren_depth = 0
    for ch in inner:
        if ch in "([{":
            paren_depth += 1
        elif ch in ")]}":
            paren_depth -= 1
        elif ch == "," and paren_depth == 0:
            arg = "".join(current).strip()
            if arg:
                args.append(arg)
            current = []
            continue
        current.append(ch)
    last_arg = "".join(current).strip()
    if last_arg:
        args.append(last_arg)

    return tuple(args) if args else ("argument",)


def verify_isinstance(argument, types, optional=False):
    """
    Verifies that the argument is an instance of the type(s).
    """
    if optional and argument is None:
        return

    if not isinstance(argument, types):
        frame = inspect.currentframe()
        frame = inspect.getouterframes(frame)[1]
        string = inspect.getframeinfo(frame[0]).code_context[0].strip()
        args = string[string.find("(") + 1 : -1].split(",")
        argument_name = args[0]
        raise TypeError(f"Argument {argument_name!r} must be an instance of {types}, not {type(argument)}.")


def verify_issubclass(argument, types, optional=False):
    """
    Verifies that the argument is a subclass of the type(s).
    """
    if optional and argument is None:
        return

    # Need this try/except because issubclass(instance, (classes,)) will itself raise a TypeError.
    # Instead, we'd like to raise our own TypeError.
    try:
        valid = issubclass(argument, types)
    except TypeError:
        valid = False

    if not valid:
        frame = inspect.currentframe()
        frame = inspect.getouterframes(frame)[1]
        string = inspect.getframeinfo(frame[0]).code_context[0].strip()
        args = string[string.find("(") + 1 : -1].split(",")
        argument_name = args[0]
        raise TypeError(f"Argument {argument_name!r} must be a subclass of {types}, not {type(type(argument))}.")


def verify_literal(argument, literals):
    if not argument in literals:
        frame = inspect.currentframe()
        frame = inspect.getouterframes(frame)[1]
        string = inspect.getframeinfo(frame[0]).code_context[0].strip()
        args = string[string.find("(") + 1 : -1].split(",")
        argument_name = args[0]
        raise ValueError(f"Argument {argument_name!r} must be one of {literals}, not {argument!r}.")


def verify_arraylike(
    x: npt.ArrayLike | None,
    dtype: npt.DTypeLike | None = None,
    # Data types
    optional: bool = False,
    int: bool = False,
    float: bool = False,
    complex: bool = False,
    # Value constraints
    real: bool = False,
    imaginary: bool = False,
    negative: bool = False,
    non_negative: bool = False,
    positive: bool = False,
    inclusive_min: float | None = None,
    inclusive_max: float | None = None,
    exclusive_min: float | None = None,
    exclusive_max: float | None = None,
    # Dimension and size constraints
    atleast_1d: bool = False,
    atleast_2d: bool = False,
    atleast_3d: bool = False,
    ndim: int | None = None,
    size: int | None = None,
    sizes: tuple | list | None = None,
    size_multiple: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> npt.NDArray:
    """
    Converts the argument to a NumPy array and verifies the conditions.
    """
    if optional and x is None:
        return x

    x = np.asarray(x, dtype=dtype)

    if int:
        if not np.issubdtype(x.dtype, np.integer):
            raise TypeError(f"Argument {_argument_names()[0]!r} must be an int, not {x.dtype}.")
    if float:
        if not (np.issubdtype(x.dtype, np.integer) or np.issubdtype(x.dtype, np.floating)):
            raise TypeError(f"Argument {_argument_names()[0]!r} must be an int or float, not {x.dtype}.")
    if complex:
        if not (
            np.issubdtype(x.dtype, np.integer)
            or np.issubdtype(x.dtype, np.floating)
            or np.issubdtype(x.dtype, np.complexfloating)
        ):
            raise TypeError(f"Argument {_argument_names()[0]!r} must be an int or float or complex, not {x.dtype}.")

    if real:
        if not np.isrealobj(x):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be real, not complex.")
    if imaginary:
        if not np.iscomplexobj(x):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be complex, not real.")
    if negative:
        if np.any(x >= 0):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be negative, not {x}.")
    if non_negative:
        if np.any(x < 0):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be non-negative, not {x}.")
    if positive:
        if np.any(x <= 0):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be positive, not {x}.")

    if inclusive_min is not None:
        if np.any(x < inclusive_min):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be at least {inclusive_min}, not {x}.")
    if inclusive_max is not None:
        if np.any(x > inclusive_max):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be at most {inclusive_max}, not {x}.")
    if exclusive_min is not None:
        if np.any(x <= exclusive_min):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be greater than {exclusive_min}, not {x}.")
    if exclusive_max is not None:
        if np.any(x >= exclusive_max):
            raise ValueError(f"Argument {_argument_names()[0]!r} must be less than {exclusive_max}, not {x}.")

    if atleast_1d:
        x = np.atleast_1d(x)
    if atleast_2d:
        x = np.atleast_2d(x)
    if atleast_3d:
        x = np.atleast_3d(x)
    if ndim is not None:
        if not x.ndim == ndim:
            raise ValueError(f"Argument {_argument_names()[0]!r} must have {ndim} dimensions, not {x.ndim}.")
    if size is not None:
        if not x.size == size:
            raise ValueError(f"Argument {_argument_names()[0]!r} must have {size} elements, not {x.size}.")
    if sizes is not None:
        if not x.size in sizes:
            raise ValueError(f"Argument {_argument_names()[0]!r} must have on of {sizes} elements, not {x.size}.")
    if size_multiple is not None:
        if not x.size % size_multiple == 0:
            raise ValueError(
                f"Argument {_argument_names()[0]!r} must have a size that is a multiple of {size_multiple}, not {x.size}."
            )
    if shape is not None:
        if not x.shape == shape:
            raise ValueError(f"Argument {_argument_names()[0]!r} must have shape {shape}, not {x.shape}.")

    return x


@overload
def verify_polylike(
    x: PolyLike,
    optional: Literal[False] = False,
    *,
    field: Type[Array] | None = None,
    degree: int | None = None,
    min_degree: int | None = None,
    max_degree: int | None = None,
    is_irreducible: bool | None = None,
    is_monic: bool | None = None,
    is_primitive: bool | None = None,
    is_conway: bool | None = None,
    is_conway_consistent: bool | None = None,
    is_square_free: bool | None = None,
) -> Poly: ...


@overload
def verify_polylike(
    x: PolyLike | None,
    optional: Literal[True],
    *,
    field: Type[Array] | None = None,
    degree: int | None = None,
    min_degree: int | None = None,
    max_degree: int | None = None,
    is_irreducible: bool | None = None,
    is_monic: bool | None = None,
    is_primitive: bool | None = None,
    is_conway: bool | None = None,
    is_conway_consistent: bool | None = None,
    is_square_free: bool | None = None,
) -> Poly | None: ...


def verify_polylike(
    x: PolyLike | None,
    optional: bool = False,
    *,
    field: Type[Array] | None = None,
    degree: int | None = None,
    min_degree: int | None = None,
    max_degree: int | None = None,
    is_irreducible: bool | None = None,
    is_monic: bool | None = None,
    is_primitive: bool | None = None,
    is_conway: bool | None = None,
    is_conway_consistent: bool | None = None,
    is_square_free: bool | None = None,
) -> Poly | None:
    """
    Converts a poly-like object to a `Poly` and verifies the specified constraints.
    """
    if optional and x is None:
        return None

    from ._polys._poly import Poly  # noqa: PLC0415

    if isinstance(x, Poly):
        if field is not None and x.field is not field:
            raise ValueError(
                f"Argument {_argument_names()[0]!r} must be a polynomial over {field.name}, not {x.field.name}."
            )
    else:
        x = Poly(x, field=field)
    if degree is not None and not x.degree == degree:
        raise ValueError(f"Argument {_argument_names()[0]!r} must have degree {degree}, not {x.degree}.")
    if min_degree is not None and not x.degree >= min_degree:
        raise ValueError(f"Argument {_argument_names()[0]!r} must have degree at least {min_degree}, not {x.degree}.")
    if max_degree is not None and not x.degree <= max_degree:
        raise ValueError(f"Argument {_argument_names()[0]!r} must have degree at most {max_degree}, not {x.degree}.")

    checks = (
        (is_monic, lambda p: p.is_monic, "monic", "not monic"),
        (is_square_free, lambda p: p.is_square_free(), "square-free", "not square-free"),
        (is_irreducible, lambda p: p.is_irreducible(), "irreducible", "reducible"),
        (is_primitive, lambda p: p.is_primitive(), "primitive", "not primitive"),
        (is_conway, lambda p: p.is_conway(), "a Conway polynomial", "not a Conway polynomial"),
        (is_conway_consistent, lambda p: p.is_conway_consistent(), "Conway consistent", "not Conway consistent"),
    )
    for expected, predicate, pos_desc, neg_desc in checks:
        if expected is not None and predicate(x) is not expected:
            desc = pos_desc if expected else neg_desc
            raise ValueError(f"Argument {_argument_names()[0]!r} must be {desc}, not {x}.")

    return x


def export(obj):
    """
    Marks an object for exporting into the public API.

    This decorator appends the object's name to the private module's __all__ list. The private module should
    then be imported in galois/__init__.py using from ._private_module import *. It also modifies the object's
    __module__ to "galois".
    """
    # Determine the private module that defined the object
    module = sys.modules[obj.__module__]

    if not SPHINX_BUILD:
        # Set the object's module to the package name. This way the REPL will display the object
        # as galois.obj and not galois._private_module.obj
        obj.__module__ = "galois"

    # Append this object to the private module's "all" list
    public_members = getattr(module, "__all__", [])
    public_members.append(obj.__name__)
    module.__all__ = public_members

    return obj


def method_of(class_):
    """
    Monkey-patches the decorated function into the class as a method. The class should already have a stub method
    that raises `NotImplementedError`. The docstring of the stub method is replaced with the docstring of the
    decorated function.

    This is used to separate code into multiple files while still keeping the methods in the same class.
    """

    def decorator(func):
        setattr(class_, func.__name__, func)
        getattr(class_, func.__name__).__doc__ = func.__doc__

        return func

    return decorator


def extend_docstring(method: Any, replace: dict[str, str] | None = None, extra: str = "") -> Callable:
    """
    Decorator to extend the docstring of `method` with `extra`.

    - Reads the parent docstring (cleaned/dedented).
    - Applies string replacements.
    - Appends a dedented version of `extra`.
    """
    replace = {} if replace is None else replace

    # Get a nicely-cleaned parent docstring (works fine for functions *and* properties)
    parent_doc = inspect.getdoc(method) or ""
    for from_str, to_str in replace.items():
        parent_doc = parent_doc.replace(from_str, to_str)

    # Clean up the extra text so section headers are at column 0
    extra_doc = textwrap.dedent(extra).strip("\n")

    if parent_doc and extra_doc:
        combined = parent_doc.rstrip() + "\n\n" + extra_doc + "\n"
    elif extra_doc:
        combined = extra_doc + "\n"
    else:
        combined = parent_doc

    def decorator(obj: Any) -> Any:
        obj.__doc__ = combined
        return obj

    return decorator
