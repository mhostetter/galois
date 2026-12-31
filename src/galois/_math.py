"""
A module containing math and arithmetic routines on integers. Some of these functions are polymorphic and wrapped in
`_polymorphic.py`.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import numpy.typing as npt
from typing_extensions import Literal

from ._helper import export, verify_isinstance, verify_literal

###############################################################################
# Divisibility
###############################################################################


def gcd(a: int, b: int) -> int:
    """
    This function is wrapped and documented in `_polymorphic.gcd()`.
    """
    return math.gcd(a, b)


def egcd(a: int, b: int) -> tuple[int, int, int]:
    """
    This function is wrapped and documented in `_polymorphic.egcd()`.
    """
    r2, r1 = a, b
    s2, s1 = 1, 0
    t2, t1 = 0, 1

    while r1 != 0:
        q = r2 // r1
        r2, r1 = r1, r2 - q * r1
        s2, s1 = s1, s2 - q * s1
        t2, t1 = t1, t2 - q * t1

    # Ensure the GCD is positive
    if r2 < 0:
        r2 *= -1
        s2 *= -1
        t2 *= -1

    return r2, s2, t2


def lcm(*args: int) -> int:
    """
    This function is wrapped and documented in `_polymorphic.lcm()`.
    """
    if 0 in args:
        return 0

    lcm_ = 1
    for arg in args:
        lcm_ = (lcm_ * arg) // gcd(lcm_, arg)

    # Ensure the LCM is positive
    lcm_ = abs(lcm_)

    return lcm_


def prod(*args: int) -> int:
    """
    This function is wrapped and documented in `_polymorphic.prod()`.
    """
    prod_ = 1
    for arg in args:
        prod_ *= arg
    return prod_


###############################################################################
# Integer (floor) arithmetic
###############################################################################


@export
def isqrt(n: int) -> int:
    r"""
    Computes $x = \lfloor\sqrt{n}\rfloor$ such that $x^2 \le n < (x + 1)^2$.

    .. info::

        This function is included for Python versions before 3.8. For Python 3.8 and later, this function
        calls :func:`math.isqrt` from the standard library.

    Arguments:
        n: A non-negative integer.

    Returns:
        The integer square root of $n$.

    See Also:
        iroot, ilog

    Examples:
        .. ipython:: python

            n = 1000
            x = galois.isqrt(n); x
            print(f"{x**2} <= {n} < {(x + 1)**2}")

    Group:
        number-theory-integer
    """
    if sys.version_info.major == 3 and sys.version_info.minor >= 8:
        return math.isqrt(n)

    verify_isinstance(n, int)
    if not n >= 0:
        raise ValueError(f"Argument 'n' must be non-negative, not {n}.")

    if n < 2:
        return n

    # Recursively compute the integer square root
    x = isqrt(n >> 2) << 1

    if (x + 1) ** 2 <= n:
        x += 1

    return x


@export
def iroot(n: int, k: int) -> int:
    r"""
    Computes $x = \lfloor n^{\frac{1}{k}} \rfloor$ such that $x^k \le n < (x + 1)^k$.

    Arguments:
        n: A non-negative integer.
        k: The positive root $k$.

    Returns:
        The integer $k$-th root of $n$.

    See Also:
        isqrt, ilog

    Examples:
        .. ipython :: python

            n = 1000
            x = galois.iroot(n, 5); x
            print(f"{x**5} <= {n} < {(x + 1)**5}")

    Group:
        number-theory-integer
    """
    verify_isinstance(n, int)
    verify_isinstance(k, int)
    if not n >= 0:
        raise ValueError(f"Argument 'n' must be non-negative, not {n}.")
    if not k >= 1:
        raise ValueError(f"Argument 'k' must be at least 1, not {k}.")

    if n == 0:
        return 0
    if k == 1:
        return n

    # https://stackoverflow.com/a/39191163/11694321
    u = n
    x = n + 1
    k1 = k - 1

    while u < x:
        x = u
        u = (k1 * u + n // u**k1) // k

    return x


@export
def ilog(n: int, b: int) -> int:
    r"""
    Computes $x = \lfloor\log_b(n)\rfloor$ such that $b^x \le n < b^{x + 1}$.

    Arguments:
        n: A positive integer.
        b: The logarithm base $b$, must be at least 2.

    Returns:
        The integer logarithm base $b$ of $n$.

    See Also:
        iroot, isqrt

    Examples:
        .. ipython :: python

            n = 1000
            x = galois.ilog(n, 5); x
            print(f"{5**x} <= {n} < {5**(x + 1)}")

    Group:
        number-theory-integer
    """
    verify_isinstance(n, int)
    verify_isinstance(b, int)
    if not n > 0:
        raise ValueError(f"Argument 'n' must be positive, not {n}.")
    if not b >= 2:
        raise ValueError(f"Argument 'b' must be at least 2, not {b}.")

    # https://stackoverflow.com/a/39191163/11694321
    low, b_low, high, b_high = 0, 1, 1, b

    while b_high < n:
        low, b_low, high, b_high = high, b_high, high * 2, b_high**2

    while high - low > 1:
        mid = (low + high) // 2
        b_mid = b_low * b ** (mid - low)
        if n < b_mid:
            high, b_high = mid, b_mid
        elif b_mid < n:
            low, b_low = mid, b_mid
        else:
            return mid

    if b_high == n:
        return high

    return low


###############################################################################
# Integer and base-q vector conversions
###############################################################################


@export
def int_to_vector(
    n: int,
    q: int,
    size: int | None = None,
    order: Literal["desc", "asc"] = "desc",
) -> np.ndarray:
    r"""
    Converts the non-negative integer $n$ into its vector of base-$q$ digits.

    Arguments:
        n: A non-negative integer.
        q: The base $q$, must be at least 2.
        size: The fixed size of the digit vector. Zeros will be added for higher-order digits. This value must be
            at least the number of base-$q$ digits of $n$ or a :exc:`ValueError` will be raised. The default is `None`
            which corresponds to the minimum number of digits. The integer 0 has one digit.
        order: The order of the digits, either descending (default) or ascending. In descending order, the most
            significant digit is first.

    Returns:
        The length-`size` vector $[d_{k-1}, \dots, d_1, d_0]$ of base-$q$ digits, each satisfying $0 \le d_i < q$,
        such that $n = \sum_{i=0}^{k-1} d_i q^i$. The data type is :obj:`numpy.int64`, unless the digits do not fit,
        in which case it is :obj:`numpy.object_`.

    See Also:
        vector_to_int, ilog

    Notes:
        This is the same mapping the library uses between the integer representation of a polynomial over
        $\mathrm{GF}(q)$ and its coefficients, and between an element of $\mathrm{GF}(p^m)$ and its vector
        over $\mathrm{GF}(p)$.

    Examples:
        Convert an integer into its base-3 digits.

        .. ipython :: python

            v = galois.int_to_vector(1234, 3); v
            galois.vector_to_int(v, 3)

        Return the digits in ascending order with size 10.

        .. ipython :: python

            galois.int_to_vector(1234, 3, size=10, order="asc")

        The digits match the coefficients of the polynomial over $\mathrm{GF}(3)$ with the same integer
        representation.

        .. ipython :: python

            GF = galois.GF(3)
            galois.Poly(1234, field=GF).coeffs

    Group:
        number-theory-integer
    """
    verify_isinstance(n, int)
    verify_isinstance(q, int)
    verify_isinstance(size, int, optional=True)
    verify_literal(order, ["desc", "asc"])
    if not n >= 0:
        raise ValueError(f"Argument 'n' must be non-negative, not {n}.")
    if not q >= 2:
        raise ValueError(f"Argument 'q' must be at least 2, not {q}.")

    digits = []  # Digits in ascending order
    while n > 0:
        n, d = divmod(n, q)
        digits.append(d)
    if not digits:
        digits = [0]

    if size is not None:
        if not size >= len(digits):
            raise ValueError(f"Argument 'size' must be at least the number of digits {len(digits)}, not {size}.")
        digits += [0] * (size - len(digits))

    if order == "desc":
        digits = digits[::-1]

    dtype = np.int64 if q - 1 <= np.iinfo(np.int64).max else np.object_
    return np.array(digits, dtype=dtype)


@export
def vector_to_int(
    v: npt.ArrayLike,
    q: int,
    order: Literal["desc", "asc"] = "desc",
) -> int:
    r"""
    Converts the vector of base-$q$ digits into its integer.

    Arguments:
        v: A 1-D vector of base-$q$ digits, each satisfying $0 \le d_i < q$. Leading zeros are allowed.
        q: The base $q$, must be at least 2.
        order: The order of the digits, either descending (default) or ascending. In descending order, the most
            significant digit is first.

    Returns:
        The integer $n = \sum_{i=0}^{k-1} d_i q^i$.

    See Also:
        int_to_vector

    Examples:
        Convert a vector of base-3 digits into its integer.

        .. ipython :: python

            n = galois.vector_to_int([1, 2, 0, 0, 2, 0, 1], 3); n
            galois.int_to_vector(n, 3)

        Convert a vector with the least significant digit first.

        .. ipython :: python

            galois.vector_to_int([1, 0, 2, 0, 0, 2, 1], 3, order="asc")

        The integer matches the integer representation of the polynomial over $\mathrm{GF}(3)$ with the same
        coefficients.

        .. ipython :: python

            GF = galois.GF(3)
            int(galois.Poly([1, 2, 0, 0, 2, 0, 1], field=GF))

    Group:
        number-theory-integer
    """
    verify_isinstance(q, int)
    verify_literal(order, ["desc", "asc"])
    if not q >= 2:
        raise ValueError(f"Argument 'q' must be at least 2, not {q}.")

    array = np.asarray(v)
    if not array.ndim == 1:
        raise ValueError(f"Argument 'v' must be 1-D, not {array.ndim}-D.")
    if not array.size > 0:
        raise ValueError("Argument 'v' must have at least one digit.")
    if array.dtype != np.object_ and not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"Argument 'v' must contain integers, not {array.dtype}.")

    digits = array.tolist()
    if order == "asc":
        digits = digits[::-1]

    n = 0
    for d in digits:  # Horner's method, from the most significant digit
        if not isinstance(d, (int, np.integer)) or isinstance(d, bool):
            raise TypeError(f"Argument 'v' must contain integers, not {type(d)}.")
        if not 0 <= d < q:
            raise ValueError(f"Argument 'v' must have digits in [0, {q}), not {d}.")
        n = n * q + int(d)

    return n
