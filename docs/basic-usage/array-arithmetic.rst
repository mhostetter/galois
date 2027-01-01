Array Arithmetic
================

After creating a :class:`~galois.FieldArray` subclass and one or two arrays, nearly any arithmetic operation can be
performed using normal NumPy ufuncs or Python operators.

In the sections below, the finite field $\mathrm{GF}(3^5)$ and arrays $x$ and $y$ are used.

.. ipython:: python

    GF = galois.GF(3**5)
    x = GF([184, 25, 157, 31]); x
    y = GF([179, 9, 139, 27]); y

Standard arithmetic
-------------------

`NumPy ufuncs <https://numpy.org/devdocs/reference/ufuncs.html>`_ are universal functions that operate on scalars.
Unary ufuncs operate on a single scalar and binary ufuncs operate on two scalars. NumPy extends the scalar operation
of ufuncs to operate on arrays in various ways. This extensibility enables
`NumPy broadcasting <https://numpy.org/doc/stable/user/basics.broadcasting.html>`_.

Expand any section for more details.

.. example:: Addition: `x + y == np.add(x, y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        y
        x + y
        np.add(x, y)

.. example:: Additive inverse: `-x == np.negative(x)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        -x
        np.negative(x)

    Any array added to its additive inverse results in zero.

    .. ipython-with-reprs:: int,poly,power

        x
        x + np.negative(x)

.. example:: Subtraction: `x - y == np.subtract(x, y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        y
        x - y
        np.subtract(x, y)

.. example:: Multiplication: `x * y == np.multiply(x, y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        y
        x * y
        np.multiply(x, y)

.. example:: Scalar multiplication: `x * 4 == np.multiply(x, 4)`
    :collapsible:

    Scalar multiplication is essentially *repeated addition*. It is the "multiplication" of finite field elements
    and integers. The integer value indicates how many additions of the field element to sum.

    .. ipython-with-reprs:: int,poly,power

        x
        x * 4
        np.multiply(x, 4)
        x + x + x + x

    In finite fields $\mathrm{GF}(p^m)$, the characteristic $p$ is the smallest value when multiplied by
    any non-zero field element that results in 0.

    .. ipython-with-reprs:: int,poly,power

        p = GF.characteristic; p
        x * p

.. example:: Multiplicative inverse: `y ** -1 == np.reciprocal(y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        y
        y ** -1
        GF(1) / y
        np.reciprocal(y)

    Any array multiplied by its multiplicative inverse results in one.

    .. ipython-with-reprs:: int,poly,power

        y * np.reciprocal(y)

.. example:: Division: `x / y == x // y == np.divide(x, y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        y
        x / y
        x // y
        np.divide(x, y)

.. example:: Remainder: `x % y == np.remainder(x, y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        y
        x % y
        np.remainder(x, y)

.. example:: Divmod: `divmod(x, y) == np.divmod(x, y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        y
        x // y, x % y
        divmod(x, y)
        np.divmod(x, y)

    .. ipython-with-reprs:: int,poly,power

        q, r = divmod(x, y)
        q*y + r == x

.. example:: Exponentiation: `x ** 3 == np.power(x, 3)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        x ** 3
        np.power(x, 3)
        x * x * x

.. example:: Square root: `np.sqrt(x)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        x.is_square()
        z = np.sqrt(x); z
        z ** 2 == x

    See also :meth:`~galois.FieldArray.is_square`, :attr:`~galois.FieldArray.squares`, and
    :attr:`~galois.FieldArray.non_squares`.

.. example:: Logarithm: `np.log(x)` or `x.log()`
    :collapsible:

    Compute the logarithm base $\alpha$, the primitive element of the field.

    .. ipython-with-reprs:: int,poly,power

        y
        z = np.log(y); z
        alpha = GF.primitive_element; alpha
        alpha ** z == y

    Compute the logarithm base $\beta$, a different primitive element of the field. See :meth:`~galois.FieldArray.log`
    for more details.

    .. ipython-with-reprs:: int,poly,power

        y
        beta = GF.primitive_elements[-1]; beta
        z = y.log(beta); z
        beta ** z == y

Ufunc keyword arguments
-----------------------

The following options apply to the arithmetic ufuncs overridden by :mod:`galois`. Each operation supports
only the methods that make sense for its operands. For example, you can reduce with `np.add` but not with
`np.square`. Other NumPy operations, such as comparisons, retain their own keyword rules.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Method
      - Supported options
    * - Elementwise call and `outer`
      - `out`, `where`, `dtype=None`, and the call options below
    * - `reduce`
      - `axis`, `out`, `keepdims`, `initial`, `where`, `dtype=None`
    * - `accumulate` and `reduceat`
      - `axis`, `out`, `dtype=None`
    * - `at`
      - Positional arguments only. Updates the input in place and returns `None`.
    * - `np.matmul`
      - `out`, a valid field storage `dtype` or `None`, and the call options below.
        Only the standard trailing matrix axes are supported. There is no `where` mask.

**Call options.** Calls and `outer` accept `order="K"`, `subok=True`, and `signature=None` (alias `sig`).
NumPy may reject combinations such as `signature` and `dtype` before dispatch. Explicit `casting="same_kind"`
checks field inputs and outputs against the result storage type. Omitting `casting` permits field-compatible
storage conversions in elementwise arithmetic. Matrix products default to same-kind output conversion.
Even with `casting="unsafe"`, the destination must be able to hold the full result range.

**Storage.** Choose a storage dtype when creating a field array or supplying an output buffer. Elementwise
arithmetic and reductions reject explicit non-`None` dtypes, including `np.int64`. The internal loop may
use 64-bit integers or Python objects depending on the compilation mode. That choice does not change the
field or select the result storage type.

**Outputs and masks.** Use a writable array from the same field or a compatible NumPy integer or object
array. The operation returns the supplied buffer. `np.log` returns integers and requires an ordinary array.
For `np.divmod`, pass a pair such as `out=(quotient, None)` to allocate just the remainder.
A broadcastable boolean `where` mask skips arithmetic at false positions. Elementwise calls and `outer`
leave those positions unchanged in a supplied buffer and fill them with zero in a new one.

.. ipython:: python

    out = GF.Ones(4)
    np.divide(x, GF([1, 0, 1, 0]), where=[True, False, True, False], out=out)
    np.add.reduce(x, where=[True, False, True, False], initial=0)

For masked reductions, supply an `initial` field element when the loop has no identity. `np.add` and
`np.multiply` can reduce several axes at once. Some other loops can reduce only one axis at a time.
Unsupported requests such as `order="F"`, `subok=False`, `casting="safe"`, explicit loop signatures, and
`extobj` raise an exception before any output is written.

Ufunc methods
-------------

:class:`~galois.FieldArray` instances support `NumPy ufunc methods
<https://numpy.org/devdocs/reference/ufuncs.html#methods>`_. Ufunc methods allow a user to apply a NumPy ufunc in a
unique way across the target array.

Expand any section for more details.

.. example:: `reduce()`
    :collapsible:

    The :meth:`~numpy.ufunc.reduce` method reduces the input array's dimension by one, applying the ufunc across one
    axis.

    .. ipython-with-reprs:: int,poly,power

        x
        np.add.reduce(x)
        x[0] + x[1] + x[2] + x[3]

    .. ipython-with-reprs:: int,poly,power

        np.multiply.reduce(x)
        x[0] * x[1] * x[2] * x[3]

.. example:: `accumulate()`
    :collapsible:

    The :meth:`~numpy.ufunc.accumulate` method accumulates the result of the ufunc across a specified axis.

    .. ipython-with-reprs:: int,poly,power

        x
        np.add.accumulate(x)
        GF([x[0], x[0] + x[1], x[0] + x[1] + x[2], x[0] + x[1] + x[2] + x[3]])

    .. ipython-with-reprs:: int,poly,power

        np.multiply.accumulate(x)
        GF([x[0], x[0] * x[1], x[0] * x[1] * x[2], x[0] * x[1] * x[2] * x[3]])

.. example:: `reduceat()`
    :collapsible:

    The :meth:`~numpy.ufunc.reduceat` method reduces the input array's dimension by one, applying the ufunc across one
    axis in-between certain indices.

    .. ipython-with-reprs:: int,poly,power

        x
        np.add.reduceat(x, [0, 3])
        GF([x[0] + x[1] + x[2], x[3]])

    .. ipython-with-reprs:: int,poly,power

        np.multiply.reduceat(x, [0, 3])
        GF([x[0] * x[1] * x[2], x[3]])

.. example:: `outer()`
    :collapsible:

    The :meth:`~numpy.ufunc.outer` method applies the ufunc to each pair of inputs.

    .. ipython-with-reprs:: int,poly,power

        x
        y
        np.add.outer(x, y)

    .. ipython-with-reprs:: int,poly,power

        np.multiply.outer(x, y)

.. example:: `at()`
    :collapsible:

    The :meth:`~numpy.ufunc.at` method performs the ufunc in-place at the specified indices.

    .. ipython-with-reprs:: int,poly,power

        x
        z = x.copy()
        # Negate indices 0 and 1 in-place
        np.negative.at(x, [0, 1]); x
        z[0:1] *= -1; z

.. _advanced-arithmetic:

Advanced arithmetic
-------------------

.. example:: Convolution: `np.convolve(x, y)`
    :collapsible:

    .. ipython-with-reprs:: int,poly,power

        x
        y
        np.convolve(x, y)

.. example:: FFT: `np.fft.fft(x)`
    :collapsible:

    The Discrete Fourier Transform (DFT) of size $n$ over the finite field $\mathrm{GF}(p^m)$ exists when
    there exists a primitive $n$-th root of unity. This occurs when $n \mid p^m - 1$.

    .. ipython-with-reprs:: int,poly,power

        GF = galois.GF(7**5)
        n = 6
        # n divides p^m - 1
        (GF.order - 1) % n
        x = GF.Random(n, seed=1); x
        X = np.fft.fft(x); X
        np.fft.ifft(X)

    See also :func:`~galois.ntt` and :meth:`~galois.FieldArray.primitive_root_of_unity`.

.. example:: Inverse FFT: `np.fft.ifft(X)`
    :collapsible:

    The inverse Discrete Fourier Transform (DFT) of size $n$ over the finite field $\mathrm{GF}(p^m)$
    exists when there exists a primitive $n$-th root of unity. This occurs when $n \mid p^m - 1$.

    .. ipython-with-reprs:: int,poly,power

        GF = galois.GF(7**5)
        n = 6
        # n divides p^m - 1
        (GF.order - 1) % n
        x = GF.Random(n, seed=1); x
        X = np.fft.fft(x); X
        np.fft.ifft(X)

    See also :func:`~galois.ntt` and :meth:`~galois.FieldArray.primitive_root_of_unity`.

Linear algebra
--------------

Linear algebra on :class:`~galois.FieldArray` arrays/matrices is supported through both native NumPy linear algebra
functions in :mod:`numpy.linalg` and additional `linear algebra methods
<https://mhostetter.github.io/galois/latest/api/galois.FieldArray/#linear-algebra>`_ not included in NumPy.

Expand any section for more details.

.. example:: Dot product: `np.dot(a, b)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        a = GF([29, 0, 2, 21]); a
        b = GF([23, 5, 15, 12]); b
        np.dot(a, b)

.. example:: Vector dot product: `np.vdot(a, b)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        a = GF([29, 0, 2, 21]); a
        b = GF([23, 5, 15, 12]); b
        np.vdot(a, b)

.. example:: Inner product: `np.inner(a, b)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        a = GF([29, 0, 2, 21]); a
        b = GF([23, 5, 15, 12]); b
        np.inner(a, b)

.. example:: Outer product: `np.outer(a, b)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        a = GF([29, 0, 2, 21]); a
        b = GF([23, 5, 15, 12]); b
        np.outer(a, b)

.. example:: Kronecker product: `np.kron(A, B)`
    :collapsible:

    The Kronecker product forms a block matrix by multiplying each element of `A` by the entire matrix `B`.

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[1, 2], [3, 4]]); A
        B = GF([[0, 5], [6, 7]]); B
        np.kron(A, B)

.. example:: Matrix multiplication: `A @ B == np.matmul(A, B)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[17, 25, 18, 8], [7, 9, 21, 15], [6, 16, 6, 30]]); A
        B = GF([[8, 18], [22, 0], [7, 8], [20, 24]]); B
        A @ B
        np.matmul(A, B)

.. example:: Matrix exponentiation: `np.linalg.matrix_power(A, 3)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[14, 1, 5], [3, 23, 6], [24, 27, 4]]); A
        np.linalg.matrix_power(A, 3)
        A @ A @ A

.. example:: Matrix determinant: `np.linalg.det(A)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[23, 11, 3, 3], [13, 6, 16, 4], [12, 10, 5, 3], [17, 23, 15, 28]]); A
        np.linalg.det(A)

.. example:: Matrix rank: `np.linalg.matrix_rank(A)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[23, 11, 3, 3], [13, 6, 16, 4], [12, 10, 5, 3], [17, 23, 15, 28]]); A
        np.linalg.matrix_rank(A)
        A.row_reduce()

.. example:: Matrix trace: `np.trace(A)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[23, 11, 3, 3], [13, 6, 16, 4], [12, 10, 5, 3], [17, 23, 15, 28]]); A
        np.trace(A)
        A[0,0] + A[1,1] + A[2,2] + A[3,3]

.. example:: Solve a system of equations: `np.linalg.solve(A, b)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[14, 21, 14, 28], [24, 22, 23, 23], [16, 30, 26, 18], [4, 23, 18, 3]]); A
        b = GF([15, 11, 6, 29]); b
        x = np.linalg.solve(A, b)
        assert np.array_equal(A @ x, b)

.. example:: Solve a stack of systems with a shared right-hand side
    :collapsible:

    The last two axes hold each matrix. Leading axes broadcast across systems.
    Give the column matrix a leading axis of length one to share it on both NumPy 1.x and 2.x.
    NumPy 2.x also accepts a single one-dimensional vector for the whole stack.

    .. ipython:: python

        GF = galois.GF(7)
        A = GF([[[1, 2], [0, 1]], [[0, 1], [1, 2]]])
        B = GF([[[1], [3]]])
        X = np.linalg.solve(A, B); X
        assert np.all(A @ X == B)
        np.linalg.det(A)
        np.linalg.matrix_rank(A)

.. example:: Matrix inverse: `np.linalg.inv(A)`
    :collapsible:

    .. ipython:: python

        GF = galois.GF(31)
        A = GF([[14, 21, 14, 28], [24, 22, 23, 23], [16, 30, 26, 18], [4, 23, 18, 3]]); A
        A_inv = np.linalg.inv(A); A_inv
        A @ A_inv
