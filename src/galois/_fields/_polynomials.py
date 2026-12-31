"""
Characteristic and minimal polynomial algorithms for finite-field elements and matrices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._polys import Poly

if TYPE_CHECKING:
    from ._array import FieldArray


def _poly_det(A: np.ndarray) -> Poly:
    """
    Computes the determinant of a matrix of `Poly` objects.
    """
    if A.shape == (1, 1):
        return A[0, 0]

    field = A.flatten()[0].field

    if A.shape == (2, 2):
        return A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]

    n = A.shape[0]  # Size of the n x n matrix
    det = Poly(0, field=field)
    for i in range(n):
        idxs = np.delete(np.arange(n), i)
        cofactor = _poly_det(A[1:, idxs])
        if i % 2 == 0:
            det += A[0, i] * cofactor
        else:
            det -= A[0, i] * cofactor

    return det


def characteristic_poly_element(a: FieldArray) -> Poly:
    """
    Computes the characteristic polynomial of the finite field element `a` over its prime subfield.
    """
    field = type(a)

    if field.is_prime_field:
        # Prime field GF(p): characteristic polynomial is just x - a
        x = Poly([1, 0], field=field)
        return x - a
    else:
        # Extension field GF(p^m)
        m = field.degree
        # Standard minimal polynomial over GF(p)
        m_a = minimal_poly_element(a)
        deg = m_a.degree

        # In GF(p^m), the characteristic polynomial of the multiplication map T_a
        # is m_a(x) raised to the power m / deg(m_a).
        multiplicity = m // deg

        return m_a if multiplicity == 1 else m_a**multiplicity


def characteristic_poly_matrix(A: FieldArray) -> Poly:
    """
    Computes the characteristic polynomial of the Galois field matrix `A`.
    """
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(
            f"The 2-D array must be square to compute its characteristic polynomial, not have shape {A.shape}."
        )

    field = type(A)
    n = A.shape[0]

    # Form P = x I - A as a matrix of Poly objects over GF(p^m)
    P = np.empty((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            if i == j:
                P[i, j] = Poly([1, -A[i, j]], field=field)
            else:
                P[i, j] = Poly([-A[i, j]], field=field)

    return _poly_det(P)


def minimal_poly_element(a: FieldArray) -> Poly:
    r"""
    Compute the standard minimal polynomial of the finite field element `a` over its prime subfield $\mathrm{GF}(p)$.
    """
    field = type(a)

    if field.is_prime_field:
        return Poly([1, 0], field=field) - a
    elif field.characteristic == 2 and field.ufunc_mode == "python-calculate":
        return _minimal_poly_binary(a)
    else:
        # Extension field GF(p^m)
        p = field.characteristic
        m = field.degree

        # Frobenius conjugates: {a, a^p, a^{p^2}, ..., a^{p^{m-1}}}
        exponents = p ** np.arange(0, m, dtype=field.dtypes[-1])
        conjugates = a**exponents

        # Remove duplicates (subfield elements have smaller orbits)
        conjugates = np.unique(conjugates)

        # Form the product ∏ (x - conjugate) in GF(p^m)[x]
        poly_ext = Poly.Roots(conjugates, field=field)

        # Minimal polynomial must live in GF(p)[x], so reinterpret coefficients in GF(p)
        poly = Poly(poly_ext.coeffs, field=field.prime_subfield)

        return poly


def _minimal_poly_binary(a: FieldArray) -> Poly:
    """
    Find the first linear dependence among 1, a, a^2, ... over GF(2).
    """
    # Each bit is a polynomial-basis coordinate. Eliminate with XOR, keeping the
    # polynomial that evaluates to each pivot alongside its field value.
    pivots = {}
    power = 1
    element = int(a)
    multiply = type(a)._multiply.kernel.call_only(type(a).ufunc_mode)
    for degree in range(type(a).degree + 1):
        value = power
        polynomial = 1 << degree
        while value:
            pivot = value.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = (value, polynomial)
                break
            row, relation = pivots[pivot]
            value ^= row
            polynomial ^= relation
        else:
            return Poly(polynomial, field=type(a).prime_subfield)
        power = multiply(power, element)

    raise AssertionError("The powers must be linearly dependent.")


def minimal_poly_matrix(A: FieldArray) -> Poly:
    r"""
    Computes the standard minimal polynomial of the finite field matrix `A`.
    """
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"The 2-D array must be square to compute its minimal polynomial, not have shape {A.shape}.")

    field = type(A)

    # Characteristic polynomial over GF(p^m)[x]
    cA = characteristic_poly_matrix(A)

    # Every irreducible factor of the characteristic polynomial must occur at least once.
    if cA.degree == 1 or cA.is_square_free():
        return cA

    # Factor characteristic polynomial into irreducible factors over GF(p^m)
    factors, multiplicities = cA.factors()

    # Start with the monic polynomial 1
    mA = Poly(1, field=field)

    for f, d_max in zip(factors, multiplicities):
        if d_max == 1:
            mA *= f
            continue

        # Evaluate f(A) once
        F = f(A, elementwise=False)  # Shape (n, n) FieldArray

        if np.all(F == 0):
            # Trivial case: f(A) is already the zero matrix; exponent is 1
            e = 1
        else:
            # Track nullities of successive powers F^k
            prev_nullity = _nullity(F)
            e = 1
            M_power = F.copy()

            # Exponent is at most d_max (multiplicity in characteristic polynomial)
            while e < d_max:
                # Compute next power: F^{e+1}
                M_power = M_power @ F
                nullity = _nullity(M_power)

                if nullity == prev_nullity:
                    # Nullity stabilizes at F^e => largest Jordan/Frobenius block size is e
                    break
                prev_nullity = nullity
                e += 1

        # Multiply the minimal polynomial by f(x)^e
        mA *= f**e

    # Normalize to monic (should already be monic, but be safe)
    if mA.coeffs[0] != 1:
        mA = mA / mA.coeffs[0]

    return mA


def _nullity(A: FieldArray) -> int:
    """
    Computes the nullity of the matrix A, i.e. the dimension of its null space.
    """
    rank = np.linalg.matrix_rank(A)
    n = A.shape[1]
    nullity = n - rank
    return nullity
