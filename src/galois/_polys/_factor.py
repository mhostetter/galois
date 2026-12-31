"""
A module containing functions to factor univariate polynomials over finite fields.
"""

from __future__ import annotations

from .._helper import verify_isinstance
from ._functions import gcd
from ._poly import Poly

__all__ = []


def is_square_free(f: Poly) -> bool:
    # Constant polynomials are square-free
    if f.degree == 0:
        return True

    # A repeated irreducible factor divides both f and its formal derivative.
    return gcd(f, f.derivative()).degree == 0


def square_free_factors(f: Poly) -> tuple[list[Poly], list[int]]:
    if not f.degree >= 1:
        raise ValueError(f"The polynomial must be non-constant, not {f}.")
    if not f.is_monic:
        raise ValueError(f"The polynomial must be monic, not {f}.")

    field = f.field
    p = field.characteristic
    one = Poly([1], field=field)

    factors_ = []
    multiplicities = []

    # w is the product (without multiplicity) of all factors of f that have multiplicity not divisible by p
    f_prime = f.derivative()
    d = gcd(f, f_prime)
    if d == one:
        return [f], [1]
    w = f // d

    # Step 1: Find all factors in w
    i = 1
    while w != one:
        y = gcd(w, d)
        z = w // y
        if z != one and i % p != 0:
            factors_.append(z)
            multiplicities.append(i)
        w = y
        d = d // y
        i = i + 1
    # d is now the product (with multiplicity) of the remaining factors of f

    # Step 2: Find all remaining factors (their multiplicities are divisible by p)
    if d != one:
        degrees = [degree // p for degree in d.nonzero_degrees]
        # The inverse Frobenius automorphism of the coefficients
        coeffs = d.nonzero_coeffs ** (field.characteristic ** (field.degree - 1))
        delta = Poly.Degrees(degrees, coeffs=coeffs, field=field)  # The p-th root of d(x)
        g, m = square_free_factors(delta)
        factors_.extend(g)
        multiplicities.extend([mi * p for mi in m])

    # Sort the factors in increasing-multiplicity order
    factors_, multiplicities = zip(*sorted(zip(factors_, multiplicities), key=lambda item: item[1]))

    return list(factors_), list(multiplicities)


def distinct_degree_factors(f: Poly) -> tuple[list[Poly], list[int]]:
    if not f.degree >= 1:
        raise ValueError(f"The polynomial must be non-constant, not {f}.")
    if not f.is_monic:
        raise ValueError(f"The polynomial must be monic, not {f}.")
    if not f.is_square_free():
        raise ValueError(f"The polynomial must be square-free, not {f}.")

    field = f.field
    q = field.order
    one = Poly([1], field=field)
    x = Poly([1, 0], field=field)

    factors_ = []
    degrees = []

    a = f
    h = x

    l = 1
    # Remaining factors have degree at least l. Below 2*l only one can remain.
    while 2 * l <= a.degree:
        h = pow(h, q, a)
        z = gcd(a, h - x)
        if z != one:
            factors_.append(z)
            degrees.append(l)
            a = a // z
            h = h % a
        l += 1

    if a != one:
        factors_.append(a)
        degrees.append(a.degree)

    return factors_, degrees


def equal_degree_factors(f: Poly, degree: int, max_tries: int = 1_000) -> list[Poly]:
    verify_isinstance(degree, int)
    if not f.degree >= 1:
        raise ValueError(f"The polynomial must be non-constant, not {f}.")
    if not f.is_monic:
        raise ValueError(f"The polynomial must be monic, not {f}.")
    if not f.degree % degree == 0:
        raise ValueError(
            f"Argument 'degree' must divide the degree of the polynomial, {degree} does not divide {f.degree}."
        )
    if not f.is_square_free():
        raise ValueError(f"The polynomial must be square-free, not {f}.")
    if not degree >= 1:
        raise ValueError(f"Argument 'degree' must be positive, not {degree}.")

    field = f.field
    p = field.characteristic
    q = field.order
    r = f.degree // degree
    one = Poly([1], field=field)

    tries = 0
    factors_ = [f]
    while len(factors_) < r:
        h = Poly.Random(degree, field=field)
        g = gcd(f, h)
        if g == one:
            if p > 2:
                # In odd characteristic, use the standard Cantor–Zassenhaus step based on
                # quadratic residues. This probabilistically separates factors by splitting
                # the roots into two roughly equal subsets.
                g = pow(h, (q**degree - 1) // 2, f) - one
            else:
                # In characteristic 2, the quadratic-residue test is ineffective (every nonzero
                # element is a square), so it cannot probabilistically split factors.
                #
                # Instead, use the absolute trace map, which is a GF(2)-linear function that
                # partitions elements roughly evenly into two sets. Evaluating this trace on
                # the roots of f(x) yields a polynomial whose gcd with f(x) produces a
                # non-trivial factor.
                #
                # We compute the trace via repeated Frobenius squaring modulo f(x).
                g = h % f
                exp = g
                for _ in range(degree * field.degree - 1):
                    exp = pow(exp, 2, f)
                    g = (g + exp) % f

        tries += 1
        if tries >= max_tries:
            raise RuntimeError(f"Failed to find a non-trivial factor after {max_tries} tries.")

        for u in list(factors_):
            if u.degree <= degree:
                continue
            d = gcd(g, u)
            if d not in [one, u]:
                factors_.remove(u)
                factors_.append(d)
                factors_.append(u // d)
                tries = 0

    # Sort the factors in lexicographical order
    factors_ = sorted(factors_, key=int)

    return factors_


def factors(f: Poly) -> tuple[list[Poly], list[int]]:
    if not f.degree >= 1:
        raise ValueError(f"The polynomial must be non-constant, not {f}.")
    if not f.is_monic:
        raise ValueError(f"The polynomial must be monic, not {f}.")

    factors_, multiplicities = [], []

    # Step 1: Find all the square-free factors
    sf_factors, sf_multiplicities = square_free_factors(f)

    # Step 2: Find all the factors with distinct degree
    for sf_factor, sf_multiplicity in zip(sf_factors, sf_multiplicities):
        df_factors, df_degrees = distinct_degree_factors(sf_factor)

        # Step 3: Find all the irreducible factors with degree d
        for df_factor, df_degree in zip(df_factors, df_degrees):
            f = equal_degree_factors(df_factor, df_degree)
            factors_.extend(f)
            multiplicities.extend([sf_multiplicity] * len(f))

    # Sort the factors in increasing-multiplicity order
    factors_, multiplicities = zip(*sorted(zip(factors_, multiplicities), key=lambda item: int(item[0])))

    return list(factors_), list(multiplicities)
