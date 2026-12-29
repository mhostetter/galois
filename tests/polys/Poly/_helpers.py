"""
Shared constructor cases and factorization helpers for Poly tests.
"""

import galois

FIELDS = [
    galois.GF2,  # GF(2)
    galois.GF(31),  # GF(p) with np.int dtypes
    galois.GF(36893488147419103183),  # GF(p) with object dtype
    galois.GF(2**8),  # GF(2^m) with np.int dtypes
    galois.GF(2**100),  # GF(2^m) with object dtype
    galois.GF(7**3),  # GF(p^m) with np.int dtypes
    galois.GF(109987**4),  # GF(p^m) with object dtypes
]


def multiply_factors(factors, multiplicities):
    g = galois.Poly(1, field=factors[0].field)
    for fi, mi in zip(factors, multiplicities):
        g *= fi**mi
    return g
