"""
Reproduce the unreleased library benchmarks against an installed galois or a source checkout.

Run this same script with PYTHONPATH pointing to each checkout's src directory.
Set NUMBA_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before running Python.
Divide the 0.4.13 time by the new time to obtain the speedup.
"""

import inspect
import statistics
import timeit

import numpy as np

import galois


def measure(label, operation):
    operation()  # Exclude first-call compilation and lazy initialization.
    timer = timeit.Timer(operation)
    count = 1
    while timer.timeit(count) < 0.025 and count < 10_000:
        count *= 10
    seconds = statistics.median(timer.repeat(5, count)) / count
    print(f"{label:32} {seconds * 1e6:12.3f} us", flush=True)


def main():
    print(galois.__file__)
    GF = galois.GF(2**100)
    a = GF(2**97 + 12345)
    f = galois.Poly([255, 228, 34, 121, 243, 189, 6, 131, 102, 168, 82], field=GF)
    h = galois.Poly([193, 88, 107, 214, 72, 3], field=GF)
    measure("a.minimal_poly()", a.minimal_poly)
    measure("a.characteristic_poly()", a.characteristic_poly)
    measure("a.field_trace()", a.field_trace)
    measure("a.field_norm()", a.field_norm)
    measure("a.multiplicative_order()", a.multiplicative_order)
    measure("divmod(f, h)", lambda: divmod(f, h))
    measure("f // h", lambda: f // h)
    measure("f % h", lambda: f % h)
    measure("pow(f, 2**64 + 1234, h)", lambda: pow(f, 2**64 + 1234, h))

    values = np.arange(1_000_000, dtype=np.uint8) % 2
    measure("GF2(values)", lambda: galois.GF2(values))
    if "verify" in inspect.signature(galois.GF2.__new__).parameters:
        measure("GF2(values, verify=False)", lambda: galois.GF2(values, verify=False))

    GF = galois.GF(7)
    A = GF(np.diag([1, 2, 3, 4]))
    measure("A.minimal_poly()", A.minimal_poly)
    x = galois.Poly("x", field=GF)
    s = x**7 - x
    measure("s.is_square_free()", s.is_square_free)
    measure("s.square_free_factors()", s.square_free_factors)
    z = s * galois.irreducible_poly(7, 5)
    measure("z.distinct_degree_factors()", z.distinct_degree_factors)
    measure("z.factors()", z.factors)
    measure("BCH(63, 1)", lambda: galois.BCH(63, 1))


if __name__ == "__main__":
    main()
