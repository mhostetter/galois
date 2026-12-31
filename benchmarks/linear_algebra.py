"""
Compare linear algebra across checkouts using the same interpreter.

Set PYTHONPATH to each checkout's src directory and keep NUMBA_NUM_THREADS fixed.
Use --loop-stacks for versions without stacked row reduction.
"""

import argparse
import statistics
import timeit

import numba
import numpy as np

import galois

# Rows, inner dimension and columns of products over GF(2)
GF2_PRODUCTS = [
    (64, 64, 64),
    (128, 128, 128),
    (256, 256, 256),
    (1024, 1024, 1024),
    (4096, 4096, 4096),
    (16, 1024, 1024),
    (1024, 1024, 16),
    (1024, 1024, 128),
    (1024, 16, 1024),
]


def measure(label, function, *args):
    timer = timeit.Timer(lambda: function(*args))
    first = timer.timeit(number=1)
    warm = statistics.median(timer.repeat(repeat=7, number=1))
    print(f"{label:30} {first * 1000:10.3f} {warm * 1000:10.3f}", flush=True)


def loop_reduce(A):
    matrices = A.reshape(-1, *A.shape[-2:])
    return np.stack([matrix.row_reduce() for matrix in matrices]).reshape(A.shape)


def random_nonsingular(GF, n):
    """Return the first nonsingular matrix from a fixed sequence of seeds."""
    seed = 538
    A = GF.Random((n, n), seed=seed)
    while np.linalg.matrix_rank(A) != n:
        seed += 1
        A = GF.Random((n, n), seed=seed)
    return A


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loop-stacks", action="store_true")
    args = parser.parse_args()
    print(galois.__file__)
    print(f"NumPy {np.__version__}, Numba {numba.__version__}, {numba.get_num_threads()} threads")
    print(f"{'Operation':30} {'First (ms)':>10} {'Warm (ms)':>10}")
    stack = galois.GF(2).Random((2, 5, 8, 8), seed=538)
    measure("GF(2) row_reduce 2x5x8x8", loop_reduce if args.loop_stacks else type(stack).row_reduce, stack)
    for n in (64, 256, 1024):
        measure(f"GF(2) {n}x{n} inv", np.linalg.inv, random_nonsingular(galois.GF2, n))
    for m, k, n in GF2_PRODUCTS:
        A = galois.GF2.Random((m, k), seed=1)
        B = galois.GF2.Random((k, n), seed=2)
        measure(f"GF(2) {m}x{k} @ {k}x{n}", np.matmul, A, B)
    for order in (7, 8):
        GF = galois.GF(order)
        for n in (64, 256):
            label = f"GF({order}) {n}x{n}"
            A = GF.Random((n, n), seed=538)
            measure(f"{label} rank", np.linalg.matrix_rank, A)
            measure(f"{label} PLU", A.plu_decompose)
            measure(f"{label} det", np.linalg.det, A)

            # Unit lower triangular inputs always admit an unpivoted LU.
            lower = GF(np.tril(A, -1))
            lower[np.arange(n), np.arange(n)] = 1
            measure(f"{label} LU", lower.lu_decompose)

            A = random_nonsingular(GF, n)
            measure(f"{label} solve", np.linalg.solve, A, GF.Random(n, seed=1))
            measure(f"{label} inv", np.linalg.inv, A)


if __name__ == "__main__":
    main()
