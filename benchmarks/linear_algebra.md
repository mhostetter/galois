# Finite-field linear algebra benchmarks

These measurements compare develop (c57b6cd86) with the changes for #538. They include
input conversion, allocation and dispatch. Each warm time is the median of seven calls
after one warm-up call. The script reports the first call separately
because compiling a new kernel can dominate a one-off calculation. Kernels are shared
between operations, so the first call to an operation may reuse a compiled kernel.

The machine was an AMD Ryzen 7 3700X using 16 Numba threads, Python 3.11, NumPy 2.4.6
and Numba 0.68.1. Results vary with hardware, field, sparsity and batch size.

## Warm timings for 256 × 256 matrices

| Operation | GF(7) develop | GF(7) branch | Speedup | GF(8) develop | GF(8) branch | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 81.799 ms | 9.298 ms | 8.8× | 69.883 ms | 9.171 ms | 7.6× |
| LU | 52.489 ms | 6.152 ms | 8.5× | 41.535 ms | 3.629 ms | 11.4× |
| PLU | 56.455 ms | 11.194 ms | 5.0× | 48.554 ms | 8.854 ms | 5.5× |
| Determinant | 58.798 ms | 9.407 ms | 6.3× | 47.562 ms | 8.672 ms | 5.5× |
| Solve | 124.888 ms | 16.756 ms | 7.5× | 107.382 ms | 15.486 ms | 6.9× |
| Inverse | 126.290 ms | 36.511 ms | 3.5× | 100.342 ms | 33.784 ms | 3.0× |

The LU input is unit lower triangular to guarantee that no pivoting is necessary.
PLU, determinant and rank use seeded random matrices. Solve and inverse use the
first nonsingular matrix from the same seed sequence. Solve uses one vector.

## Stacks and compilation costs

For ten 8 × 8 matrices over GF(2), stacked row reduction took 0.228 ms after warm-up,
compared with 6.767 ms for a Python loop and stack on develop (29.7×). The first calls
took 644 ms and 57 ms respectively. On a single 64 × 64 matrix over GF(8), the first
PLU call took 243 ms versus 9 ms on develop. The warm PLU time was 0.361 ms versus
7.759 ms. Repeated calls benefit most.

Row reduction distributes independent matrices across threads. A single rank
calculation uses serial forward elimination to avoid parallel launch overhead.
LU and PLU share a serial packed factorization kernel. Determinants above size three
use its diagonal and swap parity. Solve reduces the augmented system directly.

## Reproducing the comparison

Run the same script from the branch with each source tree on the Python import path.
Use a single environment with the project dependencies installed. The first line
printed by the script identifies the imported checkout.

    NUMBA_NUM_THREADS=16 PYTHONPATH=/path/to/develop/src python benchmarks/linear_algebra.py --loop-stacks
    NUMBA_NUM_THREADS=16 PYTHONPATH=src python benchmarks/linear_algebra.py
