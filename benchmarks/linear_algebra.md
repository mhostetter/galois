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

## Inverses over GF(2)

Inversion over GF(2) packs 64 elements into each word, so adding two rows is one XOR per
word. These warm times compare develop (be1d23d1f) with the packed kernel and include
packing and unpacking. They were measured separately from the results above, on Windows
with 12 Numba threads, Python 3.9, NumPy 2.0.0 and Numba 0.60.0. Each time is the median
of five rounds that alternated between the two versions, using the median call per round.

| Size | develop | Packed | Speedup |
| --- | ---: | ---: | ---: |
| 64 × 64 | 0.340 ms | 0.028 ms | 12× |
| 256 × 256 | 15.889 ms | 0.485 ms | 33× |
| 1024 × 1024 | 793.369 ms | 11.481 ms | 69× |
| 1000 stacked 8 × 8 | 0.485 ms | 0.422 ms | 1.1× |
| 100 stacked 64 × 64 | 8.420 ms | 2.613 ms | 3.2× |
| 32 stacked 256 × 256 | 99.747 ms | 14.904 ms | 6.7× |

The packed kernel is serial, including for stacks, while develop distributes stacks across
threads. The times for 1000 stacked 8 × 8 matrices overlapped between rounds, so treat them
as equal.

## Matrix products over GF(2)

Large products over GF(2) use a kernel that packs 64 elements into each word. These warm
times compare develop (4ad101729), which uses BLAS, with the packed kernel. They include
packing and unpacking and use the same environment as the inverses. Each time is the median
of five rounds that alternated between the two versions, using the median call per round.
The packed kernel is serial, while BLAS uses several threads by default.

| Product | develop | Packed | Speedup | Speedup with one BLAS thread |
| --- | ---: | ---: | ---: | ---: |
| 128 × 128 @ 128 × 128 | 0.132 ms | 0.056 ms | 2.4× | 2.0× |
| 256 × 256 @ 256 × 256 | 0.978 ms | 0.202 ms | 4.8× | 4.7× |
| 1024 × 1024 @ 1024 × 1024 | 13.745 ms | 3.666 ms | 3.7× | 7.2× |
| 4096 × 4096 @ 4096 × 4096 | 448.543 ms | 160.617 ms | 2.8× | 7.3× |
| 16 × 1024 @ 1024 × 1024 | 1.472 ms | 0.141 ms | 10× | 13× |
| 1024 × 16 @ 16 × 1024 | 8.474 ms | 0.308 ms | 28× | 23× |
| 1024 × 1024 @ 1024 × 128 | 2.878 ms | 2.388 ms | 1.2× | 1.9× |

The kernel is used if the product has at least 128 columns and needs at least 2^19
multiplications of elements. Other products still use BLAS, as do vectors and stacks. Over a
grid of 140 shapes, packing was at least 1.17× faster for all 72 that use the kernel. These
limits are conservative: packing was also faster for 41 of the 68 shapes that use BLAS. The
first product to use the kernel takes about 0.5 s to compile it.

## Reproducing the comparison

Run the same script from the branch with each source tree on the Python import path.
Use a single environment with the project dependencies installed. The first line
printed by the script identifies the imported checkout.

    NUMBA_NUM_THREADS=16 PYTHONPATH=/path/to/develop/src python benchmarks/linear_algebra.py --loop-stacks
    NUMBA_NUM_THREADS=16 PYTHONPATH=src python benchmarks/linear_algebra.py
