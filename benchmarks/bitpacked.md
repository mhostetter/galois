# Bit-packed GF(2) benchmarks

These measurements compare `GF2BP` arrays, which store eight elements in each byte, with
ordinary `GF2` arrays. They include allocation and dispatch, but not `np.packbits()` and
`np.unpackbits()`. Each time is the fastest of several batches in four runs, after one
warm-up call, which excludes compilation. The script verifies every packed result against `GF2`.

The machine was an Intel Xeon W-11855M (6 cores, 12 threads) with Windows 11, Python 3.13,
NumPy 2.5.5 and Numba 0.68.1. Results vary with hardware and between runs, so small
differences are not meaningful.

Numba and OpenBLAS used their default settings, which are 12 threads on this machine. Only large
`GF2` matrix products benefit from them, while the `GF2BP` operations below use one thread. With
one thread each, the speedup for n = 1024 is 5.8× for the matrix product instead of 2.8×, and
about 64× for the inverse instead of 68×.

## Operations on n × n matrices

Each cell shows the time for `GF2`, the time for `GF2BP`, and the speedup.

| Operation | n = 64 | n = 256 | n = 1024 |
| --- | ---: | ---: | ---: |
| Add | 5.7 → 9.1 μs (0.6×) | 29.4 → 12.3 μs (2.4×) | 531.9 → 62.6 μs (8.5×) |
| Subtract | 6.0 → 9.3 μs (0.6×) | 29.3 → 12.5 μs (2.3×) | 527.1 → 61.6 μs (8.6×) |
| Multiply | 6.0 → 9.8 μs (0.6×) | 29.8 → 12.3 μs (2.4×) | 529.5 → 63.3 μs (8.4×) |
| Divide | 16.9 → 12.3 μs (1.4×) | 118.1 → 13.8 μs (8.6×) | 4.796 → 0.027 ms (180×) |
| Matrix product | 31.5 → 16.9 μs (1.9×) | 508.0 → 254.9 μs (2.0×) | 12.55 → 4.467 ms (2.8×) |
| Matrix-vector product | 12.8 → 15.3 μs (0.8×) | 38.8 → 28.5 μs (1.4×) | 1.024 → 0.236 ms (4.3×) |
| Inverse | 226.2 → 32.3 μs (7.0×) | 10.60 → 0.393 ms (27×) | 592.5 → 8.769 ms (68×) |
| Concatenate rows | 4.1 → 10.2 μs (0.4×) | 6.4 → 11.0 μs (0.6×) | 359.3 → 20.1 μs (17.9×) |
| Concatenate columns | 4.0 → 11.5 μs (0.3×) | 8.5 → 12.6 μs (0.7×) | 447.4 → 29.7 μs (15.1×) |

A 1024 × 1024 array occupies 128 KiB instead of 1 MiB. For small matrices, the fixed cost
of each call outweighs the savings for most operations.

## Indexing

Indexing is slower than with `GF2`, because the selected elements are unpacked. `GF2` returns
a view for basic indexes, which takes the same time for any number of elements. These are
examples for a 1024 × 1024 matrix with packed rows.

| Index | GF2 get | GF2BP get | GF2 set | GF2BP set |
| --- | ---: | ---: | ---: | ---: |
| `[i, j]` | 3.6 μs | 6.7 μs | 0.4 μs | 8.2 μs |
| `[i]` | 1.2 μs | 7.7 μs | 2.6 μs | 8.7 μs |
| `[:, j]` | 1.1 μs | 9.2 μs | 4.5 μs | 12.2 μs |
| `[i:j]` | 1.1 μs | 16.2 μs | 5.2 μs | 28.0 μs |
| `[:, ::2]` | 1.1 μs | 224.3 μs | 180.7 μs | 450.9 μs |
| `[rows]` | 5.0 μs | 16.5 μs | 3.8 μs | 25.9 μs |
| `[:, cols]` | 68.6 μs | 164.8 μs | 182.5 μs | 550.4 μs |

## Reproducing the measurements

    python benchmarks/bitpacked.py --sizes 64 256 1024

To compare two revisions, save the times of one and pass them to the other. Set `PYTHONPATH`
to the `src` directory of each checkout.

    PYTHONPATH=/path/to/before/src python benchmarks/bitpacked.py --save before.json
    PYTHONPATH=src python benchmarks/bitpacked.py --compare before.json
