# Bit-packed GF(2) benchmarks

These measurements compare `GF2BP` arrays, which store eight elements in each byte, with
ordinary `GF2` arrays. They include allocation and dispatch, but not `np.packbits()` and
`np.unpackbits()`. Each time is the fastest of several batches after one warm-up call,
which excludes compilation. The script verifies every packed result against `GF2`.

The machine was an Intel Xeon W-11855M using 12 Numba threads, Windows 11, Python 3.13,
NumPy 2.5.5 and Numba 0.68.1. Results vary with hardware and between runs, so small
differences are not meaningful.

## Operations on n × n matrices

Each cell shows the time for `GF2`, the time for `GF2BP`, and the speedup.

| Operation | n = 64 | n = 256 | n = 1024 |
| --- | ---: | ---: | ---: |
| Add | 14.6 → 24.0 μs (0.6×) | 84.2 → 33.8 μs (2.5×) | 1.354 → 0.165 ms (8.2×) |
| Subtract | 12.8 → 14.8 μs (0.9×) | 81.6 → 31.8 μs (2.6×) | 1.334 → 0.123 ms (10.8×) |
| Multiply | 10.8 → 15.5 μs (0.7×) | 84.1 → 35.1 μs (2.4×) | 1.107 → 0.094 ms (11.8×) |
| Divide | 37.9 → 24.0 μs (1.6×) | 288.3 → 39.5 μs (7.3×) | 8.338 → 0.072 ms (117×) |
| Matrix product | 68.3 → 48.1 μs (1.4×) | 887.2 → 503.6 μs (1.8×) | 23.38 → 8.63 ms (2.7×) |
| Matrix-vector product | 34.2 → 50.9 μs (0.7×) | 106.3 → 82.7 μs (1.3×) | 2.164 → 0.451 ms (4.8×) |
| Inverse | 1676 → 57 μs (30×) | 21.58 → 1.01 ms (21×) | 1313 → 18.2 ms (72×) |
| Concatenate rows | 9.7 → 28.3 μs (0.3×) | 15.5 → 27.9 μs (0.6×) | 0.662 → 0.028 ms (23.8×) |
| Concatenate columns | 11.8 → 32.1 μs (0.4×) | 19.1 → 37.4 μs (0.5×) | 0.737 → 0.064 ms (11.6×) |

A 1024 × 1024 array occupies 128 KiB instead of 1 MiB. For small matrices, the fixed cost
of each call outweighs the savings, except for inversion.

## Indexing

Indexing is slower than with `GF2`, because the selected elements are unpacked. `GF2` returns
a view for basic indexes, which takes the same time for any number of elements. These are
examples for a 1024 × 1024 matrix with packed rows.

| Index | GF2 get | GF2BP get | GF2 set | GF2BP set |
| --- | ---: | ---: | ---: | ---: |
| `[i, j]` | 5.7 μs | 11.7 μs | 1.2 μs | 16.0 μs |
| `[i]` | 1.5 μs | 14.3 μs | 5.8 μs | 21.4 μs |
| `[:, j]` | 3.1 μs | 20.4 μs | 9.2 μs | 32.1 μs |
| `[i:j]` | 1.6 μs | 26.2 μs | 11.2 μs | 65.1 μs |
| `[:, ::2]` | 2.6 μs | 397.0 μs | 425.7 μs | 901.6 μs |
| `[rows]` | 9.7 μs | 30.5 μs | 9.5 μs | 74.3 μs |
| `[:, cols]` | 135.8 μs | 441.6 μs | 320.5 μs | 1173.0 μs |

## Reproducing the measurements

    python benchmarks/bitpacked.py --sizes 64 256 1024

To compare two revisions, save the times of one and pass them to the other. Set `PYTHONPATH`
to the `src` directory of each checkout.

    PYTHONPATH=/path/to/before/src python benchmarks/bitpacked.py --save before.json
    PYTHONPATH=src python benchmarks/bitpacked.py --compare before.json
