# Domain dispatch review

## What changed

- On develop, retaining a Python kernel did not retain its arithmetic. After resolving GF(13)
  multiplication and convolution, the saved GF(11) multiply returned 4 for 7 times 8 instead
  of 1. The saved convolution of [7, 8] with itself changed from [5, 2, 9] to [10, 8, 12].
  This needed no threads. Threads could also interleave global writes during JIT compilation.
  Kernel factories now capture constants, tables, helper dtypes and operations in closures.
- Python dispatch used to recreate NumPy object ufuncs and rebind dependencies on each call.
  Both backends now cache by dispatcher type and mode in the owning domain. This also avoids
  repeated class string formatting and conversions of field properties to integers.
- Cache misses, field construction and mode changes share a reentrant lock. Two threads
  could previously create different classes or compile the same kernel twice. Lookup tables
  are now local until validated, and lookup mode is published last. A failed build can retry.
- Nested kernels receive the selected mode explicitly. The BCH and Reed-Solomon decoder
  previously chose a backend from the extension field but keyed it by the base field's mode
  and omitted the extension generator. The cache now includes the extension class, and
  base subtraction uses explicit arithmetic with the matching backend.
- Four helper specializations previously compiled or loaded at import. They now compile on
  demand and retain disk caching. Self-contained scalar kernels also use Numba's disk cache.
  With NUMBA_DEBUG_CACHE=1 a second process loaded distinct multiplication entries for
  GF(11), GF(13) and GF(17).
- Decoder and interpolation setup no longer compile unused operations. FFT and inverse FFT
  share a kernel because the wrapper supplies the direction-dependent root. Public prime-field
  convolution skips compilation when the worst-case sum fits in int64. Nested callers still
  have a compiled path.
- Ordinary ufunc calls no longer assign an attribute to the input array, build unused operand
  lists, convert scalar multiplication inputs twice or copy matching output dtypes. Vector
  arithmetic used to write into a temporary vector representation of the output. The ordinary
  scalar kernels now handle explicit outputs. Masked elementwise calls use Python ufuncs
  because Numba's vectorized kernels rejected the NumPy masked iterator in this environment.
  Remainder previously wrote a dummy sum to the output. Divmod passed both outputs to divide,
  and square root ignored its output.

## Measurements

WSL, Python 3.11, NumPy 2.4.6, Numba 0.68.1. Compare develop 357cf53db with the refactor
through 23c43e012. Subsequent changes to composite output handling do not enter these calls.
Run the same script against each source tree twice in separate processes, using an initially
empty cache directory per tree and reusing it for the second run.

/home/matt/repos/galois/src/galois/__init__.py
NumPy 2.4.6, Numba 0.68.1
Orders          Mode                First (s)  Multiply (us)  Convolve (us)
(17, 19, 23)    jit-calculate          1.9198           7.02           9.01
(17, 19, 23)    jit-lookup             0.1978           7.05           8.09
(17, 19, 23)    python-calculate       0.0003           6.44           8.19
(256,)          jit-calculate          0.7417           7.00           7.02
(256,)          jit-lookup             0.2025           7.57           7.23
(256,)          python-calculate       0.0006           6.80          39.78

First use includes field selection, multiplication and convolution. The prime row combines
orders 17, 19 and 23. Imports are excluded. Rows run in script order, so later modes benefit
from prior field construction. Each cell shows develop followed by the branch.

| Fields | Mode | Empty disk cache (s) | Reused disk cache (s) |
| --- | --- | ---: | ---: |
| Prime | jit-calculate | 5.356 → 2.021 | 5.036 → 1.909 |
| Prime | jit-lookup | 1.664 → 0.221 | 1.475 → 0.194 |
| GF(256) | jit-calculate | 0.642 → 0.723 | 0.693 → 0.724 |
| GF(256) | jit-lookup | 0.209 → 0.195 | 0.250 → 0.196 |

Repeated calls use three-element arrays in the second process. Times are the best of five
batches of 2,000 calls, in microseconds per call.

| Field | Mode | Multiply | Convolve |
| --- | --- | ---: | ---: |
| GF(23) | jit-calculate | 10.13 → 7.72 | 11.66 → 9.10 |
| GF(23) | jit-lookup | 15.42 → 7.13 | 18.75 → 8.70 |
| GF(23) | python-calculate | 9.43 → 6.87 | 44.15 → 9.15 |
| GF(256) | jit-calculate | 9.83 → 7.02 | 10.62 → 7.13 |
| GF(256) | jit-lookup | 15.09 → 7.33 | 18.55 → 7.05 |
| GF(256) | python-calculate | 9.94 → 6.93 | 46.10 → 40.03 |

The prime-field first-use improvement includes skipping compilation of convolution. It cannot
be attributed solely to disk caching. GF(256) explicit first use was slower in both samples.
These single startup observations were taken while tests ran. They measure dispatch and small
calls, and do not establish peak throughput or a statistically significant startup regression.

## Remaining constraints and ring support

- Mode selection is still class-wide. An individual dispatch takes a snapshot. A sequence of
  separate operations can observe different modes if another thread calls compile(). The lock
  also serializes unrelated cold builds and field factory calls. Warm kernel execution is unlocked.
- Classes, kernels and tables remain resident for the process lifetime. Workloads generating
  many distinct domains can grow memory and disk usage. Large lookup tables still require a
  Python construction loop and uniqueness checks with temporary sets.
- Lookup kernels capture arrays. Composite kernels capture other dispatchers. Persisting these
  blindly risks large cache keys, stale dependencies and process-specific references. Keep
  them process-local unless a stable dependency and invalidation scheme is introduced.
  The lock is process-local and does not deduplicate simultaneous compilation across workers.
- Several wrappers still cast arrays to int64. Some kernels mutate scratch copies, so removing
  all copies would risk changing inputs. Parallel thresholds and large-array throughput require
  separate measurements. Masked Python execution can cost more than unmasked JIT execution.
- The shared dispatcher defaults to separate caches per domain. Only the field metaclass opts
  into sharing explicit arithmetic across generators. A ring should keep the default isolation
  until its arithmetic identity is defined. Field-specific assumptions still live in the domain
  mixins, including inverses for nonzero elements, zero remainders, primitive generators and
  prime-field convolution. A ring must supply or override these operations before reuse.

## Follow-up measurements

The updated script measures one field per process. Run it from this checkout with
`PYTHONPATH` pointing at the desired source tree. For example, in the project environment:

```sh
export NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$(mktemp -d)
PYTHONPATH=src python benchmarks/dispatch.py
PYTHONPATH=src python benchmarks/dispatch.py
PYTHONPATH=src python benchmarks/dispatch.py --order 13 --sizes 3 16 --extended
```

On WSL2 x86-64 with Python 3.11.11, NumPy 2.4.6 and Numba 0.68.1, I ran the same
script against three Git archives, without concurrent tests. Each revision used
its own cache directory. The table shows GF(256) lookup mode with uint8 ones,
in microseconds per call. Each entry is the median of three fresh processes
with populated disk caches, alternating revision order. Each process warmed
each operation and took the median of five batches. The script limits batch
sizes for large arrays and more expensive operations. Masks select alternate
elements and use supplied outputs.

| Operation | Length | develop 357cf53db | PR f3787ab5e | Follow-up db4d05c08 |
| --- | ---: | ---: | ---: | ---: |
| Multiply | scalar | 19.93 | 10.92 | 11.17 |
| Multiply | 1 | 16.29 | 7.57 | 7.67 |
| Multiply | 3 | 16.09 | 7.26 | 7.44 |
| Multiply into out | 3 | 19.27 | 7.62 | 7.98 |
| Multiply in place | 3 | 20.75 | 7.50 | 7.74 |
| Masked multiply | 3 | unsupported | 7.31 | 7.09 |
| Convolve | 3 | 19.75 | 7.32 | 7.50 |
| Multiply | 16 | 16.97 | 7.31 | 7.53 |
| Multiply | 256 | 17.77 | 8.10 | 8.39 |
| Multiply | 4096 | 28.57 | 18.39 | 19.63 |
| Masked multiply | 4096 | unsupported | 419.19 | 414.51 |
| Multiply | 65536 | 189.19 | 166.79 | 169.49 |
| Multiply | 1048576 | 2976.66 | 2724.95 | 2971.80 |

Validation added about 0.36 microseconds for the three-element output case
relative to the PR. The no-output path skips validation. The largest arrays
showed considerable variability (2.41–3.02 ms for the PR and 2.41–3.47 ms
for the follow-up). These data do not establish a throughput improvement.
Masked Python arithmetic remains expensive. The merge base rejected masked
multiplication here. Its output timings measure calls without checking identity.

### Startup and cache reuse

Single observations in seconds with empty Numba caches, GF(256) lookup mode.
Import covers galois after NumPy and Numba. Field construction may itself
compile dependencies. Resolution includes compilation or loading when needed.
The first multiplication runs after explicit kernel resolution.

| Revision | Import | Field | Resolve multiply | First multiply |
| --- | ---: | ---: | ---: | ---: |
| develop | 1.034 | 0.618 | 0.063 | 0.000173 |
| PR | 0.107 | 0.851 | 0.061 | 0.000129 |
| Follow-up | 0.101 | 0.810 | 0.060 | 0.000121 |

For GF(256) jit-calculate on the follow-up, multiply resolution took 0.076 s
with an empty cache and 0.029 s in the next process. Field construction took
0.818 and 0.800 s respectively. Startup samples are illustrative only.
The source archives lacked generated version metadata, so imports emitted a
version fallback warning.

For direct evidence of persistent reuse, run
`NUMBA_DEBUG_CACHE=1 python -m pytest -s tests/fields/test_dispatch.py -k disk_cache`.
With this environment the reverse-order process loaded nine scalar entries
from the isolated directory, covering addition, negation and multiplication
for two primes and multiplication for three binary representations. CI checks
the arithmetic independently of diagnostic wording and cache filenames.

### Output and mask conventions

A field-valued destination must be the same concrete field or a plain integer
array able to represent every element, or an object array. Logarithms require
ordinary integer or object arrays. The library retains internal unsafe casting
for kernel conversions after destination validation. An explicit casting
keyword cannot bypass the range check. Supplied buffers retain identity.
Omitted masked outputs start at zero. Numba can ignore int64 destination
strides when buffering inputs, so affected calls use Python arithmetic.
Divmod validates both destinations together, writes the quotient first and
clears selected remainder entries last. Overlapping outputs share storage.
