Accelerated `np.linalg.matrix_rank()` by stopping after forward elimination and skipping the conversion
back to a field array. For 256 × 256 matrices over GF(8), median time fell from 69.88 ms to 9.17 ms
after compilation in the same environment used for the LU benchmarks.
