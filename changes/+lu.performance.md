Accelerated LU and PLU with a shared factorization kernel, added stacks, and fixed empty matrices and
the unit diagonal of tall PLU factors. In a local benchmark of 256 × 256 matrices over GF(8), median
PLU time fell from 48.55 ms to 8.85 ms after compilation.
