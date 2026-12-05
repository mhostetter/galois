---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

### Features

### Fixes

- Fixed `pow(f, 0, modulus)` returning 1 instead of 0 when `modulus` is a nonzero constant polynomial. The result is now reduced modulo `modulus`, as for positive exponents and for integers.
- Fixed polynomial division by the zero polynomial over $\mathrm{GF}(2)$, which raised `AssertionError` instead of `ZeroDivisionError`, and `pow(f, exponent, modulus)` with a zero modulus over $\mathrm{GF}(2)$, which silently returned the unreduced power.
- Fixed `galois.lcm()` raising `ZeroDivisionError` when an argument is zero. It now returns 0 (or the zero polynomial), consistent with `galois.gcd(0, 0) == 0` and `math.lcm()`.
- Fixed `np.sqrt()` of a 0-D `FieldArray` scalar: it raised `ValueError` in fields of order `q = 1 (mod 4)` (for example `np.sqrt(galois.GF(13)(4))`) and returned a plain NumPy integer instead of a `FieldArray` in fields of order `q = 3 (mod 4)`.
- Fixed `np.log()` of a 0-D `FieldArray` scalar raising `AttributeError` in fields that use the `"python-calculate"` ufunc mode (for example `np.log(galois.GF(2**61 - 1)(3))`). `FieldArray.log()` was fixed for scalars in [#599](https://github.com/mhostetter/galois/issues/599); `np.log()` takes a different path.

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
- Kainã ([@KainanP](https://github.com/KainanP))
