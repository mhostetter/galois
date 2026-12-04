---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

### Features

- Added support for `np.kron()` on Galois field arrays.

### Fixes

- Fixed `pow(f, 0, modulus)` returning 1 instead of 0 when `modulus` is a nonzero constant polynomial. The result is now reduced modulo `modulus`, as for positive exponents and for integers.
- Fixed polynomial division by the zero polynomial over $\mathrm{GF}(2)$, which raised `AssertionError` instead of `ZeroDivisionError`, and `pow(f, exponent, modulus)` with a zero modulus over $\mathrm{GF}(2)$, which silently returned the unreduced power.
- Fixed `galois.lcm()` raising `ZeroDivisionError` when an argument is zero. It now returns 0 (or the zero polynomial), consistent with `galois.gcd(0, 0) == 0` and `math.lcm()`.

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
