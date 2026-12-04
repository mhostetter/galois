---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

### Features

### Fixes

- Fixed `pow(f, 0, modulus)` returning 1 instead of 0 when `modulus` is a nonzero constant polynomial. The result is now reduced modulo `modulus`, as for positive exponents and for integers.

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
