---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

### Features

### Fixes

- Fixed polynomial division by the zero polynomial over $\mathrm{GF}(2)$, which raised `AssertionError` instead of `ZeroDivisionError`, and `pow(f, exponent, modulus)` with a zero modulus over $\mathrm{GF}(2)$, which silently returned the unreduced power.

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
