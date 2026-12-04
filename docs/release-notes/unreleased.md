---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

### Features

### Fixes

- Fixed `galois.lcm()` raising `ZeroDivisionError` when an argument is zero. It now returns 0 (or the zero polynomial), consistent with `galois.gcd(0, 0) == 0` and `math.lcm()`.

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
