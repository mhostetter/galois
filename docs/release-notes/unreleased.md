---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

### Features

### Fixes

- Fixed `np.sqrt()` of a 0-D `FieldArray` scalar: it raised `ValueError` in fields of order `q = 1 (mod 4)` (for example `np.sqrt(galois.GF(13)(4))`) and returned a plain NumPy integer instead of a `FieldArray` in fields of order `q = 3 (mod 4)`.

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- Kainã ([@KainanP](https://github.com/KainanP))
