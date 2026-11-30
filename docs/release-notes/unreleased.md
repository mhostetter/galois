---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

- …

### Features

- …

### Fixes

- Fixed `IndexError` in `FieldArray.characteristic_poly()` and `FieldArray.minimal_poly()` for 1x1 matrices. ([#660](https://github.com/mhostetter/galois/pull/660))
- Fixed `FieldArray.minimal_poly()` of a matrix returning a polynomial with an extra power of a repeated factor. ([#662](https://github.com/mhostetter/galois/pull/662))
- Fixed `berlekamp_massey()` dropping the linear complexity when the connection polynomial's final coefficient is 0. The characteristic polynomial now always has degree equal to the linear complexity, and `output="fibonacci"`/`"galois"` raise `ValueError` for sequences that no LFSR of that length can generate. ([#664](https://github.com/mhostetter/galois/pull/664))

### Documentation

- …

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- Vincent Gao ([@gaoflow](https://github.com/gaoflow))
- Richard Lu ([@0xrichardlu](https://github.com/0xrichardlu))
