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

- Fixed `berlekamp_massey()` dropping the linear complexity when the connection polynomial's final coefficient is 0. The characteristic polynomial now always has degree equal to the linear complexity, and `output="fibonacci"`/`"galois"` raise `ValueError` for sequences that no LFSR of that length can generate (#664).

### Documentation

- …

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
