---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

- Removed the deprecated `galois.Field()` alias. Use `galois.GF()` to construct finite fields. ([#633](https://github.com/mhostetter/galois/issues/633))
- Renamed the `multiplicity` parameter of `Poly.roots()` to `return_multiplicities`. ([#683](https://github.com/mhostetter/galois/issues/683))
- Renamed the `errors` parameter of `BCH.decode()` and `ReedSolomon.decode()` to `return_errors`. ([#629](https://github.com/mhostetter/galois/issues/629))

### Features

### Fixes

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- Richard Lu ([@0xrichardlu](https://github.com/0xrichardlu))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
- Kainã ([@KainanP](https://github.com/KainanP))
