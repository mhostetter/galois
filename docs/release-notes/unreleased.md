---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

- Removed the deprecated `galois.Field()` alias. Use `galois.GF()` to construct finite fields. ([#633](https://github.com/mhostetter/galois/issues/633))

### Features

- Added support for Python 3.15. ([#686](https://github.com/mhostetter/galois/issues/686))
- Added a keyword-only `verify` argument to `Array` / `FieldArray` constructors to skip element verification for pre-validated arrays. ([#696](https://github.com/mhostetter/galois/issues/696))

### Fixes

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- Richard Lu ([@0xrichardlu](https://github.com/0xrichardlu))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
- Kainã ([@KainanP](https://github.com/KainanP))
