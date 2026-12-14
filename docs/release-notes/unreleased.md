---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

- Removed the deprecated `galois.Field()` alias. Use `galois.GF()` to construct finite fields. ([#633](https://github.com/mhostetter/galois/issues/633))
- The `FieldArray` constructor now requires `copy`, `order`, and `ndmin` as keyword arguments. For example, use `GF(x, dtype, copy=False)` instead of `GF(x, dtype, False)`.
- `FieldArray(..., copy=False)` now requires shared storage, including on NumPy 1.x, and preserves the input dtype when `dtype=None`. Use `copy=None` for inputs that may need conversion, such as Python lists. ([#696](https://github.com/mhostetter/galois/issues/696))

### Features

- Added support for Python 3.15. ([#686](https://github.com/mhostetter/galois/issues/686))
- Accelerated field array construction and added the keyword-only `verify=False` option to skip bounds checks for trusted inputs. ([#696](https://github.com/mhostetter/galois/issues/696))
- Sped up `galois.BCH(n, k)` construction by building the generator polynomial incrementally, especially for codes with small `k` relative to `n`. ([#701](https://github.com/mhostetter/galois/pull/701))
- Sped up dense polynomial division and remainder operations by reusing the inverse of the divisor's leading coefficient. Modular exponentiation with `pow(f, e, g)` also avoids repeated inversions in `python-calculate` mode. ([#701](https://github.com/mhostetter/galois/pull/701))
- Accelerated `minimal_poly()` and `characteristic_poly()` for binary extension field elements in `python-calculate` mode. Matrix `minimal_poly()` now skips factorization when the characteristic polynomial is square-free. ([#701](https://github.com/mhostetter/galois/pull/701))
- Sped up polynomial square-free checks and factorization by avoiding unnecessary divisions and modular powers. ([#701](https://github.com/mhostetter/galois/pull/701))

### Fixes

### Documentation

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- Richard Lu ([@0xrichardlu](https://github.com/0xrichardlu))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
- Kainã ([@KainanP](https://github.com/KainanP))
