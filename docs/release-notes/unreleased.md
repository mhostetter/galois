---
tocdepth: 2
---

# Unreleased

## Changes currently on `develop`

### Breaking changes

- Removed the deprecated `galois.Field()` alias. Use `galois.GF()` to construct finite fields. ([#633](https://github.com/mhostetter/galois/issues/633))
- The `FieldArray` constructor now requires `copy`, `order`, and `ndmin` as keyword arguments. For example, use `GF(x, dtype, copy=False)` instead of `GF(x, dtype, False)`.
- `FieldArray(..., copy=False)` now requires shared storage, including on NumPy 1.x, and preserves the input dtype when `dtype=None`. Use `copy=None` for inputs that may need conversion, such as Python lists. ([#696](https://github.com/mhostetter/galois/issues/696))
- `galois.Poly()` now accepts any `PolyLike` input. The first parameter was renamed from `coeffs` to `poly_like`, and six alternate constructors were removed. `Poly.Degrees()`, `Poly.Roots()`, and `Poly.Random()` remain available.

  | Previous syntax | New syntax |
  | --- | --- |
  | `Poly(coeffs=values)` | `Poly(poly_like=values)` or `Poly(values)` |
  | `Poly.Like(value, field=GF)` | `Poly(value, field=GF)` |
  | `Poly.Str("x^3 + x + 1")` | `Poly("x^3 + x + 1")` |
  | `Poly.Int(11)` | `Poly(11)` |
  | `Poly.Zero(GF)` | `Poly(0, field=GF)` |
  | `Poly.One(GF)` | `Poly(1, field=GF)` |
  | `Poly.Identity(GF)` | `Poly("x", field=GF)` |

  An existing polynomial retains its field. Passing a conflicting `field` now raises `ValueError` where `Poly.Like()` previously ignored it. Use `order="asc"` only with coefficient sequences.

### Features

- Added support for Python 3.15. ([#686](https://github.com/mhostetter/galois/issues/686))
- Accelerated field array construction and added the keyword-only `verify=False` option to skip bounds checks for trusted inputs. ([#696](https://github.com/mhostetter/galois/issues/696))

### Performance

The following speedups compare this version with 0.4.13. Each is the ratio of median times over five batches
after warming up the operation, with one Numba thread on Linux (Python 3.11, NumPy 2.4.6, Numba 0.68.1).
Results depend on the field, input size, and arithmetic mode. See `benchmarks/release_speedups.py` for the inputs.

#### Field arrays and codes

| Operation | Input | Speedup |
| --- | --- | ---: |
| `galois.GF2(values)` | 1 million `uint8` values | 3.4× |
| `galois.GF2(values, verify=False)` | Same trusted array, compared with checked construction in 0.4.13 | 5.3× |
| `galois.BCH(63, 1)` | Binary code constructed from length and dimension | 30× |

BCH construction now builds the generator polynomial incrementally. The largest gains occur when the dimension
is small relative to the code length. ([#701](https://github.com/mhostetter/galois/pull/701))

#### Field operations

For the element `a = galois.GF(2**100)(2**97 + 12345)` in `python-calculate` mode, the new algorithms
avoid enumerating all divisors, computing conjugates independently, or constructing a polynomial from every conjugate.

| Operation | 0.4.13 | This version | Speedup |
| --- | ---: | ---: | ---: |
| `a.multiplicative_order()` | 9.23 s | 23.6 ms | 390× |
| `a.field_trace()` | 71.9 ms | 6.17 ms | 12× |
| `a.field_norm()` | 3.12 ms | 3.63 µs | 860× |
| `a.minimal_poly()` | 203 ms | 1.69 ms | 120× |
| `a.characteristic_poly()` | 206 ms | 1.62 ms | 128× |

The norm shortcut applies to all binary extensions because every nonzero element has norm 1.
For matrices, `minimal_poly()` skips factorization when the characteristic polynomial is square-free.
It was **2.8× faster** on the diagonal matrix with entries 1, 2, 3, 4 over GF(7).

#### Polynomial arithmetic and factorization

Dense division reuses the inverse of the divisor's leading coefficient. Modular exponentiation in
`python-calculate` mode normalizes the modulus once. For dense polynomials `f` and `h` of degrees 10 and 5
over GF(2¹⁰⁰), with non-monic `h`, the measured speedups were as follows.

| Operation | Speedup |
| --- | ---: |
| `divmod(f, h)` | 5.9× |
| `f // h` | 5.8× |
| `f % h` | 6.2× |
| `pow(f, 2**64 + 1234, h)` | 16× |

Square-free checks now use the GCD with the derivative. Distinct-degree factorization stops when only one
irreducible factor can remain. Over GF(7), let `s = x**7 - x` and `z = s * galois.irreducible_poly(7, 5)`.

| Operation | Speedup |
| --- | ---: |
| `s.is_square_free()` | 3.0× |
| `s.square_free_factors()` | 2.2× |
| `z.distinct_degree_factors()` | 2.1× |
| `z.factors()` | 1.6× |

### Fixes

- Fixed `FieldArray.lu_decompose()` raising `IndexError` for matrices with more than one more row than columns, such as a 3×1 matrix.
- Bitwise operations and shifts now validate that the output stays within the field bounds. Invalid results leave existing output arrays unchanged. ([#509](https://github.com/mhostetter/galois/issues/509))

### Documentation

- Redesigned the website with a new `galois` logo and updated colors for light and dark themes. The cube in the logo replaces the letter “o” and echoes NumPy’s array logo.

### Contributors

- Matt Hostetter ([@mhostetter](https://github.com/mhostetter))
- Richard Lu ([@0xrichardlu](https://github.com/0xrichardlu))
- [@NoVa-LuNo](https://github.com/NoVa-LuNo)
- Kainã ([@KainanP](https://github.com/KainanP))
