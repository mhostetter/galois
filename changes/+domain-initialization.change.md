The field-specific properties `degree`, `irreducible_poly`, `primitive_element`, and `units` are now defined on
`FieldArray` and are no longer exposed on the abstract `Array` class. Access these properties on a concrete field
created with `galois.GF()`.

The abstract `Array` and `FieldArray` classes now report an empty list of supported compilation modes and `None`
for their current and default compilation modes. Concrete finite fields retain their existing behavior.
