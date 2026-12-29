"""
Steady-state FieldArray construction. Use -k 'not large' to omit the #696 allocations.
"""

import numpy as np
import pytest

import galois


@pytest.mark.benchmark(group="Scalar inputs")
@pytest.mark.parametrize("value", [17, np.int64(17), "x^2 + 2x + 2"], ids=["int", "numpy-int", "string"])
def test_scalar(benchmark, value):
    GF = galois.GF(3**5)
    assert GF(value) == 17
    benchmark(GF, value)


@pytest.mark.benchmark(group="Array-like inputs")
@pytest.mark.parametrize("source", ["list", "tuple", "nested", "mixed", "object", "signed", "strided", "field"])
def test_array_like(benchmark, source):
    GF = galois.GF2
    expected = np.random.default_rng(0).integers(0, 2, 256, dtype=np.int64)
    if source == "list":
        values = expected.tolist()
    elif source == "tuple":
        values = tuple(expected.tolist())
    elif source in ("nested", "mixed"):
        expected = expected.reshape(16, 16)
        values = expected.tolist()
        if source == "mixed":
            for row in values:
                row[0] = str(row[0])
    elif source == "object":
        values = expected.astype(object)
    elif source == "signed":
        values = expected
    elif source == "strided":
        values = np.repeat(expected, 2)[::2]
    else:
        values = GF(expected)
    np.testing.assert_array_equal(GF(values), expected)
    benchmark(GF, values)


@pytest.mark.benchmark(group="Object-backed field")
def test_arbitrary_precision(benchmark):
    GF = galois.GF(2**100)
    values = [2**80 + i for i in range(256)]
    np.testing.assert_array_equal(GF(values), np.array(values, dtype=object))
    benchmark(GF, values)


@pytest.mark.parametrize("order", [2, 251, 256])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((256,), id="small", marks=pytest.mark.benchmark(group="256 elements")),
        pytest.param((4096, 20_000), id="large", marks=pytest.mark.benchmark(group="Issue 696")),
    ],
)
@pytest.mark.parametrize(
    "operation", ["numpy-copy", "construct", "view", "no-copy", "if-needed", "trusted-copy", "trusted-view"]
)
def test_integer_array(benchmark, order, shape, operation):
    GF = galois.GF(order)
    data = np.random.default_rng(0).integers(0, order, shape, dtype=np.uint8)
    if operation == "numpy-copy":
        function, args, kwargs = data.copy, (), {}
    elif operation == "view":
        function, args, kwargs = data.view, (GF,), {}
    elif operation == "if-needed":
        function, args, kwargs = GF, (data,), {"copy": None}
    elif operation.startswith("trusted"):
        function, args, kwargs = GF, (data,), {"copy": operation == "trusted-copy", "verify": False}
    else:
        function, args, kwargs = GF, (data,), {"copy": operation == "construct"}

    result = function(*args, **kwargs)
    assert type(result) is (np.ndarray if operation == "numpy-copy" else GF)
    assert np.shares_memory(result, data) == (operation in ("view", "no-copy", "if-needed", "trusted-view"))
    assert np.array_equal(result.view(np.ndarray), data)
    del result
    benchmark(function, *args, **kwargs)
