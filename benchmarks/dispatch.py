"""
Time a fresh interpreter with PYTHONPATH pointing at the desired revision's src.
Use a fresh NUMBA_CACHE_DIR, then repeat in another process with the same cache.
"""

import argparse
import platform
from statistics import median
from time import perf_counter
from timeit import Timer

import numba
import numpy as np


def measure(operation, number):
    operation()  # Warm up independently of other operations.
    return median(Timer(operation).repeat(repeat=5, number=number)) * 1e6 / number


def profile(field, size, extended):
    a = field.Ones(size)
    b = field.Ones(size)
    out = field.Zeros(size)
    mask = np.arange(size) % 2 == 0
    operations = {
        "multiply": lambda: a * b,
        "out": lambda: np.multiply(a, b, out=out),
        "inplace": lambda: np.multiply(a, b, out=a),
    }
    if size <= 16:
        operations["convolve"] = lambda: np.convolve(a, b)
    if size <= 4096:
        operations["masked"] = lambda: np.multiply(a, b, where=mask, out=out)
    if extended:
        poly = galois.Poly([1, 1, 1], field=field)
        operations.update(add=lambda: a + b, divide=lambda: a / b, power=lambda: a**3, evaluate=lambda: poly(a))
        if size <= 16:
            matrix = field.Ones((size, size))
            operations["matmul"] = lambda: matrix @ matrix
            if (field.order - 1) % size == 0:
                operations["fft"] = lambda: np.fft.fft(a)

    for name, operation in operations.items():
        number = max(3, min(1000, 65536 // size))
        if name in ("masked", "evaluate", "fft", "matmul") or a.dtype == object:
            number = min(number, 30)
        try:
            elapsed = measure(operation, number)
        except (TypeError, ValueError) as error:
            if name != "masked":
                raise
            print(f"{size} {name} unavailable ({error})")
            continue
        print(f"{size} {name} {elapsed:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=256)
    parser.add_argument("--mode", default="auto")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 3, 16, 256, 4096, 65536, 1048576])
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    print(platform.platform(), platform.python_version(), np.__version__, numba.__version__)
    start = perf_counter()
    import galois

    imported = perf_counter()
    domain = galois.GF(args.order, compile=args.mode)
    constructed = perf_counter()
    operand = domain(1)
    before = perf_counter()
    kernel = domain._multiply.kernel.resolve(domain.ufunc_mode)
    resolved = perf_counter()
    product = operand * operand
    executed = perf_counter()
    print(galois.__file__, domain.order, domain.ufunc_mode, operand.dtype)
    print(
        f"Seconds: import {imported - start:.5f} field {constructed - imported:.5f} "
        f"resolve {resolved - before:.5f} first {executed - resolved:.6f}"
    )
    print("Length operation median_us")
    print(f"scalar multiply {measure(lambda: operand * operand, 1000):.3f}")
    for length in args.sizes:
        if operand.dtype != object or length <= 16:
            profile(domain, length, args.extended)
