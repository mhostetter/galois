"""
Measure first use and repeated calls in a fresh interpreter.

Run with PYTHONPATH pointing to the desired checkout's src directory.
Use an empty NUMBA_CACHE_DIR for the first run and reuse it for a second run.
The first-use column includes construction, multiplication and convolution for
all fields in a row. Warm calls use the last field and three-element arrays.
"""

from time import perf_counter
from timeit import Timer

import numba
import numpy as np

import galois


def microseconds(timer):
    return min(timer.repeat(repeat=5, number=2000)) * 1e6 / 2000


def measure(orders, mode):
    start = perf_counter()
    for order in orders:
        field = galois.GF(order, compile=mode)
        a = field([1, 2, 3])
        np.multiply(a, a)
        np.convolve(a, a)
    elapsed = perf_counter() - start
    multiply = microseconds(Timer(lambda: a * a))
    convolve = microseconds(Timer(lambda: np.convolve(a, a)))
    print(f"{str(orders):15} {mode:18} {elapsed:10.4f} {multiply:14.2f} {convolve:14.2f}", flush=True)


if __name__ == "__main__":
    print(galois.__file__)
    print(f"NumPy {np.__version__}, Numba {numba.__version__}")
    print(f"{'Orders':15} {'Mode':18} {'First (s)':>10} {'Multiply (us)':>14} {'Convolve (us)':>14}")
    for group in [(17, 19, 23), (256,)]:
        for execution_mode in ("jit-calculate", "jit-lookup", "python-calculate"):
            measure(group, execution_mode)
