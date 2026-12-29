"""
Compare bit-packed GF(2) arrays with ordinary GF(2) arrays, and optionally with an earlier run.

Inputs are packed before timing starts. Each time is the fastest of several batches, which is the
measurement least affected by other activity on the machine. Packed results are checked against GF2.

    python benchmarks/bitpacked.py --save before.json
    python benchmarks/bitpacked.py --compare before.json

Set PYTHONPATH to another checkout's src directory to measure it with the same interpreter.
"""

import argparse
import json
import timeit

import numba
import numpy as np

import galois
from galois import GF2


def measure(function, budget=0.15):
    """Return the fastest time per call in microseconds, after one warm-up call."""
    function()
    timer = timeit.Timer(function)
    once = timer.timeit(1)
    number = max(1, int(budget / 5 / max(once, 1e-7)))
    return min(timer.repeat(repeat=5 if once < 1 else 2, number=number)) / number * 1e6


def unpack(x):
    return np.asarray(np.unpackbits(x) if isinstance(x, galois.GF2BP) else x)


def random_invertible(n, rng):
    """Multiply random unit triangular matrices and permute the rows, so that pivoting is necessary."""
    lower = GF2(np.tril(rng.integers(0, 2, (n, n), dtype=np.uint8), -1) + np.eye(n, dtype=np.uint8))
    upper = GF2(np.triu(rng.integers(0, 2, (n, n), dtype=np.uint8), 1) + np.eye(n, dtype=np.uint8))
    return (lower @ upper)[rng.permutation(n)]


def operations(n, rng):
    """Yield each operation with its unpacked operands."""
    a = random_invertible(n, rng)
    b = GF2.Random((n, n), seed=rng)
    v = GF2.Random(n, seed=rng)
    ones = GF2.Ones((n, n))
    yield "add", np.add, (a, b)
    yield "subtract", np.subtract, (a, b)
    yield "multiply", np.multiply, (a, b)
    yield "divide", np.divide, (a, ones)
    yield "matmul", np.matmul, (a, b)
    yield "matmul vector", np.matmul, (a, v)
    yield "inverse", np.linalg.inv, (a,)
    yield "concatenate rows", lambda x, y: np.concatenate((x, y), axis=0), (a, b)
    yield "concatenate columns", lambda x, y: np.concatenate((x, y), axis=1), (a, b)


def indexes(n, rng):
    """Yield common ways to select from an n x n matrix whose rows are packed."""
    rows = rng.permutation(n)[: n // 10]
    mask = rng.integers(0, 2, n).astype(bool)
    i, j = n // 3, n // 2
    yield "[i, j]", (i, j)
    yield "[i]", i
    yield "[:, j]", (slice(None), j)
    yield "[i, j:]", (i, slice(j, None))
    yield "[i:j]", slice(i, j)
    yield "[:, i:j]", (slice(None), slice(i, j))
    yield "[:, ::2]", (slice(None), slice(None, None, 2))
    yield "[::-1]", slice(None, None, -1)
    yield "[rows]", rows
    yield "[:, cols]", (slice(None), rows)
    yield "[rows, cols]", (rows, rows[::-1])
    yield "[np.ix_(rows, cols)]", np.ix_(rows, rows)
    yield "[mask]", mask
    yield "[:, mask]", (slice(None), mask)


def compare(label, plain, packed, check, results, baseline):
    """Print one row, marking packed results that are wrong or unsupported."""
    reference = measure(plain)
    try:
        status = "" if check() else "WRONG"
        time = measure(packed)
    except Exception as error:
        status, time = type(error).__name__, None
    results[label] = {"time": time, "status": status}

    row = f"{label:34} {reference:12.1f} "
    row += f"{time:12.1f} {reference / time:9.2f}x" if time else f"{'-':>12} {'-':>10}"
    if baseline is not None:
        before = baseline.get(label, {})
        if before.get("time") and time:
            row += f" {before['time']:12.1f} {before['time'] / time:9.2f}x"
        else:
            row += f" {'-':>12} {'-':>10}"
        if before.get("status"):
            status = f"{status or 'ok'} (was {before['status']})"
    print(f"{row}  {status}".rstrip(), flush=True)


def compare_operation(label, function, operands, *outputs):
    packed = tuple(np.packbits(x) for x in operands)
    compare(
        label,
        lambda: function(*operands),
        lambda: function(*packed),
        lambda: np.array_equal(unpack(function(*packed)), unpack(function(*operands))),
        *outputs,
    )


def compare_get(label, a, index, *outputs):
    x = np.packbits(a)
    compare(
        label,
        lambda: a[index],
        lambda: x[index],
        lambda: np.array_equal(unpack(x[index]), unpack(a[index])),
        *outputs,
    )


def compare_set(label, a, index, value, *outputs):
    a, x = a.copy(), np.packbits(a)

    def assign(array):
        array[index] = value
        return array

    compare(
        label,
        lambda: assign(a),
        lambda: assign(x),
        lambda: np.array_equal(unpack(assign(x)), unpack(assign(a))),
        *outputs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 1024])
    parser.add_argument("--save", help="write the packed times to a JSON file")
    parser.add_argument("--compare", help="show the packed times from a file written by --save")
    args = parser.parse_args()

    baseline = None
    if args.compare:
        with open(args.compare, encoding="utf-8") as file:
            baseline = json.load(file)

    print(galois.__file__)
    print(f"NumPy {np.__version__}, Numba {numba.__version__}, {numba.get_num_threads()} threads")
    header = f"{'Times in microseconds':34} {'GF2':>12} {'Packed':>12} {'vs GF2':>10}"
    print(header + (f" {'Before':>12} {'vs before':>10}" if baseline is not None else ""))

    results = {}
    for n in args.sizes:
        rng = np.random.default_rng(594)
        for name, function, operands in operations(n, rng):
            compare_operation(f"{n} {name}", function, operands, results, baseline)

        a = GF2.Random((n, n), seed=rng)
        selections = list(indexes(n, rng))
        for name, index in selections:
            compare_get(f"{n} get {name}", a, index, results, baseline)
        for name, index in selections:
            value = GF2.Random(a[index].shape, seed=rng)
            compare_set(f"{n} set {name}", a, index, value, results, baseline)

    if args.save:
        with open(args.save, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
