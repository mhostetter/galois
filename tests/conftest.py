"""
Common pytest configuration.
"""

import numba
import numpy

import galois

print("\nTested versions:")
print(f"  galois: {galois.__version__}")
print(f"  numpy: {numpy.__version__}")
print(f"  numba: {numba.__version__}")
print()
