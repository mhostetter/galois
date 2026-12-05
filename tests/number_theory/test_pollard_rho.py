"""
Tests for galois.pollard_rho.
"""

import galois


def test_known_values():
    p = 1458757
    q = 1326001
    assert galois.pollard_rho(p * q) == p
    assert galois.pollard_rho(p * q, c=4) == q

    p = 1598442007
    q = 1316659213
    assert galois.pollard_rho(p * q) == p
    assert galois.pollard_rho(p * q, c=3) == q

    p = 1636344139
    q = 1476638609
    assert galois.pollard_rho(p * q) == q
    assert galois.pollard_rho(p * q, c=6) == p
