"""
Test ReedSolomon encode().
"""

import pytest

import galois

from ..conftest import verify_encode, verify_encode_shortened


@pytest.mark.parametrize("is_systematic", (True, False))
def test_exceptions(is_systematic):
    n, k = 15, 7
    rs = galois.ReedSolomon(n, k, systematic=is_systematic)
    GF = rs.field
    with pytest.raises(ValueError):
        rs.encode(GF.Random(k + 1))


def test_encode_vector(reed_solomon_codes):
    if reed_solomon_codes["d"] == 1:
        return
    rs = reed_solomon_codes["code"]
    MESSAGES = reed_solomon_codes["encode"]["messages"]
    CODEWORDS = reed_solomon_codes["encode"]["codewords"]

    verify_encode(rs, MESSAGES, CODEWORDS, True)


def test_encode_matrix(reed_solomon_codes):
    if reed_solomon_codes["d"] == 1:
        return
    rs = reed_solomon_codes["code"]
    MESSAGES = reed_solomon_codes["encode"]["messages"]
    CODEWORDS = reed_solomon_codes["encode"]["codewords"]

    verify_encode(rs, MESSAGES, CODEWORDS, False)


def test_encode_shortened_vector(reed_solomon_codes):
    if reed_solomon_codes["d"] == 1:
        return
    rs = reed_solomon_codes["code"]
    MESSAGES = reed_solomon_codes["encode"]["messages"]
    CODEWORDS = reed_solomon_codes["encode"]["codewords"]

    verify_encode_shortened(rs, MESSAGES, CODEWORDS, True)


def test_encode_shortened_matrix(reed_solomon_codes):
    rs = reed_solomon_codes["code"]
    MESSAGES = reed_solomon_codes["encode"]["messages"]
    CODEWORDS = reed_solomon_codes["encode"]["codewords"]

    verify_encode_shortened(rs, MESSAGES, CODEWORDS, False)
