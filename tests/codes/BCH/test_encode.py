"""
Test BCH encode().
"""

import pytest

import galois

from .._helpers import verify_encode, verify_encode_shortened


@pytest.mark.parametrize("is_systematic", (True, False))
def test_exceptions(is_systematic):
    n, k = 15, 7
    bch = galois.BCH(n, k, systematic=is_systematic)
    GF = bch.field
    with pytest.raises(ValueError):
        bch.encode(GF.Random(k + 1))


def test_encode_vector(bch_codes):
    if bch_codes["d"] == 1:
        return
    bch = bch_codes["code"]
    MESSAGES = bch_codes["encode"]["messages"]
    CODEWORDS = bch_codes["encode"]["codewords"]

    verify_encode(bch, MESSAGES, CODEWORDS, True)


def test_encode_matrix(bch_codes):
    if bch_codes["d"] == 1:
        return
    bch = bch_codes["code"]
    MESSAGES = bch_codes["encode"]["messages"]
    CODEWORDS = bch_codes["encode"]["codewords"]

    verify_encode(bch, MESSAGES, CODEWORDS, False)


def test_encode_shortened_vector(bch_codes):
    if bch_codes["d"] == 1:
        return
    bch = bch_codes["code"]
    MESSAGES = bch_codes["encode"]["messages"]
    CODEWORDS = bch_codes["encode"]["codewords"]

    verify_encode_shortened(bch, MESSAGES, CODEWORDS, True)


def test_encode_shortened_matrix(bch_codes):
    bch = bch_codes["code"]
    MESSAGES = bch_codes["encode"]["messages"]
    CODEWORDS = bch_codes["encode"]["codewords"]

    verify_encode_shortened(bch, MESSAGES, CODEWORDS, False)
