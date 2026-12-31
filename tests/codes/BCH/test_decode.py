"""
Test BCH decode().
"""

import random

import numpy as np
import pytest

import galois

from .._helpers import verify_decode, verify_decode_shortened


@pytest.mark.parametrize("is_systematic", (True, False))
def test_exceptions(is_systematic):
    n, k = 15, 7
    bch = galois.BCH(n, k, systematic=is_systematic)
    GF = galois.GF2
    with pytest.raises(ValueError):
        bch.decode(GF.Random(n + 1))


def test_decode_vector(bch_codes):
    bch = bch_codes["code"]
    verify_decode(bch, 1)


def test_decode_matrix(bch_codes):
    bch = bch_codes["code"]
    verify_decode(bch, 5)


def test_decode_shortened_vector(bch_codes):
    bch = bch_codes["code"]
    verify_decode_shortened(bch, 1)


def test_decode_shortened_matrix(bch_codes):
    bch = bch_codes["code"]
    verify_decode_shortened(bch, 5)


def test_bug_483():
    """
    See https://github.com/mhostetter/galois/issues/483.
    """
    bch_1 = galois.BCH(15, 11)
    verify_decode(bch_1, 1)

    bch_2 = galois.BCH(7, 4)
    verify_decode(bch_2, 1)

    bch_3 = galois.BCH(31, 26)
    verify_decode(bch_3, 1)


@pytest.mark.parametrize("q_m", [(2, 4), (3, 3)])
def test_errors_and_erasures(q_m):
    q = q_m[0]
    m = q_m[1]
    bch = galois.BCH(q**m - 1, d=7, field=galois.GF(q), extension_field=galois.GF(q**m))
    message = bch.field.Random(bch.k)
    codeword = bch.encode(message)

    for n_erasures in range(1, bch.d):
        c = codeword.copy()

        # Add erasures
        erasure_idxs = np.arange(n_erasures)
        erasure_idxs = random.sample(erasure_idxs.tolist(), k=n_erasures)
        erasures = np.zeros(codeword.shape, dtype=bool)  # Erasure mask
        erasures[erasure_idxs] = True
        c[erasures] = 0  # Erasures are represented by zeros

        # Add a correctable number of errors
        n_errors = (bch.d - 1 - n_erasures) // 2
        error_idxs = np.where(~erasures)[0]  # Possible error indices
        error_idxs = random.sample(error_idxs.tolist(), k=n_errors)
        errors = np.zeros(codeword.shape, dtype=bool)  # Error mask
        errors[error_idxs] = True
        c[errors] += bch.field.Random(1, low=1)  # Introduce errors

        decoded_message, n_corrected = bch.decode(c, erasures=erasures, return_errors=True)
        assert np.array_equal(decoded_message, message)
        assert n_corrected == n_errors


@pytest.mark.parametrize("q_m", [(2, 4), (3, 3)])
def test_errors_and_erasures_shortened(q_m):
    q = q_m[0]
    m = q_m[1]
    bch = galois.BCH(q**m - 1, d=7, field=galois.GF(q), extension_field=galois.GF(q**m))
    s = 3  # Shortening length
    message = bch.field.Random(bch.k - s)
    codeword = bch.encode(message)

    for n_erasures in range(1, bch.d):
        c = codeword.copy()

        # Add erasures
        erasure_idxs = np.arange(n_erasures)
        erasure_idxs = random.sample(erasure_idxs.tolist(), k=n_erasures)
        erasures = np.zeros(codeword.shape, dtype=bool)  # Erasure mask
        erasures[erasure_idxs] = True
        c[erasures] = 0  # Erasures are represented by zeros

        # Add a correctable number of errors
        n_errors = (bch.d - 1 - n_erasures) // 2
        error_idxs = np.where(~erasures)[0]  # Possible error indices
        error_idxs = random.sample(error_idxs.tolist(), k=n_errors)
        errors = np.zeros(codeword.shape, dtype=bool)  # Error mask
        errors[error_idxs] = True
        c[errors] += bch.field.Random(1, low=1)  # Introduce errors

        decoded_message, n_corrected = bch.decode(c, erasures=erasures, return_errors=True)
        assert np.array_equal(decoded_message, message)
        assert n_corrected == n_errors


def test_invalid_symbols():
    bch = galois.BCH(15, 7)
    codeword = np.zeros(15, dtype=np.int64)
    for value in (-1, bch.field.order, 256):
        codeword[0] = value
        with pytest.raises(ValueError):
            bch.decode(codeword)
        with pytest.raises(ValueError):
            bch.decode(codeword.tolist())
    with pytest.raises(TypeError):
        bch.decode(np.full(15, 0.9))
