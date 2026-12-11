"""
Shared vector loading and verification helpers for code tests.
"""

from __future__ import annotations

import pathlib
import pickle
import random

import numpy as np
import pytest

import galois


def get_filenames(path: pathlib.Path) -> list[str]:
    filenames = []
    for file in path.iterdir():
        if file.suffix != ".pkl":
            continue
        filenames.append(file.stem)
    return filenames


def read_pickle(file):
    with open(file, "rb") as f:
        dict_ = pickle.load(f)
    return dict_


def random_errors(GF, N, n, max_errors) -> tuple[np.ndarray, np.ndarray]:
    max_errors = min(n, max_errors)
    N_errors = np.random.default_rng().integers(0, max_errors + 1, N)
    N_errors[0] = max_errors  # Ensure the max number of errors is present at least once

    ERRORS = GF.Zeros((N, n))
    for i in range(N):
        ERRORS[i, random.sample(list(range(n)), N_errors[i])] = GF.Random(N_errors[i], low=1)

    return ERRORS, N_errors


def random_type(array):
    """
    Randomly vary the input type to encode()/decode() across various ArrayLike inputs.
    """
    x = np.random.randint(0, 3)
    if x == 0:
        # A FieldArray instance
        return array
    if x == 1:
        # A np.ndarray instance
        return array.view(np.ndarray)
    return array.tolist()


def verify_encode(
    code: galois._codes._linear.LinearCode,
    MESSAGES: np.ndarray,
    CODEWORDS: np.ndarray,
    vector: bool,
):
    if vector:
        idx = np.random.randint(0, MESSAGES.shape[0])
        MESSAGES = MESSAGES[idx, :]
        CODEWORDS = CODEWORDS[idx, :]

    MESSAGES = random_type(MESSAGES)

    codewords = code.encode(MESSAGES)
    assert isinstance(codewords, code.field)
    assert np.array_equal(codewords, CODEWORDS)

    if code.is_systematic:
        parities = code.encode(MESSAGES, output="parity")
        assert isinstance(parities, code.field)
        assert np.array_equal(parities, CODEWORDS[..., code.k :])
    else:
        with pytest.raises(ValueError):
            code.encode(MESSAGES, output="parity")


def verify_encode_shortened(
    code: galois._codes._linear.LinearCode,
    MESSAGES: np.ndarray,
    _CODEWORDS: np.ndarray,  # TODO: Generate 3rd party shortened codewords for verification
    vector: bool,
):
    if code.k == 1:
        return  # Cannot shorten a code with k=1

    s = np.random.randint(1, MESSAGES.shape[1])  # The number of symbols to elide
    full_messages = MESSAGES.copy()
    full_messages[:, :s] = 0
    if vector:
        idx = np.random.randint(0, full_messages.shape[0])
        full_messages = full_messages[idx, :]
    shortened = random_type(full_messages[..., s:])  # The actual message to encode

    # Verify that encoding just the suffix of MESSAGES gives us a suffix of the codewords
    full_codewords = code.encode(full_messages)
    expected_shortened_codewords = full_codewords[..., s:]
    actual_shorted_codewords = code.encode(shortened)
    assert isinstance(actual_shorted_codewords, code.field)
    assert np.array_equal(expected_shortened_codewords, actual_shorted_codewords)

    if code.is_systematic:
        parity = code.encode(random_type(full_messages[..., s:]), output="parity")
        assert isinstance(parity, code.field)
        assert np.array_equal(parity, full_codewords[..., code.k :])
    else:
        with pytest.raises(ValueError):
            code.encode(random_type(full_messages[..., s:]), output="parity")


def verify_decode(code: galois._codes._linear.LinearCode, N: int):
    GF = code.field

    MESSAGES = GF.Random((N, code.k))
    ERRORS, N_errors = random_errors(GF, N, code.n, code.t)
    if N == 1:
        MESSAGES = MESSAGES[0, :]
        ERRORS = ERRORS[0, :]
        N_errors = N_errors[0]

    CODEWORDS = code.encode(MESSAGES)
    RECEIVED_CODEWORDS = random_type(CODEWORDS + ERRORS)

    decoded_messages = code.decode(RECEIVED_CODEWORDS)
    assert type(decoded_messages) is GF
    assert np.array_equal(decoded_messages, MESSAGES)

    decoded_messages, N_corrected = code.decode(RECEIVED_CODEWORDS, return_errors=True)
    assert type(decoded_messages) is GF
    assert np.array_equal(decoded_messages, MESSAGES)
    assert np.array_equal(N_corrected, N_errors)

    decoded_codewords = code.decode(RECEIVED_CODEWORDS, output="codeword")
    assert type(decoded_codewords) is GF
    assert np.array_equal(decoded_codewords, CODEWORDS)


def verify_decode_shortened(code: galois._codes._linear.LinearCode, N: int):
    if code.k == 1:
        return  # Cannot shorten a code with k=1

    GF = code.field
    s = np.random.randint(1, code.k)  # The number of shortened symbols
    MESSAGES = GF.Random((N, code.k - s))
    ERRORS, N_errors = random_errors(GF, N, code.n - s, code.t)
    if N == 1:
        MESSAGES = MESSAGES[0, :]
        ERRORS = ERRORS[0, :]
        N_errors = N_errors[0]

    CODEWORDS = code.encode(MESSAGES)
    RECEIVED_CODEWORDS = random_type(CODEWORDS + ERRORS)

    decoded_messages = code.decode(RECEIVED_CODEWORDS)
    assert type(decoded_messages) is GF
    assert np.array_equal(decoded_messages, MESSAGES)

    decoded_messages, N_corrected = code.decode(RECEIVED_CODEWORDS, return_errors=True)
    assert type(decoded_messages) is GF
    assert np.array_equal(decoded_messages, MESSAGES)
    assert np.array_equal(N_corrected, N_errors)
